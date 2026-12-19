"""Shared, portable corrected model contract. No simulation imports on the GPU."""
from collections import Counter
import json
from pathlib import Path
from types import FunctionType
import numpy as np
import torch
from torch import nn
from . import c1_train as trainer
from .c1_anchor import Network as Spatial, offsets
from .c1_train import sha

KINDS = ("N", "C", "G")
ARMS = ("real", "synthetic", "mixed")


def source(row):
    if row["kind"] not in ("crop", "full", "synthetic"):
        raise ValueError("Unknown map kind")
    return "synthetic" if row["kind"] == "synthetic" else "real"


def specification():
    return dict(name="C1-restored-v1", selected="endpoint-group-mae-service-completion",
                files={m:sha(Path(__file__).with_name(m+".py")) for m in
                       ("c1_train","c1_anchor","c1_net","c1_protocol","r4b_models")})


def validate(doc):
    if doc["track"] not in ("promoted","study"):
        raise ValueError("Unknown training history")
    if doc["track"]=="promoted" and (doc["arm"]!="mixed" or doc["weighting"]!="group"):
        raise ValueError("Promoted checkpoints are mixed only")
    if doc["protocol"] != specification() or doc["arm"] not in ARMS:
        raise ValueError("Changed experiment or source")
    if doc["weighting"] not in ("group","balanced") or (doc["weighting"]=="balanced" and doc["arm"]!="mixed"):
        raise ValueError("Incompatible weighting")
    spec = doc["anchor"]
    if (spec["implementation"] != doc["protocol"]["files"]["c1_anchor"] or not spec.get("recipe")
            or "source_weights" in doc):
        raise ValueError("Invalid offset contract")
    records = doc["records"]
    ids = {r["id"] for r in records}
    if len(ids)!=len(records) or ids!=set(spec["values"]):
        raise ValueError("Route coverage mismatch")
    owners = {}
    for r in records:
        domain = source(r)
        if doc["arm"] not in (domain,"mixed") or r["split"] not in ("train","validation"):
            raise ValueError("Crossed source or protected split")
        pair = (domain,r["split"])
        if owners.setdefault(r["group"],pair)!=pair:
            raise ValueError("Group crossed source or split")
        s,c = spec["values"][r["id"]]
        if not 0<=s<=c<=100:
            raise ValueError("Invalid routing estimate")
        levels = [t[0] for t in r["targets"]]
        if (len(levels)!=len(set(levels)) or not {0,4}<=set(levels)<=set(range(5))
                or not all(n>0 and 0<=y<=z<=100 for _,n,y,z in r["targets"])):
            raise ValueError("Invalid paired labels")
    required = ARMS[:2] if doc["arm"]=="mixed" else [doc["arm"]]
    if set(owners.values()) != {(d,s) for d in required for s in ("train","validation")}:
        raise ValueError("Missing source or split")


def context(area,offered,pattern):
    if not (area>0 and offered>0 and 0<=pattern<4):
        raise ValueError("Invalid scenario")
    return [area,offered,offered/area,*np.eye(4)[pattern]]


def weights(rows,balanced):
    groups = Counter(r["group"] for r in rows)
    domains = {}
    for domain in ("real","synthetic"):
        domains[domain] = len({r["group"] for r in rows if source(r)==domain})
    if balanced and min(domains.values())==0:
        raise ValueError("Cannot balance a pure arm")
    return [1/((2*domains[source(r)] if balanced else len(groups))*groups[r["group"]]) for r in rows]


class Dataset(trainer.Dataset):
    def __init__(self,panel):
        doc=json.loads((Path(panel)/"panel.json").read_bytes())
        validate(doc)
        super().__init__(panel)
        self.base=torch.tensor([doc["anchor"]["values"][r["id"]] for r in self.rows],dtype=torch.float32)/100
        # Reproduce the historical direct 100-map warm-up only for the matched
        # numerical control. Conditional utility and completion logits both start at zero.
        if doc["track"]=="promoted" and doc["milestone"]==100:
            self.base[:]=torch.tensor([.25,.5])
        ids=self.splits["train"]
        self.weights.update(zip(ids, weights([self.rows[i] for i in ids],doc["weighting"]=="balanced")))

    def batch(self,indices,kind,device):
        if kind=="N":
            # Keep the same batch membership and target weights, with no spatial tensor.
            keys,features,labels,mass,owner=[],[],[],[],[]
            for j,i in enumerate(indices):
                r=self.rows[i]
                for level,n,y,c in r["targets"]:
                    keys.append([i,level])
                    features.append(context(r["area"],n,r["pattern"]))
                    labels.append([y/100,c/100])
                    mass.append(self.weights[i]/len(r["targets"]))
                    owner.append(j)
            geometry=np.stack([self.maps[i]["geometry"] for i in indices])
            m={"geometry":torch.as_tensor(geometry,device=device)}
            x,y,w=[torch.as_tensor(np.asarray(v),dtype=torch.float32,device=device) for v in (features,labels,mass)]
            o=torch.tensor(owner,device=device)
        else:
            m,x,o,y,w,keys=super().batch(indices,kind,device)
        m["base"]=self.base[indices].to(device)
        return m,x,o,y,w,keys


class Numerical(nn.Module):
    """Same 7 scenario and 4 frame values and same two fixed offsets, no map encoder."""
    kind="N"

    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(11,64),nn.GELU(),nn.Linear(64,128))
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))

    def forward(self,m,x,owner):
        v=torch.cat([x,m["geometry"][owner]],1)
        raw=self.head(self.context(v.sign()*v.abs().log1p()))
        z=(raw+offsets(m["base"][owner])).sigmoid()
        return torch.stack((z[:,0]*z[:,1],z[:,1]),1)


def network(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    return Numerical() if kind=="N" else Spatial(kind)


def fit(data,kind,seed,folder,**kwargs):
    if not isinstance(data,Dataset):
        raise ValueError("Restored panel required")
    # Keep the hash-pinned C1 trainer intact. Bind the factory as in c1_anchor.fit.
    f=trainer.fit
    run=FunctionType(f.__code__,dict(f.__globals__,Network=network),f.__name__,f.__defaults__,f.__closure__)
    return run(data,kind,seed,folder,**kwargs)

