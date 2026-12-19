"""One snapshot, one graph per city-weighted observation, portable epoch checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .c1_net import Network,pack

DEADLINE=1797670800
MAX_EPOCH=100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(panel,kind,seed):
    return [sha(panel/"panel.json"),kind,seed,str(torch.__version__).split("+")[0],
            *[sha(Path(__file__).with_name(x+".py")) for x in ("c1_train","c1_net","r4b_models")]]


class Dataset:
    def __init__(self,panel):
        self.panel=Path(panel)
        doc=json.loads((self.panel/"panel.json").read_bytes())
        self.milestone=doc["milestone"]
        self.rows=doc["records"]
        self.maps=[]
        self.groups={}
        self.splits={"train":[],"validation":[]}
        ids=set()
        for i,r in enumerate(self.rows):
            k=r["id"]
            if (k in ids or Path(k).name!=k or self.groups.setdefault(r["group"],r["split"])!=r["split"]
                    or r["split"] not in self.splits or not {0,4}.issubset({t[0] for t in r["targets"]})):
                raise ValueError("Invalid group membership")
            ids.add(k)
            self.splits[r["split"]].append(i)
            path=self.panel/"maps"/(k+".npz")
            if not path.exists():
                path=self.panel.parents[1]/"cache"/doc["adapter"]/path.name
            if sha(path)!=r["sha"]:
                raise ValueError("Changed features")
            with np.load(path,allow_pickle=False) as f:
                self.maps.append(dict(f))
        self.weights={}
        for split,idx in self.splits.items():
            if not idx:
                raise ValueError("Empty split")
            counts=Counter(self.rows[i]["group"] for i in idx)
            for i in idx:
                self.weights[i]=1/(len(counts)*counts[self.rows[i]["group"]])

    def batches(self,split,seed):
        ids=list(self.splits[split])
        if split=="train":
            np.random.default_rng(seed).shuffle(ids)
        batch=[]
        edges=0
        for i in ids:
            n=len(self.maps[i]["road"])
            if batch and (len(batch)>=8 or edges+n>60000):
                yield batch
                batch=[]
                edges=0
            edges+=n
            batch.append(i)
        if batch:
            yield batch

    def batch(self,indices,kind,device):
        owner,context,target,weights,keys=[],[],[],[],[]
        for j,i in enumerate(indices):
            r=self.rows[i]
            for level,offered,y,c in r["targets"]:
                owner.append(j)
                context.append([r["area"],offered,offered/r["area"],*np.eye(4)[r["pattern"]]])
                target.append([y/100,c/100])
                weights.append(self.weights[i]/len(r["targets"]))
                keys.append([i,level])
        maps=pack([self.maps[i] for i in indices],kind,device)
        ctx,y,w=[torch.as_tensor(np.asarray(x),device=device,dtype=torch.float32)
                 for x in (context,target,weights)]
        return maps,ctx,torch.tensor(owner,device=device),y,w,keys


@torch.no_grad()
def evaluate(model,data,device):
    model.eval()
    values=[]
    for batch in data.batches("validation",0):
        m,x,o,y,w,keys=data.batch(batch,model.kind,device)
        pred=model(m,x,o)
        values.append(np.column_stack([keys,100*y.cpu().numpy(),100*pred.cpu().numpy()]))
    rows=np.vstack(values)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite validation")
    return metrics(rows,data.rows),rows


def metrics(rows,records):
    from collections import defaultdict
    buckets=defaultdict(list)
    for row in rows:
        i,level=map(int,row[:2])
        r=records[i]
        if r["split"]!="validation":
            raise ValueError("Crossed split")
        tags=["level"+str(level)]
        if level in (0,4):
            tags.extend(["endpoints",r["kind"],r["kind"]+"_band"+str(r["band"])])
        for k in tags:
            buckets[k].append(row)
    result={}
    for key,values in buckets.items():
        groups=defaultdict(list)
        for i,l,y,c,p,q in values:
            a=abs(p-y)
            groups[records[int(i)]["group"]].append([a,abs(c-q),a*a,a<=2,a<=5])
        a,b,c,e,f=map(float,np.mean([np.mean(z,axis=0) for z in groups.values()],axis=0))
        result[key]=dict(groups=len(groups),rows=len(values),service_mae=a,completion_mae=b,
                         rmse=c**.5,within2=e,within5=f)
    return result


def latest(folder):
    for p in sorted(folder.glob("*.pt"),reverse=True):
        if sha(p)==p.stem.split("-")[-1]:
            return p
    if any(folder.glob("*.pt")):
        raise ValueError("No intact checkpoint")


def fit(data,kind,seed,folder,device="cuda",publish=lambda p,s:None,limit=MAX_EPOCH,check=False):
    if not check and (device!="cuda" or not data.milestone):
        raise ValueError("Training requires eligible snapshot and GPU")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    model=Network(kind).to(device)
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if (p.ndim>1)==decay],
                              weight_decay=.01 if decay else 0.) for decay in (False,True)],lr=.001)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    sig=signature(data.panel,kind,seed)+[check]
    state=dict(signature=sig,epoch=0,curve=[],best=float("inf"),selected=0,done="")
    path=latest(folder)
    if path:
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["signature"]!=sig:
            raise ValueError("Wrong snapshot, model, code, seed or PyTorch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    while not state["done"] and state["epoch"]<limit:
        if time.time()>=DEADLINE or (folder.parent/"PAUSE").exists():
            raise TimeoutError("C1 paused at epoch boundary")
        start=time.monotonic()
        epoch=state["epoch"]+1
        # Recreate shuffle and dropout streams at each boundary, also on a new GPU.
        torch.manual_seed(seed+epoch*1009)
        lr=.001*min(1.,epoch/5)*(.05+.95*(1+np.cos(np.pi*epoch/MAX_EPOCH))/2)
        for group in opt.param_groups:
            group["lr"]=float(lr)
        model.train()
        total=torch.zeros((),device=device)
        ids=list(data.batches("train",seed+epoch))
        # Split by memory without letting a singleton large drawing dominate the optimizer.
        count=0
        opt.zero_grad(set_to_none=True)
        for j,idx in enumerate(ids):
            m,x,o,y,w,_=data.batch(idx,kind,device)
            pred=model(m,x,o)
            loss=(((pred-y)**2).mean(1)*w).sum()
            (loss*(len(data.splits["train"])/8)).backward()
            total+=loss.detach()
            count+=len(idx)
            if count>=8 or j==len(ids)-1:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                count=0
        train_time=time.monotonic()-start
        scores,_=evaluate(model,data,device)
        val=scores["endpoints"]
        objective=(val["service_mae"]+val["completion_mae"])/2
        if objective<state["best"]:
            state.update(best=objective,selected=epoch,
                         weights={k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
        state["curve"].append(dict(epoch=epoch,loss=float(total),objective=objective,
            train_seconds=train_time,validation_seconds=time.monotonic()-start-train_time,
            peak=torch.cuda.max_memory_allocated() if device=="cuda" else 0,metrics=scores))
        state.update(epoch=epoch,optimizer=opt.state_dict(),model=model.state_dict())
        if epoch>=MAX_EPOCH:
            state["done"]="cap"
        elif epoch>=30 and epoch-state["selected"]>=15:
            state["done"]="plateau"
        tmp=folder/"writing.tmp"
        torch.save(state,tmp)
        path=folder/f"{epoch:05d}-{sha(tmp)}.pt"
        tmp.replace(path)
        publish(path,state)
        for old in sorted(folder.glob("*.pt"),reverse=True)[2:]:
            old.unlink()
        print(kind,epoch,round(objective,4),flush=True)
    if state["done"] or check:
        model.load_state_dict(state["weights"])
        scores,values=evaluate(model,data,device)
        pred=folder/"predictions.npz"
        np.savez(pred,values=values)
        report=folder/"history.json"
        report.write_text(json.dumps(dict(signature=sig,selected=state["selected"],metrics=scores,
             curve=state["curve"],done=state["done"],predictions=sha(pred)),allow_nan=False))
        for file in (path,pred,report):
            publish(file,state)
    return state


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("panel",type=Path)
    cli.add_argument("kind",choices=("G","C"))
    cli.add_argument("folder",type=Path)
    cli.add_argument("--seed",type=int,default=71)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--epochs",type=int,default=MAX_EPOCH)
    a=cli.parse_args()
    fit(Dataset(a.panel),a.kind,a.seed,a.folder,check=a.check,limit=a.epochs)
