"""Compile C1 inputs without SUMO. Package only admitted training and validation graphs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import numpy as np
import shapely as sh
from .c1_graphs import ROOT,paths,read_graph,save,d
from .c1_plan import PATTERNS,check
from .c1_watch import eligible
from .policy_v2 import realize,layout

SIDE=128
BASE=ROOT/"ann"


def features(g,domain):
    """PFA permits every incoming/outgoing combination at a vertex."""
    xy=np.asarray(g.nodes)
    u,v=np.asarray([(a.u,a.v) for a in g.arcs],dtype=np.int32).T
    inc,out=[np.bincount(idx,minlength=len(xy)) for idx in (v,u)]
    if int(inc@out)!=len(g.movements):
        raise ValueError("Restricted turns need a different encoder")
    policy=realize(g,"PFA")
    layout.cache_clear()
    if not all(policy.movement_mask):
        raise ValueError("Policy mismatch")
    p=domain.polygon
    bounds=np.asarray(p.bounds).reshape(2,2)
    low=np.minimum(bounds[0],xy.min(0))
    high=np.maximum(bounds[1],xy.max(0))
    width=max(high-low)*1.000001
    origin=(low+high-width)/2
    grid=origin+(np.arange(SIDE)[:,None]+.5)*width/SIDE
    inside=sh.contains_xy(p,grid[:,0][None,:],grid[:,1][:,None])
    spatial=(xy-origin)/width
    center=(spatial[u]+spatial[v])/2
    pos=np.floor(center*8).astype('i4')
    region=pos[:,0]+8*pos[:,1]
    if not (region.min()>=0 and region.max()<64):
        raise ValueError("Drawing bounds")
    delta=xy[v]-xy[u]
    dist=np.linalg.norm(delta,axis=1)
    lengths=np.array([a.length for a in g.arcs])
    direction=delta/np.maximum(1e-8,dist[:,None])
    oneway=np.array([len(g.roads[a.road].arcs)==1 for a in g.arcs])
    major=np.asarray(policy.priorities)==2
    road=np.column_stack([np.log1p(lengths),direction,dist/lengths,oneway,major,
                          spatial[u],spatial[v],np.log1p(inc[u]),np.log1p(out[u]),
                          np.log1p(inc[v]),np.log1p(out[v])]).astype('f')
    # Rasterize actual polylines with subpixel midpoint quadrature, conserving directed length.
    image=np.zeros((8,SIDE*SIDE),dtype='f')
    for start in range(0,len(g.arcs),8192):
        lines=[np.asarray(g.roads[a.road].points)[::-1 if a.reverse else 1]
               for a in g.arcs[start:start+8192]]
        owner=np.repeat(np.arange(start,start+len(lines)),[len(l)-1 for l in lines])
        a=np.concatenate([l[:-1] for l in lines])
        diff=np.concatenate([np.diff(l,axis=0) for l in lines])
        seg=np.linalg.norm(diff,axis=1)
        n=np.maximum(1,np.ceil(seg*(2*SIDE/width)).astype(int))
        idx=np.repeat(np.arange(len(n)),n)
        t=(np.arange(len(idx))-(np.cumsum(n)-n)[idx]+.5)/n[idx]
        pix=np.floor((a[idx]+t[:,None]*diff[idx]-origin)*SIDE/width).astype(int)
        pix=pix[:,0]+SIDE*pix[:,1]
        mass=seg[idx]/n[idx]
        for j,val in enumerate([mass,mass*major[owner[idx]],mass*oneway[owner[idx]],
                                diff[idx,0]/n[idx],diff[idx,1]/n[idx]]):
            image[j]+=np.bincount(pix,val,minlength=SIDE*SIDE)
    np.testing.assert_allclose(image[0].sum(dtype=float),lengths.sum(),rtol=1e-5)
    pix=np.floor(spatial*SIDE).astype(int)
    pix=pix[:,0]+SIDE*pix[:,1]
    for j,val in enumerate([inc,out],5):
        image[j]=np.bincount(pix,val,minlength=SIDE*SIDE)
    image[7]=inside.ravel()
    image=np.sign(image)*np.log1p(abs(image))
    keep=np.flatnonzero(image[:7].any(0))
    anchor=(np.asarray(domain.anchor)-origin)/width
    return dict(road=road,u=u,v=v,region=region,nodes=np.array(len(xy)),
                pixel=keep.astype("i4"),image=image[:7,keep].T,mask=inside,
                geometry=np.array([width/1000,*anchor,domain.diameter/1000],dtype='f'))


def compile_one(args):
    r,cache=args
    file=cache/(r["id"]+".npz")
    receipt=file.with_suffix(".json")
    meta=json.loads(paths(r)[0].read_bytes())
    if receipt.exists():
        a=json.loads(receipt.read_bytes())
        if a["source"]!=meta["sha"] or d.sha(file)!=a["sha"]:
            raise ValueError("Stale input")
        return a
    g,domain=read_graph(r,meta)
    data=features(g,domain)
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite features")
    tmp=file.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data)
    tmp.replace(file)
    a=dict(source=meta["sha"],sha=d.sha(file),arcs=len(g.arcs))
    save(receipt,a)
    return a


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def inputs(snapshot):
    manifest=json.loads((snapshot/"manifest.json").read_bytes())
    if manifest["audit"]!="archives" or manifest["lock"]!=json.loads((ROOT/"label_lock.json").read_bytes())["lock"]:
        raise ValueError("Unverified snapshot")
    plan=json.loads((ROOT/"plan.json").read_bytes())
    check(plan)
    if d.sha(ROOT/"plan.json")!=json.loads((ROOT/"label_lock.json").read_bytes())["files"]["plan"]:
        raise ValueError("Changed plan")
    catalog={r["id"]:r for r in plan}
    seen=set()
    rows=[]
    for split in ("train","validation"):
        def load(suffix):
            file=snapshot/(split+"_"+suffix+".csv")
            if d.sha(file)!=manifest["files"][file.name]:
                raise ValueError("Changed snapshot file")
            return read(file)
        labels={}
        for a in load("labels"):
            key=(a["id"],int(a["level"]))
            if key in labels:
                raise ValueError("Duplicate level")
            labels[key]=a
        for x in load("inputs"):
            k=x["id"]
            r=catalog[k]
            m=json.loads(paths(r)[0].read_bytes())
            if (r["split"]!=split or k in seen or m["row"]!=r or x["sha"]!=m["sha"]
                or r["policy"]!="PFA" or m["graph"] in seen):
                raise ValueError("Snapshot or split drift")
            seen.update([k,m["graph"]])
            targets=[]
            for level,count in enumerate(r["loads"]):
                a=labels.pop((k,level),None)
                if a is None:
                    if level in (0,4):
                        raise ValueError("Incomplete endpoints")
                    continue
                y=[float(a[s]) for s in ("score","completion")]
                if int(a["offered"])!=count or not all(0<=v<=100 for v in y):
                    raise ValueError("Invalid label")
                targets.append([level,count,*y])
            rows.append((r,targets))
        if labels:
            raise ValueError("Orphaned label")
    return rows,eligible(manifest)


def build(snapshot,workers=2):
    rows,milestone=inputs(snapshot)
    key=d.sha(Path(__file__))[:16]
    cache=BASE/"cache"/key
    cache.mkdir(exist_ok=True,parents=True)
    dest=BASE/"panels"/(snapshot.name+"-"+key)
    dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        meta=list(pool.map(compile_one,[(r,cache) for r,_ in rows]))
    records=[]
    for (r,y),a in zip(rows,meta):
        records.append(dict(id=r["id"],group=r["group"],split=r["split"],kind=r["kind"],
               band=r["band"],area=r["area"],pattern=PATTERNS.index(r["pattern"]),
               sha=a["sha"],arcs=a["arcs"],targets=y))
    obj=dict(records=records,adapter=key,snapshot=d.sha(snapshot/"manifest.json"),milestone=milestone)
    file=dest/"panel.json"
    if file.exists() and json.loads(file.read_bytes())!=obj:
        raise ValueError("Panel drift")
    save(file,obj)
    print(dest,len(records),sum(x["arcs"] for x in records),"gate",milestone,flush=True)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    build(a.snapshot,a.workers)
