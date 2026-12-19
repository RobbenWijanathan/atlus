"""Portable C1 model code. No SUMO, GIS, city identifiers or learned preprocessing on validation."""
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .r4b_models import Regional,Vision


def pack(maps,kind,device):
    def tensor(x):
        return torch.as_tensor(x,device=device)
    geom=tensor(np.stack([x["geometry"] for x in maps]))
    mask=tensor(np.stack([x["mask"] for x in maps])).float()
    data=dict(geometry=geom,mask=mask)
    if kind=="C":
        z=geom.new_zeros(len(maps)*128*128,7)
        pixel=np.concatenate([x["pixel"]+i*16384 for i,x in enumerate(maps)])
        z[tensor(pixel).long()]=tensor(np.concatenate([x["image"] for x in maps]))
        data["image"]=torch.cat([z.view(-1,128,128,7).permute(0,3,1,2),mask[:,None]],1)
    elif kind=="G":
        offsets=np.cumsum([0]+[int(x["nodes"]) for x in maps])
        for k in ("u","v"):
            data[k]=tensor(np.concatenate([x[k]+o for x,o in zip(maps,offsets)])).long()
        data["nodes"]=int(offsets[-1])
        data["region"]=tensor(np.concatenate([x["region"]+64*i for i,x in enumerate(maps)])).long()
        data["road"]=tensor(np.concatenate([x["road"] for x in maps]))
    else:
        raise ValueError(kind)
    return data


def average(x,index,n):
    totals=x.new_zeros((n,x.shape[1]+1))
    totals.index_add_(0,index,torch.cat([x,torch.ones_like(x[:,:1])],1))
    return totals[:,:-1]/totals[:,-1:].clamp_min(1)


class Junction(nn.Module):
    """For all-turns PFA, upstream/downstream means via vertices equal legal turn means."""
    def __init__(self):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(144,64),nn.GELU(),nn.Linear(64,48))
        self.norm=nn.LayerNorm(48)

    def forward(self,x,u,v,n):
        prior=average(x,v,n)[u]
        following=average(x,u,n)[v]
        return self.norm(x+self.mix(torch.cat([prior,x,following],1)))


def blocks(z):
    b,c,h,w=z.shape
    x=z.reshape(b,c,8,h//8,8,w//8)
    return torch.cat([x.mean((3,5)),x.amax((3,5))],1).flatten(2).transpose(1,2)


class Network(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="G":
            self.stem=nn.Sequential(nn.Linear(14,48),nn.GELU())
            self.steps=nn.ModuleList([Junction() for _ in range(3)])
            self.readout=nn.Linear(96,64)
        elif kind=="C":
            self.vision=Vision()
            self.vision.stages[0][0]=nn.Conv2d(8,32,4,stride=4)
        else:
            raise ValueError(kind)
        self.area=nn.Linear(2,64)
        self.context=nn.Sequential(nn.Linear(11,64),nn.GELU(),nn.Linear(64,128))
        self.mix=nn.ModuleList([Regional(),Regional()])
        for layer in self.mix:
            del layer.od
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))

    def encode(self,m):
        size=len(m["geometry"])
        if self.kind=="C":
            x=m["image"]
            levels=[]
            for stage,proj in zip(self.vision.stages,self.vision.proj):
                x=stage(x)
                levels.append(blocks(proj(x)))
            z=self.vision.pool(torch.cat(levels,-1))
        else:
            x=self.stem(m["road"])
            for layer in self.steps:
                args=(x,m["u"],m["v"],m["nodes"])
                x=checkpoint(layer,*args,use_reentrant=False) if self.training and len(x)>60000 else layer(*args)
            r=m["region"]
            mean=average(x,r,size*64)
            peak=x.new_full(mean.shape,-torch.inf).scatter_reduce_(0,r[:,None].expand_as(x),x,"amax")
            z=self.readout(torch.cat([mean,torch.where(peak.isfinite(),peak,0)],1)).view(size,64,64)
        return z+self.area(blocks(m["mask"][:,None]))

    def forward(self,m,context,owner):
        z=self.encode(m)[owner]
        x=torch.cat([context,m["geometry"][owner]],1)
        scale,bias=self.context(x.sign()*x.abs().log1p()).chunk(2,1)
        z=z*(1+scale[:,None])+bias[:,None]
        for layer in self.mix:
            q=layer.norm(z)
            mask=layer.bias(layer.index).permute(2,0,1).repeat(len(z),1,1)
            z=z+layer.attention(q,q,q,attn_mask=mask,need_weights=False)[0]
            z=z+layer.ff(z)
        raw=self.head(torch.cat([z.mean(1),z.amax(1)],1)).sigmoid()
        # Every non-arrival gets zero utility. Service cannot exceed completion.
        return torch.stack([raw[:,0]*raw[:,1],raw[:,1]],1)
