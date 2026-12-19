"""Controlled C1.2 free-flow offset experiment. No change in parameter count."""
import json
from pathlib import Path
from . import c1_train as trainer
from .c1_train import torch,sha


class Dataset(trainer.Dataset):
    def __init__(self,panel):
        super().__init__(panel)
        spec=json.loads((self.panel/"panel.json").read_bytes())["anchor"]
        if spec["implementation"]!=sha(Path(__file__)):
            raise ValueError("Changed offset implementation")
        self.base=torch.tensor([spec["values"][r["id"]] for r in self.rows],dtype=torch.float32)/100
        if not torch.isfinite(self.base).all() or not ((self.base[:,0]>=0)&
                (self.base[:,0]<=self.base[:,1])&(self.base[:,1]<=1)).all():
            raise ValueError("Invalid static estimates")

    def batch(self,indices,kind,device):
        m,x,o,y,w,keys=super().batch(indices,kind,device)
        m["base"]=self.base[indices].to(device)
        return m,x,o,y,w,keys


def offsets(base):
    u=base[:,0]/base[:,1].clamp_min(1e-6)
    return torch.logit(torch.stack([u,base[:,1]],1).clamp(.02,.98))


class Network(trainer.Network):
    def forward(self,m,context,owner):
        shift=offsets(m["base"][owner])
        hook=self.head.register_forward_hook(lambda module,args,out:out+shift)
        try:
            return super().forward(m,context,owner)
        finally:
            hook.remove()


def fit(*args,**kwargs):
    # Bind only this invocation to the alternate network factory. The shared trainer,
    # optimizer, signature and prior checkpoints keep their original definitions.
    from types import FunctionType
    f=trainer.fit
    run=FunctionType(f.__code__,dict(f.__globals__,Network=Network),f.__name__,f.__defaults__,f.__closure__)
    return run(*args,**kwargs)


if __name__=="__main__":
    import sys
    panel,kind,folder=sys.argv[1:]
    fit(Dataset(panel),kind,71,folder)
