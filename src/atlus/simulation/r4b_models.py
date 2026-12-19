"""Shared residual heads with paired, physically bounded outputs. One map per sparse owner."""
import torch
from torch import nn
from torch.nn import functional as F


def signed(x):
    return x.sign()*x.abs().log1p()


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.GELU(),nn.Dropout(.1),nn.Linear(b,c))


def anchor(logits, pi, service):
    """Solve the common offset and attach its implicit Jacobian."""
    with torch.no_grad():
        lo = -logits.amax(-1)-60
        hi = -logits.amin(-1)+60
        for _ in range(56 if logits.dtype==torch.float64 else 32):
            mid = (lo+hi)/2
            low = (pi*(logits+mid[:,None]).sigmoid()).sum(-1)<service
            lo,hi = torch.where(low,mid,lo),torch.where(low,hi,mid)
        offset = (lo+hi)/2
    x = (logits+offset[:,None]).sigmoid()
    slope = (pi*x*(1-x)).sum(-1).detach().clamp_min(1e-12)
    correction = (service-(pi*x).sum(-1))/slope
    return (logits+(offset+correction-correction.detach())[:,None]).sigmoid()


class Regional(nn.Module):
    def __init__(self):
        super().__init__()
        ids = torch.arange(64)
        xy = torch.stack([ids%8,ids//8],1)
        delta = xy[:,None]-xy[None,:]+7
        self.register_buffer('index',delta[:,:,0]+delta[:,:,1]*15)
        self.bias = nn.Embedding(225,4)
        self.od = nn.Linear(1,4,bias=False)
        self.norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64,4,batch_first=True,dropout=.1)
        self.ff = nn.Sequential(nn.LayerNorm(64),mlp(64,128,64))

    def forward(self,x,od):
        q = self.norm(x)
        bias = self.bias(self.index)+self.od(od.log1p()[...,None])
        mask = bias.permute(0,3,1,2).flatten(0,1)
        x = x+self.attention(q,q,q,attn_mask=mask,need_weights=False)[0]
        return x+self.ff(x)


class ConvBlock(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.depth = nn.Conv2d(n,n,7,padding=3,groups=n)
        self.expand = nn.Sequential(nn.LayerNorm(n),nn.Linear(n,2*n),nn.GELU())
        self.gamma = nn.Parameter(torch.zeros(2*n))
        self.beta = nn.Parameter(torch.zeros(2*n))
        self.out = nn.Linear(2*n,n)

    def forward(self,x):
        z = self.expand(self.depth(x).permute(0,2,3,1))
        g = torch.linalg.vector_norm(z,dim=(1,2),keepdim=True)
        z = z+self.gamma*z*g/(g.mean(-1,keepdim=True)+1e-6)+self.beta
        return x+self.out(z).permute(0,3,1,2)


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList()
        self.proj = nn.ModuleList()
        for a,b,k in [(32,32,4),(32,64,2),(64,96,2)]:
            self.stages.append(nn.Sequential(nn.Conv2d(a,b,k,stride=k),ConvBlock(b),ConvBlock(b)))
            self.proj.append(nn.Conv2d(b,64,1))
        self.pool = nn.Linear(384,64)

    def forward(self,maps):
        dense = []
        for m in maps:
            x = m['image'].new_zeros(65536,32)
            x[m['pixel']] = signed(m['image'])
            dense.append(x.view(256,256,32))
        z = torch.stack(dense).permute(0,3,1,2)
        levels = []
        for stage,proj in zip(self.stages,self.proj):
            z = stage(z)
            h = proj(z)
            levels.extend([F.adaptive_avg_pool2d(h,8),F.adaptive_max_pool2d(h,8)])
        return self.pool(torch.cat(levels,1).flatten(2).transpose(1,2))


def scatter(x,index,n):
    return x.new_zeros(n,x.size(1)).index_add_(0,index,x)


def weighted(x,index,n,w):
    return scatter(x*w[:,None],index,n)/scatter(w[:,None],index,n).clamp_min(1e-8)


class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64,192)
        self.edge = nn.Linear(7,132)
        self.out = nn.Linear(128,64)

    def forward(self,h,i,j,turn):
        q,k,v = self.proj(h).chunk(3,1)
        bias,value,gate = self.edge(turn).split([4,64,64],1)
        score = (q[i]*k[j]).view(-1,4,16).sum(2)/4+bias
        top = score.new_full((len(h),4),-torch.inf)
        top.scatter_reduce_(0,i[:,None].expand_as(score),score.detach(),'amax')
        exp = (score-top[i]).exp()
        alpha = exp/scatter(exp,i,len(h))[i].clamp_min(1e-10)
        val = v[j]+value
        messages = torch.cat([val*alpha.repeat_interleave(16,1),val*gate.sigmoid()],1)
        return self.out(scatter(messages,i,len(h)))


class Round(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.pred,self.succ = Direction(),Direction()
        self.update = nn.Linear(192,128)

    def forward(self,x,m):
        h = self.norm(x)
        i,j,e = m['src'],m['dst'],signed(m['edge'])
        g,v = self.update(torch.cat([h,self.pred(h,j,i,e),self.succ(h,i,j,e)],1)).chunk(2,1)
        return x+g.sigmoid()*v


def prefix(x,start,end,index):
    # Higher precision prevents distant unrelated prefixes contaminating short paths.
    sums = F.pad(x.double().cumsum(0),(0,0,1,0))
    f = (sums[index+1]-sums[start])/(index+1-start)[:,None]
    b = (sums[end]-sums[index])/(end-index)[:,None]
    return f.to(x),b.to(x)


class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(25,64)
        self.rounds = nn.ModuleList(Round() for _ in range(3))
        self.pos = nn.Linear(4,64)
        self.path = nn.Linear(192,128)
        self.pool = nn.Linear(193,64)
        self.norm = nn.LayerNorm(64)

    def encode(self,m):
        x = self.rounds[0](self.embed(signed(m['arc'])),m)
        path,ptr = m['path'],m['offsets']
        index = torch.arange(len(path),device=x.device)
        owner = torch.repeat_interleave(ptr.diff(),output_size=len(path))
        start,end = ptr[owner],ptr[owner+1]
        cumulative = F.pad(m['dist'].double().cumsum(0),(1,0))
        position = torch.stack([(index-start).to(x)/(end-start-1).clamp_min(1),
                    (cumulative[index]-cumulative[start]).to(x).clamp_min(0).log1p(),
                    index==start,index+1==end],1)
        visit = self.norm(x)[path]+self.pos(position)
        f,b = prefix(visit,start,end,index)
        g,v = self.path(torch.cat([visit,f,b],1)).chunk(2,1)
        x = x+scatter(g.sigmoid()*v,path,len(x))/len(m['origin'])
        x = self.rounds[1](x,m)
        a,r,w = m['road'],m['region'],m['length']
        z = x[a]
        peak = z.new_full((64,64),-torch.inf).scatter_reduce_(0,r[:,None].expand_as(z),z,'amax')
        occupancy = scatter(w[:,None],r,64)>0
        pooled = self.pool(torch.cat([weighted(z,r,64,w),weighted(z,r,64,w*m['flow'][a]),
                            torch.where(occupancy,peak,0.),occupancy.to(x)],1))
        return pooled,x,m['origin'][owner]

    def finish(self,m,regions,x,cell):
        x = x+weighted(regions[m['region']],m['road'],len(x),m['length'])
        x = self.rounds[2](x,m)
        origins = weighted(x[m['path']],cell,16,m['dist'])
        return origins,torch.cat([x.mean(0),x.amax(0),signed(x.sum(0))])


class Model(nn.Module):
    def __init__(self,kind,common,changed):
        super().__init__()
        if kind not in ('V','G'):
            raise ValueError(kind)
        self.kind = kind
        self.encoder = Vision() if kind=='V' else Graph()
        self.film = nn.Linear(9,128)
        self.regional = nn.ModuleList([Regional(),Regional()])
        self.global_head = mlp(common+(192 if kind=='V' else 384),96,96)
        self.read = nn.Linear(96,5)
        self.local = mlp(common+96+(64 if kind=='V' else 128),64,1)
        self.gross = mlp(192+64+changed,64,1)

    def forward(self,maps,common,local,change,static,cell_static,same):
        if self.kind=='V':
            tokens = self.encoder(maps)
        else:
            packed = [self.encoder.encode(m) for m in maps]
            tokens = torch.stack([r[0] for r in packed])
        a,b = self.film(common[:,-9:]).chunk(2,1)
        tokens = tokens*(1+a[:,None])+b[:,None]
        od = torch.stack([m['od'] for m in maps])
        for layer in self.regional:
            tokens = layer(tokens,od)
        shared = [tokens.mean(1),tokens.amax(1),tokens.sum(1),common]
        cells = [tokens.reshape(-1,4,2,4,2,64).mean((2,4)).reshape(-1,16,64),local]
        if self.kind=='G':
            o,h = zip(*(self.encoder.finish(m,t,x,c) for m,t,(_,x,c) in zip(maps,tokens,packed)))
            shared.append(torch.stack(h))
            cells.append(torch.stack(o))
        h = self.global_head(torch.cat(shared,1))
        raw = self.read(h)
        mass = F.pad(static,(1,0))
        mass = F.pad(mass,(0,1),value=1).diff().clamp_min(0)
        y = ((mass+.01).log()+raw[:,:4]).softmax(1).cumsum(1)[:,:3]
        y = torch.cat([y,raw[:,4:].sigmoid()],1)
        cells.append(h[:,None].expand(-1,16,-1))
        logits = self.local(torch.cat(cells,2)).squeeze(2)+cell_static.clamp(.01,.99).logit()
        cell = anchor(logits,torch.stack([m['pi'] for m in maps]),y[:,0])
        u,v = h[::2],h[1::2]
        diff = (tokens[::2]-tokens[1::2]).abs().mean(1)
        fraction = self.gross(torch.cat([u+v,(u-v).abs(),diff,change],1)).flatten().sigmoid()
        s,t = y[::2,0],y[1::2,0]
        lower = abs(t-s)
        upper = torch.minimum(t+s,2-t-s)
        gross = torch.where(same,0.,lower+(upper-lower)*fraction)
        return y.reshape(-1,2,4),cell.reshape(-1,2,16),gross


def losses(output,target):
    y,c,g = output
    truth,cells,weights,gross = target
    error = y-truth
    local = c-cells
    absolute = error.square().mean((0,1))
    delta = (error[:,1]-error[:,0]).square().mean(0)
    region = (local.square().sum(1)+(local[:,1]-local[:,0]).square())/3
    return torch.stack([absolute[0],.5*absolute[1],absolute[2],.25*absolute[3],
                        delta[0],.5*delta[2],.25*(g-gross).square().mean(),
                        .5*(region*weights).sum(1).mean()])
