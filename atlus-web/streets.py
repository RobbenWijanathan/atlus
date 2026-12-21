"""Frozen street growth for the presentation. Metric coordinates in a 2.5 km square."""
from copy import copy
from collections import Counter, defaultdict
from math import pi, ceil, log1p
from cmath import phase, rect
import itertools, math, random
from street_profiles import N, profile
import numpy as np
import networkx as nx
import shapely as sh
from shapely.ops import substring
W=2500

def field(seed,scale):
    n=64
    rng=np.random.default_rng(seed)
    k=np.fft.fftfreq(2*n)*2*pi
    blur=n*.04*8**scale
    z=np.fft.ifft2(np.fft.fft2(rng.normal(size=(2*n,2*n)))*
                   np.exp(-.5*(k[:,None]**2+k**2)*blur**2)).real[32:96,32:96]
    # Suppress boundary maxima to avoid artificial edge centers.
    u=np.linspace(-1,1,n)
    z-=z.std()*(u[:,None]**4+u**4)*1.7
    return z.ravel().argsort().argsort().reshape(n,n)/4095

def xy(p):
    return (p.real,p.imag)

def path(points,soft,pin=False):
    """Cubic tangent fillets around open or cyclic control polygons."""
    closed=points[0]==points[-1]
    p=points[:-1] if closed else points
    out=[] if closed else [p[0]]
    for i in (range(len(p)) if closed else range(1,len(p)-1)):
        a,b,c=p[i-1],p[i],p[(i+1)%len(p)]
        radius=min(.49*abs(a-b),.49*abs(c-b))*soft**1.3
        if radius<.35:
            out.append(b)
            continue
        l=b+(a-b)*radius/abs(a-b)
        r=b+(c-b)*radius/abs(c-b)
        if pin and i==0:
            tangent=(r-l)/abs(r-l) if l!=r else 1
            for start,ctrl1,ctrl2,end in [(l,l+.45*(b-l),b-.28*radius*tangent,b),
                                          (b,b+.28*radius*tangent,r+.45*(b-r),r)]:
                for u in np.linspace(0,1,max(5,ceil(radius/6))):
                    z=(1-u)**3*start+3*u*(1-u)**2*ctrl1+3*u*u*(1-u)*ctrl2+u**3*end
                    if not out or z!=out[-1]:out.append(z)
            continue
        s=l+.55*(b-l)
        t=r+.55*(b-r)
        n=max(4,ceil(radius/6))
        for k in range(n+1):
            u=k/n
            out.append((1-u)**3*l+3*u*(1-u)**2*s+3*u*u*(1-u)*t+u**3*r)
    out.append(out[0] if closed else p[-1])
    return sh.LineString(list(map(xy,out)))

class Streets:
    """Parallel to the ordered list of pre-intersection trajectories."""
    def __init__(self,roads,seed,rate):
        self.rows=[]
        self.geometry=roads
        self.direction_rng=random.Random(seed+6711)
        self.rate=rate
        self.groups=[]
        self.by_tip={}
        self.reverted=0
        for road in roads:
            self.append(road,[],1,'main')
            if road.is_ring and self.direction_rng.random()<rate:
                self.circuit([(len(self.rows)-1,1)])

    def append(self,road,parents,rank,kind):
        i=len(self.rows)
        self.rows.append(dict(id=i,parents=parents,children=[],rank=float(rank),kind=kind,
                              length=road.length,sign=0))
        for j in parents:
            self.rows[j]['children'].append(i)
        return i

    def merit(self,j):
        r=self.rows[j]
        # Shrink the density estimate toward a common prior on short streets.
        density=(len(r['children'])+1)/(1+r['length']/200)
        return np.log(density)+.24*r['rank']

    def circuit(self,ids):
        direction=self.direction_rng.choice([-1,1])
        # Prefer opposite flow on a nearby, roughly parallel corridor.
        j,_=ids[0]
        road=self.geometry[j]
        a,b=road.coords[0],road.coords[-1]
        v=complex(*b)-complex(*a)
        if v:
            near=185
            for row in self.rows:
                if not row['sign']:continue
                other=self.geometry[row['id']]
                w=complex(*other.coords[-1])-complex(*other.coords[0])
                if not w:continue
                dot=(v/w).real/abs(v/w)
                if abs(dot)<.91:continue
                d=road.centroid.distance(other.centroid)
                if d<near:
                    direction=-row['sign'] if dot>0 else row['sign']
                    near=d
        for j,sign in ids:self.rows[j]['sign']=sign*direction
        self.groups.append([j for j,_ in ids])

    def close(self,a,b,link):
        # At the instant the two leaves meet, choose coherent travel along
        # both arms and the connector. Never reverse a prior assignment.
        if self.direction_rng.random()>=self.rate:return
        if a==b or any(self.rows[j]['sign'] or self.rows[j]['kind']!='branch' for j in [a,b]):return
        if a in self.rows[b]['parents'] or b in self.rows[a]['parents']:return
        self.circuit([(a,1),(link,1),(b,-1)])

    def compile(self,roads,parts):
        # GEOS preserves source traversal when splitting. Confirm with
        # the tangent of each piece against the nearest source interval.
        lines=np.array([sh.LineString(r) for r in parts],dtype=object)
        mid=sh.line_interpolate_point(lines,.5,normalized=True)
        ids=sh.STRtree(roads).nearest(mid)
        source=np.asarray(roads,dtype=object)[ids]
        pos=sh.line_locate_point(source,mid)
        def delta(ls,m):
            return sh.get_coordinates(sh.line_interpolate_point(ls,m+.00001))-sh.get_coordinates(sh.line_interpolate_point(ls,np.maximum(0,m-.00001)))
        flip=np.sum(delta(source,pos)*delta(lines,sh.length(lines)/2),axis=1)<0
        for i in np.where(flip)[0]:parts[i].reverse()
        return ids.tolist()

    def audit(self,parts,ids):
        # If the final topology cannot support a whole group, keep it two-way.
        node={}
        ends=[(node.setdefault(r[0],len(node)),node.setdefault(r[-1],len(node))) for r in parts]
        adj=[[] for _ in node]
        for (a,b),j,r in zip(ends,ids,parts):
            length=sh.LineString(r).length
            adj[a].append((b,j,1,length))
            adj[b].append((a,j,-1,length))
        def reachable(a,b,limit):
            import heapq
            q=[(0,a)]
            best={a:0}
            while q:
                d,u=heapq.heappop(q)
                if u==b:return True
                if d>best[u]:continue
                for v,j,sign,w in adj[u]:
                    if self.rows[j]['sign']==-sign:continue
                    if d+w<=limit and d+w<best.get(v,1e20):
                        best[v]=d+w
                        heapq.heappush(q,(d+w,v))
            return False
        group={j:g for g in self.groups for j in g}
        for (a,b),j in zip(ends,ids):
            s=self.rows[j]['sign']
            if not s:continue
            if s<0:a,b=b,a
            if not reachable(b,a,1400):
                for k in group[j]:self.rows[k]['sign']=0
                self.reverted+=1
        for row in self.rows:
            row['importance']=round(.5*row['rank']+.5*(1-1/(1+len(row['children'])/3)),5)
        return [self.rows[j]['sign'] for j in ids]

def trunks(anchors,gates,loops,soft,rng,wave=.4):
    pts=anchors+gates
    G=nx.Graph()
    for i,p in enumerate(pts):
        for j,q in enumerate(pts[:i]):
            G.add_edge(i,j,weight=abs(p-q))
    T=nx.minimum_spanning_tree(G)
    for u,v,d in sorted(G.edges(data='weight'),key=lambda e:e[2]):
        if nx.shortest_path_length(T,u,v,weight='weight')>d*(4.8-3*loops):
            T.add_edge(u,v,weight=d)
    if not anchors:
        T=nx.Graph([(0,2),(1,3)])
    # Continue through intervening centers. Keep branching nodes fixed so
    # side corridors always meet the trunk. Round degree-two bends.
    lines=[]
    while T.number_of_edges():
        u=next((u for u in T if T.degree(u)==1),next(u for u in T if T.degree(u)))
        seq=[u]
        while T.degree(u):
            v=min(T[u],key=lambda v:abs(phase((pts[v]-pts[u])/(pts[u]-pts[seq[-2]]))) if len(seq)>1 else v)
            T.remove_edge(u,v)
            seq.append(v)
            u=v
        coords=[]
        for a,b in zip(seq,seq[1:]):
            A,B=pts[a],pts[b]
            coords.append(A)
            delta=B-A
            n=1 if soft>=.95 and not wave else ceil(abs(delta)/510)
            for j in range(1,n):
                coords.append(A+delta*j/n+1j*delta/abs(delta)*rng.uniform(-46,46)*wave)
        coords.append(pts[seq[-1]])
        lines.append(coords)
    counts=Counter(p for r in lines for p in set(r))
    joints={p for r in lines for p in [r[0],r[-1]]}
    result=[]
    for r in lines:
        if r[0]==r[-1] and all(counts[p]==1 for p in r):
            result.append(path(r,soft))
            continue
        start=0
        for j in range(1,len(r)):
            if r[j] in joints:
                result.append(path(r[start:j+1],soft,pin=True))
                start=j
    return result

def coalesce(c):
    """Collapse numerical slivers under one micrometre, keeping edge metadata."""
    from math import dist
    seg=c['roads']
    same=nx.Graph()
    for r in seg:
        if sum(dist(a,b) for a,b in zip(r,r[1:]))<1e-6:
            same.add_edge(tuple(r[0]),tuple(r[-1]))
    if not same:return c
    fix={a:min(cluster) for cluster in nx.connected_components(same) for a in cluster}
    keep=[]
    for i,r in enumerate(seg):
        for k in (0,-1):r[k]=fix.get(tuple(r[k]),r[k])
        if sum(dist(a,b) for a,b in zip(r,r[1:]))>=1e-6:keep.append(i)
    for key in ['roads','signs','street_ids']:c[key]=[c[key][i] for i in keep]
    return c

def local_fields(seed,means,spread,scales,shapes):
    maps=[]
    for j,m in enumerate(means):
        if m in (0,1) or spread[j]==0:maps.append(np.full((64,64),float(m)));continue
        u=field(seed+1907+197*j,scales[j])
        maps.append(profile(m,spread[j],shapes[j])[np.rint(u*(N-1)).astype(int)])
    return np.asarray(maps)
def node(roads,book):
    snapped=False
    try:parts=sh.get_parts(sh.node(sh.MultiLineString(roads)))
    except sh.errors.GEOSException:
        parts=sh.get_parts(sh.union_all(roads,grid_size=.001))
        snapped=True
    pieces=[(list(r.coords),r.length) for r in parts]
    degree=Counter(p for r,l in pieces for p in (r[0],r[-1]))
    seg=[r for r,l in pieces if l>.08 or min(degree[r[0]],degree[r[-1]])>1]
    ids=book.compile(roads,seg)
    return seg,ids,snapped

def build(c):
    coords=[];node={};paths=[];adj=defaultdict(list);triples=[]
    def add(pt):
        coords.append(pt)
        return len(coords)-1
    for r,s in zip(c['roads'],c['street_ids']):
        ids=[]
        for j,pt in enumerate(r):
            if j:
                a=complex(*r[j-1]);d=complex(*pt)-a
                n=ceil(abs(d)/12)
                for i in range(1,n):
                    b=a+d*(i/n)
                    ids.append(add((b.real,b.imag)))
            if j==0 or j==len(r)-1:
                if tuple(pt) not in node:node[tuple(pt)]=add(pt)
                ids.append(node[tuple(pt)])
            else:ids.append(add(pt))
        paths.append(ids)
        triples.extend(zip(ids,ids[1:],ids[2:]))
        adj[ids[0]].append((ids[1],s))
        adj[ids[-1]].append((ids[-2],s))
    for j,arms in adj.items():
        for (i,s),(k,t) in itertools.combinations(arms,2):
            if len(arms)==2 or s==t:triples.append((i,j,k))
    return np.asarray(coords),paths,np.array(triples).T,adj

def relax_layout(seg,ids,grid,mode,steps,forks,orthogrid,book,seed,broad=True,emerge=True):
    # Joint angle forces, optional long chords, and shared junctions.
    if not steps or (not grid.max() and not forks.max()):return seg,0.,0
    x,paths,(i,j,k),adj=build(dict(roads=seg,street_ids=ids))
    # Eligible forks compete with a through continuation only when the
    # arms have usable space and comparable ranks. No minimum target count.
    fork_nodes=[];neighbors=[]
    for pt,arms in adj.items():
        if len(arms)!=3:continue
        u,v=np.clip((x[pt]*64/W).astype(int),0,63)
        ids_here=[s for _,s in arms]
        gap=np.ptp([book.rows[s]['rank'] for s in ids_here])
        if any(book.rows[s]['kind']=='main' for s in ids_here):continue
        near=[p for p,_ in arms]
        rays=x[near]-x[pt]
        if np.linalg.norm(rays,axis=1).min()<2:continue
        coin=random.Random(seed*10000019+sum((q+1)*i for q,i in enumerate(sorted(ids_here)))).random()
        if emerge:
            roles=[book.rows[s]['role'] for s in ids_here]
            gap=max(roles)-min(roles)
        if coin<forks[u,v]*(1-.52*orthogrid[u,v])*(1-.7*gap):
            fork_nodes.append(pt);neighbors.append(near)
    if fork_nodes:
        mask=~np.isin(j,fork_nodes)
        i,j,k=i[mask],j[mask],k[mask]
    a=np.linalg.norm(x[i]-x[j],axis=1);b=np.linalg.norm(x[k]-x[j],axis=1)
    u,v=np.clip((x[j]*64/W).astype(int),0,63).T
    w=grid[u,v]
    # Signed turning angle per metre of reference arc length. Compare
    # adjacent turns using consistent traversal on a continuation.
    edge={};pairs=[]
    for t,(p,q,r) in enumerate(zip(i,j,k)):
        for f in [(p,q),(q,r)]:
            key=tuple(sorted(f))
            if key in edge:
                other,orig=edge[key]
                pairs.append((other,t,1 if orig==f else -1))
            else:edge[key]=(t,f)
    left,right,orient=np.array(pairs,dtype=int).reshape(-1,3).T
    alpha={'bend':1.,'change':0.,'both':.68}[mode]
    # Regularized arc length and per-triple conditioning for tiny fragments.
    span=np.maximum((a+b)*.5,4.)
    rate=np.minimum(np.minimum(a,b),10.)**2
    fixed=[p for p,arms in adj.items() if len(arms)==1]
    strength=w**2
    if fork_nodes:
        fn=np.asarray(fork_nodes);nb=np.asarray(neighbors)
        original=x[nb]-x[fn,None]
        lens=np.linalg.norm(original,axis=2)
        # Fixed stable first estimate of the balanced junction position.
        aim=(original/lens[:,:,None]).sum(1)*np.minimum(10,lens.mean(1))[:,None]*.54
        aim/=np.maximum(1,np.linalg.norm(aim,axis=1)[:,None]/5)
    z=x[:,0]+1j*x[:,1]
    y=z.copy()
    if fork_nodes:aim=aim[:,0]+1j*aim[:,1]
    def accumulate(idx,f):
        return np.bincount(idx,f.real,minlength=len(z))+1j*np.bincount(idx,f.imag,minlength=len(z))
    if alpha<1:
        coef=(1-alpha)*.25*np.minimum(strength[left],strength[right])*np.minimum(span[left],span[right])**2
    if broad:
        # Continue in both directions across street splits, up to six intervals.
        nxt={}
        for p,q,r in zip(i,j,k):
            nxt[p,q]=r
            nxt[r,q]=p
        # Weights interpolate in reference arc length.
        def distance(start):
            prev=j.copy();ix=start.copy();dist=abs(z[start]-z[j])
            for _ in range(5):
                dest=np.fromiter((nxt.get((p,q),q) for p,q in zip(prev,ix)),int,len(ix))
                dist+=abs(z[dest]-z[ix])
                prev,ix=ix,dest
            return dist,ix
        a,h=distance(i);b,t=distance(k)
        share=a/np.maximum(a+b,1e-8)
        pull=.31*strength*np.minimum(1,np.minimum(a,b)/30)
    for iteration in range(steps):
        l=y[j]-y[i];r=y[k]-y[j]
        turn=np.angle(r*l.conjugate())
        f=alpha*strength*turn
        if alpha<1:
            curv=turn/span
            e=coef*(curv[left]-orient*curv[right])
            f+=(np.bincount(left,e,minlength=len(j))-np.bincount(right,orient*e,minlength=len(j)))/span
        g=1j*rate*f
        gl=g*l/np.maximum(1.,l.real**2+l.imag**2)
        gr=g*r/np.maximum(1.,r.real**2+r.imag**2)
        grad=accumulate(i,gl)+accumulate(k,gr)-accumulate(j,gl+gr)
        if broad and iteration%3==0:
            offset=y[j]-((1-share)*y[h]+share*y[t])
            grad+=accumulate(j,pull*offset/np.maximum(1,abs(offset)/20))
        if fork_nodes:grad[fn]+=2.5*(y[fn]-z[fn]-aim)
        y-=.061*(grad+(y-z)*.031)
        y[fixed]=z[fixed]
    y=np.clip(np.column_stack([y.real,y.imag]),3.9,W-3.9)
    blocked=set()
    for attempt in range(8):
        out=[list(map(tuple,y[p].tolist())) for p in paths]
        lines=sh.MultiLineString(out)
        if lines.is_simple:
            return out,float(np.linalg.norm(y-x,axis=1).sum()),len(blocked)
        ls=sh.get_parts(lines)
        m,n=sh.STRtree(ls).query(ls,predicate='intersects')
        bad=set(np.flatnonzero(~sh.is_simple(ls)))
        for u,v in zip(m[m<n],n[m<n]):
            if not sh.is_simple(sh.MultiLineString([ls[u],ls[v]])):bad.update([u,v])
        for u in bad:blocked.update(paths[u])
        y[list(blocked)]=x[list(blocked)]
    return seg,0.,len(x)

def restore_streets(roads,seg,ids):
    # GEOS orders pieces along each source. Reject an entire interim step
    # if a split cannot be reassembled exactly.
    grouped=[[] for _ in roads]
    for row,j in zip(seg,ids):
        line=grouped[j]
        if line and line[-1]!=row[0]:return False
        line.extend(row[1:] if line else row)
    if any(len(r)<2 for r in grouped):return False
    roads[:]=[sh.LineString(r) for r in grouped]
    return True

def optimize(seg,ids,grid,mode,steps,forks,orthogrid,book,seed,broad=True,emerge=True):
    # Joint angle forces, optional long chords, and shared junctions.
    if not steps or (not grid.max() and not forks.max()):return seg,0.,0
    x,paths,(i,j,k),adj=build(dict(roads=seg,street_ids=ids))
    # Eligible forks compete with a through continuation only when the
    # arms have usable space and comparable ranks. No minimum target count.
    fork_nodes=[];neighbors=[]
    for pt,arms in adj.items():
        if len(arms)!=3:continue
        u,v=np.clip((x[pt]*64/W).astype(int),0,63)
        ids_here=[s for _,s in arms]
        gap=np.ptp([book.rows[s]['rank'] for s in ids_here])
        if any(book.rows[s]['kind']=='main' for s in ids_here):continue
        near=[p for p,_ in arms]
        rays=x[near]-x[pt]
        if np.linalg.norm(rays,axis=1).min()<2:continue
        coin=random.Random(seed*10000019+sum((q+1)*i for q,i in enumerate(sorted(ids_here)))).random()
        if emerge:
            roles=[book.rows[s]['role'] for s in ids_here]
            gap=max(roles)-min(roles)
        if coin<forks[u,v]*(1-.52*orthogrid[u,v])*(1-.7*gap):
            fork_nodes.append(pt);neighbors.append(near)
    if fork_nodes:
        mask=~np.isin(j,fork_nodes)
        i,j,k=i[mask],j[mask],k[mask]
    a=np.linalg.norm(x[i]-x[j],axis=1);b=np.linalg.norm(x[k]-x[j],axis=1)
    u,v=np.clip((x[j]*64/W).astype(int),0,63).T
    w=grid[u,v]
    # Signed turning angle per metre of reference arc length. Compare
    # adjacent turns using consistent traversal on a continuation.
    edge={};pairs=[]
    for t,(p,q,r) in enumerate(zip(i,j,k)):
        for f in [(p,q),(q,r)]:
            key=tuple(sorted(f))
            if key in edge:
                other,orig=edge[key]
                pairs.append((other,t,1 if orig==f else -1))
            else:edge[key]=(t,f)
    left,right,orient=np.array(pairs,dtype=int).reshape(-1,3).T
    alpha={'bend':1.,'change':0.,'both':.68}[mode]
    # Regularized arc length and per-triple conditioning for tiny fragments.
    a0,b0=a,b
    span=np.maximum((a+b)*.5,4.)
    rate=np.minimum(np.minimum(a,b),10.)**2
    fixed=[p for p,arms in adj.items() if len(arms)==1]
    strength=.62*w**.85
    if fork_nodes:
        fn=np.asarray(fork_nodes);nb=np.asarray(neighbors)
        original=x[nb]-x[fn,None]
        lens=np.linalg.norm(original,axis=2)
        # Fixed stable first estimate of the balanced junction position.
        aim=(original/lens[:,:,None]).sum(1)*np.minimum(10,lens.mean(1))[:,None]*.54
        aim/=np.maximum(1,np.linalg.norm(aim,axis=1)[:,None]/5)
    z=x[:,0]+1j*x[:,1]
    y=z.copy()
    if fork_nodes:aim=aim[:,0]+1j*aim[:,1]
    def accumulate(idx,f):
        return np.bincount(idx,f.real,minlength=len(z))+1j*np.bincount(idx,f.imag,minlength=len(z))
    if alpha<1:
        coef=(1-alpha)*.25*np.minimum(strength[left],strength[right])*np.minimum(span[left],span[right])**2
    # On each open chain, minimize stretch by interpolation along the straight
    # chord. Limit displacement, preserving shared junctions and circular roads.
    target=z.copy()
    if broad:
        hop={}
        for p,q,r in zip(i,j,k):
            if len(adj.get(q,()))<=2:
                hop[p,q]=r;hop[r,q]=p
        visited=set()
        for path in paths:
            for p,q in ((path[0],path[1]),(path[-1],path[-2])):
                if (q,p) in hop or (p,q) in visited:continue
                chain=[p]
                while (p,q) not in visited:
                    visited.add((p,q));visited.add((q,p))
                    chain.append(q)
                    if (p,q) not in hop:break
                    p,q=q,hop[p,q]
                if len(chain)<3 or chain[0]==chain[-1]:continue
                v=z[chain]
                arc=np.r_[0,np.cumsum(abs(np.diff(v)))]
                chord=v[0]+(v[-1]-v[0])*arc/max(arc[-1],1e-7)
                offset=chord-v
                target[chain]=v+offset/max(1,abs(offset).max()/min(95,.17*arc[-1]))
        # Continue in both directions across street splits, up to six intervals.
        # One lookup per oriented edge. At a dead end the extra
        # sentinel maps to itself so the remaining hops add zero.
        src=np.r_[i,k]
        dst=np.r_[j,j]
        outputs=np.r_[k,i]
        lookup={}
        for idx,(u,v,w0) in enumerate(zip(i,j,k)):
            lookup[u,v]=idx
            lookup[w0,v]=idx+len(j)
        stop=len(src)
        nxt=np.fromiter((lookup.get((u,v),stop) for u,v in zip(dst,outputs)),int,stop)
        nxt=np.r_[nxt,stop]
        current=np.arange(stop)
        padded=np.r_[outputs,0]
        dist=abs(z[outputs]-z[dst])
        ix=outputs.copy()
        for _ in range(5):
            current=nxt[current]
            dest=np.where(current==stop,ix,padded[current])
            dist+=abs(z[dest]-z[ix])
            ix=dest
        # i,j -> k walks to the right. k,j -> i walks to the left.
        b,a=np.split(dist,2)
        t,h=np.split(ix,2)
        share=a/np.maximum(a+b,1e-8)
        pull=.13*strength*np.minimum(1,np.minimum(a,b)/30)
    tension=.055*strength
    # Arc-length weighted diffusion along continuing streets. Move adjacent
    # vertices together. Short sample intervals get less influence on long ones.
    share_local=a0/(a0+b0)
    for iteration in range(steps):
        l=y[j]-y[i];r=y[k]-y[j]
        turn=np.angle(r*l.conjugate())
        f=alpha*strength*turn
        if alpha<1:
            curv=turn/span
            e=coef*(curv[left]-orient*curv[right])
            f+=(np.bincount(left,e,minlength=len(j))-np.bincount(right,orient*e,minlength=len(j)))/span
        g=1j*rate*f
        gl=g*l/np.maximum(1.,l.real**2+l.imag**2)
        gr=g*r/np.maximum(1.,r.real**2+r.imag**2)
        grad=accumulate(i,gl)+accumulate(k,gr)-accumulate(j,gl+gr)
        if broad:grad+=accumulate(j,tension*(y[j]-target[j]))
        if broad and iteration%3==0:
            offset=y[j]-((1-share)*y[h]+share*y[t])
            grad+=accumulate(j,pull*offset/np.maximum(1,abs(offset)/20))
        if fork_nodes:grad[fn]+=2.5*(y[fn]-z[fn]-aim)
        # Damp small-scale oscillation even when the original samples
        # have uneven spacing. Limit the chord term near junctions.
        offset=y[j]-((1-share_local)*y[i]+share_local*y[k])
        grad+=accumulate(j,4.6*strength*offset)
        y-=.052*(grad+(y-z)*.018)
        y[fixed]=z[fixed]
    ux,uy=np.clip((x*64/W).astype(int),0,63).T
    blend=grid[ux,uy]**.78
    if fork_nodes:blend[fn]=1
    y=z+blend*(y-z)
    y=np.clip(np.column_stack([y.real,y.imag]),3.9,W-3.9)
    blocked=set()
    # Backtrack locally before reverting a stretch. Keep every shared
    # junction at a single position across all incident roads.
    proposal=y.copy()
    factor=np.ones(len(x))
    # Build GEOS lines in a single batch. During backtracking only test
    # changed roads against the network after the first full pass.
    flat=np.concatenate(paths)
    owners=np.repeat(np.arange(len(paths)),[len(p) for p in paths])
    active=np.arange(len(paths))
    for attempt in range(16):
        ls=sh.linestrings(y[flat],indices=owners)
        if sh.is_simple(sh.multilinestrings(ls)):
            out=[list(map(tuple,y[p].tolist())) for p in paths]
            return out,float(np.linalg.norm(y-x,axis=1).sum()),len(blocked)
        m,n=sh.STRtree(ls).query(ls[active],predicate='intersects')
        m=active[m]
        keep=m!=n
        if attempt==0:keep=m<n
        pairs=np.column_stack((m[keep],n[keep]))
        bad=set(active[~sh.is_simple(ls[active])])
        if len(pairs):
            bad.update(pairs[~sh.is_simple(sh.multilinestrings(ls[pairs]))].ravel())
        impacted={p for u in bad for p in paths[u]}
        if not impacted:
            # Fall back to a complete check for a nonlocal conflict.
            active=np.arange(len(paths))
            continue
        blocked.update(impacted)
        ix=list(impacted)
        moved=np.zeros(len(x),bool)
        moved[ix]=True
        active=np.unique(owners[moved[flat]])
        factor[ix]=np.maximum(0,factor[ix]-(.125 if attempt<8 else 1))
        y[ix]=x[ix]+factor[ix,None]*(proposal[ix]-x[ix])
    return seg,0.,len(x)

def stretched(c):
    start=len(c['streets'])-len(c['intercepts'])
    joins={k:r for k,r in enumerate(c['intercepts'],start) if r[3]}
    for k,(j,r) in enumerate(zip(c['street_ids'],c['roads'])):
        if j in joins:
            initial=joins[j][2]
            final=sum(math.dist(x,y) for x,y in zip(r,r[1:]))
            if final>2*initial+5:yield k,initial,final

def refit(c):
    roads=c['roads']
    problems=list(stretched(c))
    if not problems:return []
    inc=defaultdict(list)
    for k,r in enumerate(roads):
        for t in (0,-1):inc[tuple(r[t])].append((k,t))
    fixed=[]
    for k,initial,final in problems:
        sides=[[(i,t) for i,t in inc[tuple(p)] if i!=k] for p in (roads[k][0],roads[k][-1])]
        if any(len(q)!=1 for q in sides):continue
        (l,u),(r,v)=[q[0] for q in sides]
        if l==r:continue
        a=sh.LineString(roads[l][::-1] if u==0 else roads[l])
        b=sh.LineString(roads[r][::-1] if v==-1 else roads[r])
        # Leave all real junctions in place. Give the continuation a common
        # tangent on each approach and put its two seams back near each other.
        for factor in (1.5,1.,.5):
            reach=min(factor*final,.7*a.length,.7*b.length)
            if reach<3:continue
            left=list(substring(a,0,a.length-reach).coords)
            right=list(substring(b,reach,b.length).coords)
            p,q=np.array(left[-1]),np.array(right[0])
            unit=lambda z:z/max(1e-9,np.linalg.norm(z))
            arm=np.linalg.norm(q-p)/3
            m=p+arm*unit(p-left[-2]);n=q-arm*unit(right[1]-q)
            t=np.linspace(0,1,65)[:,None]
            points=(1-t)**3*p+3*t*(1-t)**2*m+3*t*t*(1-t)*n+t**3*q
            if points.min()<3.9 or points.max()>2496.1:continue
            line=sh.LineString(points)
            if not line.is_simple or line.length>2*reach+final or line.length<=initial:continue
            x=(line.length-initial)/2;y=line.length-x
            mid=list(substring(line,x,y).coords)
            left+=list(substring(line,0,x).coords)[1:]
            right=list(substring(line,y,line.length).coords)[:-1]+right
            left[-1]=mid[0];right[0]=mid[-1]
            candidate=roads.copy()
            candidate[l]=left[::-1] if u==0 else left
            candidate[r]=right[::-1] if v==-1 else right
            candidate[k]=mid
            if sh.is_simple(sh.MultiLineString(candidate)):
                roads[:]=candidate
                fixed.append(c['street_ids'][k])
                break
    return fixed

def expendable(length,approach,continuation,tail,weight):
    """Compare keeping a third arm with joining two open stretches.
    The length ratio penalizes shortening equal-sized arms. Estimated local
    demand along the loss of access increases the penalty in developed areas.
    The weights are design parameters, not measured traffic demand.
    """
    # Keep P7's short free-tip behavior. For longer arms compare whole
    # streets, as unrelated junctions can split an approach into tiny pieces.
    if length<48:return True
    if min(approach,continuation)<=0:return False
    z=sh.LineString(tail)
    exposure=sum(weight(complex(*z.interpolate(u,normalized=True).coords[0]))
                 for u in (.125,.375,.625,.875))/4
    return length*(3+2*exposure)<min(approach,continuation)

def close_gaps(seg,ids,book,where,budget,weight):
    """Consider every dangling end against nearby streets regardless of age."""
    import networkx as nx
    from shapely.ops import substring as cut
    lines=np.array([sh.LineString(r) for r in seg],dtype=object)
    idx=sh.STRtree(lines)
    length=sh.length(lines)
    graph=nx.Graph()
    adj=defaultdict(list)
    for j,r in enumerate(seg):
        graph.add_edge(r[0],r[-1],weight=length[j])
        adj[r[0]].append(j);adj[r[-1]].append(j)
    weight_base=np.mean([where(complex(*p))[1] for p in adj])
    where_mean=np.mean([where(complex(*p))[2] for p in adj])
    candidates=[]
    for pt,arms in adj.items():
        if len(arms)!=1:continue
        i=arms[0]
        if length[i]<48 or min(*pt, W-pt[0],W-pt[1])<12:continue
        p=sh.Point(pt)
        loop=where(complex(*pt))[2]
        if loop<.04 or random.Random(int(pt[0]*103+pt[1]*7001)).random()>min(1,(loop/max(.01,where(complex(*pt))[1]))**2):continue
        reach=min(1.,(length[i]/180)**1.35)
        radius=(32+146*loop)*(.1+.9*reach)
        near=idx.query(p,predicate='dwithin',distance=radius)
        if len(near)<2:continue
        tip=complex(*pt)
        heading=phase(tip-complex(*lines[i].interpolate(min(12,length[i]*.8) if seg[i][0]==pt else max(length[i]*.2,length[i]-12)).coords[0]))
        for j in near[np.argsort(sh.distance(lines[near],p))[:6]]:
            if j==i or ids[i]==ids[j]:continue
            r=seg[j];t=lines[j].project(p)
            if t<15:t=0.
            elif length[j]-t<15:t=length[j]
            q=r[0] if not t else r[-1] if t==length[j] else lines[j].interpolate(t).coords[0]
            z=complex(*q)-tip
            gap=abs(z)
            if length[i]<65 and gap>3+10*loop:continue
            if gap<2 or gap>radius or q in (seg[i][0],seg[i][-1]):continue
            turn=abs(phase(z/rect(1,heading)))
            if turn>1.42:continue
            if q in adj and len(adj[q])>=4:continue
            if q in adj and len(adj[q])==1:
                nxt=complex(*(r[1] if not t else r[-2]))-complex(*q)
                if abs(phase(nxt/z))>1.85:continue
            elif q not in adj:
                tangent=complex(*lines[j].interpolate(t+4).coords[0])-complex(*lines[j].interpolate(t-4).coords[0])
                if abs((tangent/z).imag)<.47*abs(tangent/z):continue
            score=gap*(1+turn*.65)/(1+loop)/(1+reach*4)
            candidates.append((score,gap,i,int(j),pt,q,t))
    changes=[];busy=set();added=[];extra=0.;extended_cut=0.
    for score,gap,i,j,pt,q,t in sorted(candidates):
        if i in busy or j in busy or extra+gap>min(.036,.009*(where_mean/max(.01,weight_base))**2.5)*budget:continue
        r=seg[j]
        if graph.degree(pt)!=1:continue
        # A bridge is useful only if an existing route is appreciably longer.
        cutoff=max(250.,gap*4.)
        d=nx.single_source_dijkstra_path_length(graph,pt,cutoff=cutoff)
        if min(d.get(r[0],1e6)+t,d.get(r[-1],1e6)+length[j]-t)<cutoff:continue
        link=sh.LineString([pt,q])
        hits=idx.query(link,predicate='intersects')
        if any(k not in (i,j) and q not in (seg[k][0],seg[k][-1]) for k in hits):continue
        if any(link.intersects(a) for a in added):continue
        parts=[r];trim=0.
        if 0<t<length[j]:
            parts=[list(cut(lines[j],0,t).coords),list(cut(lines[j],t,length[j]).coords)]
            parts[0][-1]=parts[1][0]=q
            # A degree-one tail has no intervening junction after noding.
            # Check the evolving graph as an earlier link can claim its end.
            row=book.rows[ids[j]]
            if row['kind']=='branch' and not row['sign']:
                for end,dist in ((0,t),(-1,length[j]-t)):
                    tip=r[end]
                    if graph.degree(tip)!=1:continue
                    if dist>=48 and (min(*tip,W-tip[0],W-tip[1])<12 or extended_cut+dist>.02*budget):continue
                    if expendable(dist,book.rows[ids[i]]['length'],row['length']-dist,parts[end],weight):
                        parts=[parts[-1 if end==0 else 0]]
                        trim=dist
                        break
        if not sh.is_simple(sh.MultiLineString([seg[i],*parts,[pt,q]])):continue
        if not graph.has_edge(r[0],r[-1]):continue
        graph.remove_edge(r[0],r[-1])
        for a in parts:graph.add_edge(a[0],a[-1],weight=sh.LineString(a).length)
        graph.add_edge(pt,q,weight=gap)
        busy.update([i,j])
        added.append(link)
        changes.append((i,j,parts,[pt,q],gap,trim,t>0 and t<length[j]))
        extra+=gap
        if trim>=48:extended_cut+=trim
    out=seg.copy();newids=ids.copy();positions=[]
    for i,j,parts,link,*_ in changes:
        out[j]=parts[0]
        if len(parts)>1:out.append(parts[1]);newids.append(ids[j])
        positions.append(len(newids));out.append(link);newids.append(len(book.rows))
    if changes and not sh.is_simple(sh.MultiLineString(out)):return seg,ids,[]
    summary=[]
    for i,j,parts,link,gap,trim,interior in changes:
        u,v=ids[i],ids[j]
        lid=book.append(sh.LineString(link),[u,v],min(book.rows[u]['rank'],book.rows[v]['rank']),'join')
        newids[positions[len(summary)]]=lid
        summary.append([u,v,gap,trim,bool(interior),link])
    return out,newids,summary


def select_links(seg,ids,book,grid,seed,base,budget):
    """Keep a spanning forest and vary only optional two-ended links."""
    import networkx as nx
    graph=nx.Graph()
    index=defaultdict(list)
    for k,(r,sid) in enumerate(zip(seg,ids)):
        index[sid].append(k)
        graph.add_edge(r[0],r[-1])
    candidates=[]
    for sid,parts in index.items():
        row=book.rows[sid]
        if row['kind']!='join' or len(parts)!=1:continue
        k=parts[0];a,b=seg[k][0],seg[k][-1]
        if graph.degree(a)!=2 or graph.degree(b)!=2:continue
        x,y=(np.array(a)+b)*.5
        f=grid[int(x*64/W),int(y*64/W)]
        coin=random.Random(seed*1000003+sid).random()
        candidates.append((f/max(base[int(x*64/W),int(y*64/W)],.01)-coin,k,a,b))
    skip=set();removed=0
    for score,k,a,b in sorted(candidates):
        if score>=0:break
        size=sh.LineString(seg[k]).length
        if removed+size>.037*budget:continue
        graph.remove_edge(a,b)
        if nx.has_path(graph,a,b):
            skip.add(k);removed+=size
        else:graph.add_edge(a,b)
    if skip:
        for group in book.groups:
            if any(i in group for i in (ids[k] for k in skip)):
                for i in group:book.rows[i]['sign']=0
    return ([r for k,r in enumerate(seg) if k not in skip],
            [s for k,s in enumerate(ids) if k not in skip])

class IndexedStreets(Streets):
    def circuit(self,ids):
        # Endpoints and centroids stay fixed until a growth update
        # replaces the geometry. Cache by identity, preserving tie order.
        if not hasattr(self,'_directions'):self._directions={}
        def data(sid):
            line=self.geometry[sid]
            item=self._directions.get(sid)
            if item is None or item[0] is not line:
                pts=line.coords
                item=(line,complex(*pts[-1])-complex(*pts[0]),line.centroid)
                self._directions[sid]=item
            return item
        direction=self.direction_rng.choice([-1,1])
        _,v,center=data(ids[0][0])
        if v:
            near=185
            for row in self.rows:
                if not row['sign']:continue
                _,w,pt=data(row['id'])
                if not w:continue
                dot=(v/w).real/abs(v/w)
                if abs(dot)<.91:continue
                d=center.distance(pt)
                if d<near:
                    direction=-row['sign'] if dot>0 else row['sign']
                    near=d
        for j,sign in ids:self.rows[j]['sign']=sign*direction
        self.groups.append([j for j,_ in ids])

def clone(state):
    # Coordinates are immutable tuples. Only duplicate mutable containers.
    seg,ids,snapped,events,book,major,align,anchors,spans,joins,travel,blocks,frames=state
    b=copy(book)
    b.rows=[dict(row,parents=row['parents'].copy(),children=row['children'].copy()) for row in book.rows]
    b.groups=[list(group) for group in book.groups]
    b.direction_rng=copy(book.direction_rng)
    b._directions={}
    return ([list(r) for r in seg],ids.copy(),snapped,[list(e) for e in events],b,major,align,anchors,spans.copy(),
            [list(r) for r in joins],travel.copy(),blocks.copy(),[[list(r) for r in frame] for frame in frames])

_cache={}
_linked={}

def reference(params,**opts):
    """Snapshot of layout inputs editable without choosing new target locations."""
    return (params[3],params[0],params[5],opts.get('fork',.58),
            *[tuple(opts.get(name,[base]*8)[j] for j in (1,2,6))
              for name,base in [('spread',0.),('scales',.45),('shapes',.5)]])

def generate(seed,params,leaf=None,hierarchy=.65,alignment=None,preference=.45,wave=.4,oneway=.45,spread=(0,)*8,scales=(.45,)*8,shapes=(.5,)*8,density_shape=.5,mode='both',locality=.48,fork=.58,during=True,record=False,modulate=True,broad=True,emerge=True,bridge=True,fidelity=True,layout=None):
    den,con,scale,loops,orth,soft=np.array(params)/100
    rng=random.Random(seed)
    means=[orth,soft,loops,.5+.5*preference,hierarchy,locality,fork,oneway]
    final=local_fields(seed,means,spread,scales,shapes)
    if layout is None:
        layout=reference(params,fork=fork,spread=spread,scales=scales,shapes=shapes)
    base_conn,base_den,base_soft,fork,*locked=layout
    requested=loops
    loops=base_conn/100
    soft=base_soft/100
    means[1]=soft;means[6]=fork;means[2]=loops
    spread,scales,shapes=map(list,(spread,scales,shapes))
    for values,pair in zip((spread,scales,shapes),locked):
        values[1],values[2],values[6]=pair
    grids=local_fields(seed,means,spread,scales,shapes)
    base_budget=(5+17*(base_den/100))*W**2/1000
    def where(p):return grids[:,min(63,max(0,int(p.real*64/W))),min(63,max(0,int(p.imag*64/W)))]
    rank=field(seed,scale)
    intensity=.05+.95*profile(1.,con*.55,density_shape,12.)[np.rint(rank*(N-1)).astype(int)]
    intensity/=intensity.mean()
    def weight(p):
        return intensity[min(63,int(p.real*64/W)),min(63,int(p.imag*64/W))]
    key=(seed,tuple(params[:3])+tuple(params[4:5]),layout,leaf,alignment,wave,tuple(means),tuple(spread),tuple(scales),
         tuple(shapes),density_shape,during,record,modulate,emerge,bridge,fidelity)
    budget=(5+17*den)*W**2/1000
    if key in _cache:
        seg,ids,snapped,intercepts,book,major,align,anchors,spans,joins,travel,blocks,snapshots=clone(_cache[key])
    else:
        peaks=[]
        for i,j in zip(*np.where(rank>.85)):
            if rank[i,j]==rank[max(0,i-2):i+3,max(0,j-2):j+3].max():
                peaks.append(complex(i+.5,j+.5)*W/64)
        anchors=[p for p in sorted(peaks,key=weight,reverse=True)
                 if weight(p)>1.25 and 100<p.real<W-100 and 100<p.imag<W-100]
        gates=[(complex(W*rng.uniform(.17,.83),35)-1250-1250j)*1j**i+1250+1250j for i in range(4)]
        roads=trunks(anchors,gates,loops,soft,rng,wave)
        book=IndexedStreets(roads,seed,oneway)
        for row in book.rows:row['role']=1.
        major=len(roads)
        budget=(5+17*den)*W**2/1000
        used=sum(r.length for r in roads)
        leaf_override=leaf
        prng=random.Random(seed+443)
        align=prng.uniform(.10,.85) if alignment is None else alignment
        axis=phase(gates[2]-gates[0])
        # Continuous demand points. Retain distance to nearest service and
        # prioritize the worst weighted gaps as the street budget fills.
        gen=np.random.default_rng(seed+652)
        points=gen.uniform(26,W-26,4000)+1j*gen.uniform(26,W-26,4000)
        importance=intensity[(points.real*64/W).astype(int),(points.imag*64/W).astype(int)]**.72
        dist=np.full(len(points),np.inf)
        def serve(line):
            # Sample at most every 24 m for queue ordering only. Exact projection
            # onto the winning development point's nearest street follows below.
            arr=sh.get_coordinates(line)
            s=np.linspace(0,line.length,ceil(line.length/24)+1)
            knots=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arr,axis=0),axis=1))]
            samples=np.interp(s,knots,arr[:,0]+1j*arr[:,1])
            for p in samples:
                np.minimum(dist,abs(points-p),out=dist)
        for r in roads:serve(r)
        boundary=sh.box(4,4,W-4,W-4)
        leaves={}
        joins=[]
        spans=[]
        def add(r):
            nonlocal used
            used+=r.length
            roads.append(r)
            serve(r)
        sites=defaultdict(list)
        snapshots=[]
        travel=[]
        blocks=[]
        def advance():
            nonlocal used
            seg,ids,_=node(roads,book)
            out,shift,block=relax_layout(seg,ids,grids[1],'both',14,grids[6],grids[0],book,seed,True,emerge)
            if not restore_streets(roads,out,ids):shift=-1
            else:
                dist.fill(np.inf)
                for r in roads:serve(r)
                for tip in list(leaves):
                    r=roads[book.by_tip[tip]]
                    if tip!=complex(*r.coords[-1]):del leaves[tip]
                    else:leaves[tip]=phase(tip-complex(*r.coords[-2]))
            blocks.append(block)
            travel.append(shift)
            used=sum(r.length for r in roads)

        epoch=.35
        mark=.25
        # Maintain the object array incrementally. Reuse the spatial
        # index on rejected steps, rebuilding after additions or movement.
        indexed=np.empty(len(roads)+2*len(points),dtype=object)
        indexed_count=0
        for step in range(len(points)):
            if step>=1800 and used>=.99*budget:break
            if record:
                while mark<1 and used>=budget*mark:
                    snapshots.append([list(r.coords) for r in roads])
                    mark+=.25
            if during and (soft or fork) and used>=base_budget*epoch and epoch<.99:
                advance()
                indexed_count=0
                epoch+=.35
            if budget-used<22:break
            rng=random.Random(seed*10000+step)
            k=np.argmax(dist*importance)
            target=points[k]
            importance[k]=0
            if indexed_count!=len(roads):
                indexed[indexed_count:len(roads)]=roads[indexed_count:]
                indexed_count=len(roads)
                index=sh.STRtree(indexed[:indexed_count])
            point=sh.Point(xy(target))
            j=int(index.nearest(point))
            orth,local_soft,loops,pref,hierarchy,locality,_,oneway=where(target)
            book.rate=oneway
            if fidelity:
                # Let target location and anticipated attachment location both vote.
                u,v=where(complex(*roads[j].interpolate(roads[j].project(point)).coords[0])),where(target)
                vals=np.array(means)
                adjusted=np.clip(vals+1.45*(.55*v+.45*u-vals),0,1)
                # Matched control: keep exactly the same floating point operations
                # on constant fields. Tiny differences can change growth decisions.
                if fidelity=='control':adjusted=np.where(np.asarray(spread)>0,v,adjusted)
                orth,local_soft,loops,pref,hierarchy,locality,_,oneway=adjusted
                book.rate=oneway
            leaf=loops**.32 if leaf_override is None else leaf_override
            preference=2*pref-1
            near=point.distance(roads[j])
            candidates=index.query(point,predicate='dwithin',distance=near*1.45+16)
            # Nearest eligible origin, with a soft bias for branch density.
            def cost(i):
                distance=point.distance(roads[i])
                count=len(sites[i])
                gain=2*count/(count+2)
                factor=min(95,near*.85)
                position=roads[i].project(point)
                crowd=sum(max(0,1-abs(position-t)/75) for t in sites[i])
                return distance+factor*(.82*crowd**2-preference*gain)
            j=int(min(candidates,key=cost))
            parent=roads[j]
            t=parent.project(point)
            def at(s):
                return complex(*parent.interpolate(max(0,min(parent.length,s))).coords[0])
            start=at(t)
            d=abs(target-start)
            if d<21:continue
            tangent=at(t+7)-at(t-7)
            end=t<.001 or parent.length-t<.001
            if end and start not in leaves:
                t=min(parent.length*.5,23) if t<1 else max(parent.length*.5,parent.length-23)
                start=at(t)
                end=False
            if not end and min(t,parent.length-t)<12:continue
            # Vary the scale of each branch continuously. Earlier streets may
            # cross many neighborhoods, late growth fills smaller gaps.
            level=max(0,1-used/base_budget)
            rank=.72*level+.28*book.rows[j]['rank']
            if emerge:
                origin=book.rows[j]
                score=.52*min(1,origin['length']/650)+.48*len(sites[j])/(len(sites[j])+3)
                origin['role']=max(origin['role'],score)
                rank=.48*level+.28*origin['role']+.24*min(1,d/320)
                locality=np.clip(locality+.6*locality*(1-locality)*(.5-origin['role']),0,1)
            reach=1+hierarchy*(2.8*rank**2-.5)
            heading=phase(target-start)
            if not end:
                heading+=rng.uniform(-.98,.98)*(1-orth)
            # A fourfold angle makes perpendicular streets share a grid.
            mix=np.clip(locality+.55*locality*(1-locality)*(1-2*rank),0,1)
            local_axis=axis+mix*((phase(tangent)-axis+pi/4)%(pi/2)-pi/4)
            bias=(local_axis-heading+pi/4)%(pi/2)-pi/4
            heading+=bias*align*(.55+.45*orth)
            size=min(budget-used,d*(1.18+.67*loops)*reach+25)
            size=max(min(budget-used,1.03*d),size)
            vec=[start]
            n=max(2,ceil(size/100))
            drift=rng.uniform(-pi,pi)
            for m in range(n):
                if m:
                    heading+=(rng.uniform(-1,1)*(.26)+wave*.56*np.sin(drift+1.3*m))*(1-.76*align)*(np.clip(1+2.2*(soft-local_soft),.16,2.3) if modulate else 1)
                vec.append(vec[-1]+rect(size/n,heading))
            candidate=path(vec,local_soft)
            if not candidate.is_simple:continue
            contacts=[]
            limit=candidate.length
            if not boundary.contains(candidate):
                for p in sh.get_parts(candidate.intersection(boundary.boundary)):
                    if p.geom_type=='Point':limit=min(limit,candidate.project(p))
            for q in index.query(candidate,predicate='intersects'):
                if q==j:continue
                for p in sh.get_parts(candidate.intersection(roads[q])):
                    if p.geom_type=='Point':
                        length=candidate.project(p)
                        if length>1:contacts.append(length)
            stop=min(contacts,default=float('inf'))
            if stop<limit:
                if rng.random()<loops:
                    # Continue beyond a crossing if enough road remains for a usable block.
                    chance = loops*.6*level + .65*(1-loops*.6*level)
                    if rng.random()>chance or limit-stop<45:limit=min(limit,stop+.03)
                else:limit=stop-min(40,d*.35)
            if limit<max(23,d*.55):continue
            branch=substring(candidate,0,limit)
            coords=list(branch.coords)
            if not end:
                coords[0]=xy(start-rect(.03,phase(complex(*coords[1])-start)))
            branch=sh.LineString(coords)
            if not sh.box(3.9,3.9,W-3.9,W-3.9).covers(branch):continue
            sid=book.append(branch,[j],rank,'branch')
            book.rows[sid]['role']=.5*rank+.5*min(1,branch.length/650)
            sites[j].append(t)
            add(branch)
            spans.append(branch.length)
            leaves.pop(start,None)
            tip=complex(*coords[-1])
            if any(abs(k-limit)<1 for k in contacts):
                # A through connection can support a whole one-way street.
                if book.direction_rng.random()<oneway*.68:book.circuit([(sid,1)])
                continue
            book.by_tip[tip]=sid
            # Pair only free ends, with a clear span and no sharp reversals.
            # No pairing for roads terminating at junctions or gateways.
            out=phase(tip-complex(*coords[-2]))
            if rng.random()<leaf:
                for p in sorted(leaves,key=lambda p:abs(p-tip)):
                    length=abs(p-tip)
                    if length>min(195,budget-used):break
                    if length<18 or abs(phase((p-tip)/rect(1,out)))>1.95 or abs(phase((tip-p)/rect(1,leaves[p])))>1.95:continue
                    link=sh.LineString([xy(tip),xy(p)])
                    if not link.touches(branch):continue
                    if any(not link.touches(roads[z]) for z in index.query(link,predicate='intersects')):continue
                    other=book.by_tip[p]
                    lid=book.append(link,[sid,other],min(rank,book.rows[other]['rank']),'join')
                    book.rows[lid]["role"]=.1
                    book.close(sid,other,lid)
                    add(link)
                    joins.append(list(link.coords))
                    del leaves[p]
                    break
                else:
                    leaves[tip]=out
                    continue
                if joins and joins[-1][0]==xy(tip):continue
            leaves[tip]=out
        seg,ids,snapped=node(roads,book)
        if record:
            while len(snapshots)<4:snapshots.append([list(r.coords) for r in roads])
        intercepts=[]
        if len(_cache)>=5:_cache.pop(next(iter(_cache)))
        _cache[key]=clone((seg,ids,snapped,intercepts,book,major,align,anchors,spans,joins,travel,blocks,snapshots))
    def regional(grid):
        # Suppress street-scale noise while preserving the broad pattern.
        blur=np.lib.stride_tricks.sliding_window_view(np.pad(grid,4,'reflect'),(9,9)).mean((2,3))
        return np.clip(grid.mean()+2.1*(blur-grid.mean()),0,1)
    local=final[2]
    smooth=final[1]
    if fidelity is True:
        if np.ptp(local-grids[2]):local=np.clip(grids[2]+regional(.5+.5*(local-grids[2]))*2-1,0,1)
        if np.ptp(smooth):smooth=regional(smooth)
    link_key=(key,local.tobytes())
    if link_key in _linked:
        seg,ids,snapped,intercepts,book,major,align,anchors,spans,joins,travel,blocks,snapshots=clone(_linked[link_key])
    else:
        if np.any(local<grids[2]):
            seg,ids=select_links(seg,ids,book,local,seed,grids[2],budget)
            joins=[r for r,j in zip(seg,ids) if book.rows[j]['kind']=='join']
        if bridge:
            old=len(book.rows)
            def connection(p):
                x,y=min(63,int(p.real*64/W)),min(63,int(p.imag*64/W))
                return (0,grids[2][x,y],local[min(63,int(p.real*64/W)),min(63,int(p.imag*64/W))])
            seg,ids,intercepts=close_gaps(seg,ids,book,connection,budget,weight)
            for row in book.rows[old:]:row['role']=.1
        if len(_linked)>=3:_linked.pop(next(iter(_linked)))
        _linked[link_key]=clone((seg,ids,snapped,intercepts,book,major,align,anchors,spans,joins,travel,blocks,snapshots))
    seg,shift,block=optimize(seg,ids,smooth,mode,85,final[6],grids[0],book,seed,broad,emerge)
    travel.append(shift)
    blocks.append(block)
    signs=book.audit(seg,ids)
    result=coalesce(dict(roads=seg,travel=travel,blocks=blocks,snapshots=snapshots,snapped=snapped,
        street_ids=ids,streets=book.rows,signs=signs,reverted=book.reverted,
        main=[r for r,j in zip(seg,ids) if j<major],peaks=list(map(xy,anchors)),area=6.25,
        joins=joins,alignment=align,span=spans))

    # Merging sub-micrometre slivers can leave two identical graph edges.
    # Keep one copy and recheck the legal direction groups on the new graph.
    if not sh.is_simple(sh.MultiLineString(result['roads'])):
        before=len(result['roads'])
        seen=set()
        keep=[]
        for q,r in enumerate(result['roads']):
            key=min(tuple(r),tuple(reversed(r)))
            if key in seen:continue
            keep.append(q)
            seen.add(key)
        for key in ['roads','street_ids']:
            result[key]=[result[key][q] for q in keep]
        result['signs']=book.audit(result['roads'],result['street_ids'])
        result['reverted']=book.reverted
        result['duplicates']=before-len(keep)
        if not sh.is_simple(sh.MultiLineString(result['roads'])):raise ValueError('Unresolved road conflict')
    # Noding sub-centimetre overlaps may assign an ambiguous traversal to
    # a fragment. Apply the same all-or-none rule as the return-path audit.
    balance=Counter()
    for j,r,d in zip(result['street_ids'],result['roads'],result['signs']):
        if d:
            balance[j,r[0]]+=d
            balance[j,r[-1]]-=d
    unsafe={q for (q,_),val in balance.items() if abs(val)>1}
    if unsafe:
        for group in book.groups:
            if unsafe.intersection(group):
                for q in group:book.rows[q]['sign']=0
                book.reverted+=1
        result['signs']=book.audit(result['roads'],result['street_ids'])
        result['reverted']=book.reverted
        result['ambiguous']=len(unsafe)
    result['intercepts']=intercepts
    corrected=refit(result)
    if corrected:result['refitted']=corrected
    return result
