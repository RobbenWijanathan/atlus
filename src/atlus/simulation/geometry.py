"""G1 static evaluation of directed, embedded roads under shared spatial workloads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .tiles import ROOT, catalog

BANDS = dict(local=(1000,3000), distributed=(3000,6000), cross=(6000,10000), inbound=(3000,6000))
REPORT = Path('dataset/reports/mobility_data_pilot')


def score(reference, elapsed):
    """Minutes. Positive infinity denotes a genuine unserved request."""
    b, t = np.asarray(reference, float), np.asarray(elapsed, float)
    if b.shape != t.shape or not b.size or not np.isfinite(b).all() or (b <= 0).any():
        raise ValueError('Invalid reference times or accounting')
    if np.isnan(t).any() or (t < 0).any():
        raise ValueError('Unclassified or negative elapsed time')
    return float(100*np.clip((4-t/b)/3, 0, 1).mean())


def integrated(cells):
    a = np.asarray(cells, float)
    if a.shape != (4,4) or not np.isfinite(a).all() or a.min()<0 or a.max()>100:
        raise ValueError('Require four complete workloads by four loads')
    return float((a @ np.array([1,2,2,1])/6).mean())


def norm(x):
    return np.linalg.norm(x, axis=-1)


def propose(work, count, seed=101, half=5000):
    """Draw a balanced bank of point pairs in half-km strata before seeing any roads."""
    lo, hi = BANDS[work]
    bins = (hi-lo)//500
    if half <= 0 or 2*math.sqrt(2)*half <= hi-500 or (work=='inbound' and half*math.sqrt(2)+1000<=hi-500):
        raise ValueError('Unattainable distance stratum')
    rng = np.random.default_rng([seed, list(BANDS).index(work)])
    bank = []
    for i in range(bins):
        lower = lo+500*i
        needed = count//bins + (i<count%bins)
        while needed:
            # Restrict destination proposals to the disk's bounding box for inbound.
            xy = rng.uniform(-half, half, (max(500,needed*16),2,2))
            if work=='inbound':
                xy[:,1] *= 1000/half
                xy = xy[norm(xy[:,1]) <= 1000]
            d = norm(xy[:,0]-xy[:,1])
            chosen = xy[(d>=lower)&(d<lower+500)][:needed]
            bank.append(chosen)
            needed -= len(chosen)
    return rng.permutation(np.concatenate(bank))


def graph(row):
    raw = (Path('dataset')/row['graph_path']).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest()!=row['graph_sha256']:
        raise ValueError(row['city_id'])
    root = ET.fromstring(raw)
    keys = {k.get('id'): k.get('attr.name') for k in root.findall('{*}key')}
    g = root.find('{*}graph')

    def attrs(e):
        return {keys[d.get('key')]: d.text for d in e.findall('{*}data')}

    meta = attrs(g)
    lon, lat = float(meta['crop_centre_lon']), float(meta['crop_centre_lat'])
    nodes = {}
    for n in g.findall('{*}node'):
        a = attrs(n)
        nodes[n.get('id')] = (float(a['x']),float(a['y']))
    links = []
    for e in g.findall('{*}edge'):
        a = attrs(e)
        u,v = e.get('source'),e.get('target')
        if u==v or a.get('access') in ('private','no') or float(a['length'])<=0:
            continue
        geometry = sh.from_wkt(a['geometry']) if a.get('geometry') else sh.LineString([nodes[u],nodes[v]])
        p = np.array(geometry.coords)[:,:2]
        if norm(p[-1]-nodes[u]) < norm(p[0]-nodes[u]):
            p = p[::-1].copy()
        p[0],p[-1] = nodes[u],nodes[v]
        p = (p-[lon,lat])*[111320*math.cos(math.radians(lat)),111320]
        access = 'motorway' not in a.get('highway','') and a.get('bridge','no') in ('no','false')
        links.append((u,v,p,access))
    return (lon,lat), Network(links)


class Network:
    """Preserve directed routing, including both valid directions of a shared centreline."""
    def __init__(self, links):
        segments, arcs, indices, positions = {}, {}, {}, {}
        for u,v,p,access in links:
            p = np.asarray(p,float)
            line = sh.remove_repeated_points(sh.LineString(p))
            length = line.length
            if not length:
                continue
            i,j = indices.setdefault(u,len(indices)), indices.setdefault(v,len(indices))
            positions[i],positions[j] = p[0],p[-1]
            arcs[i,j] = min(length,arcs.get((i,j),np.inf))
            reverse = tuple(p[0]) > tuple(p[-1])
            if reverse:
                i,j,line = j,i,sh.reverse(line)
            key = (line.wkb,i,j)
            flags = segments.setdefault(key,[False,False,False])
            flags[int(reverse)] = True
            flags[2] |= access
        self.nodes = np.array([positions[k] for k in range(len(indices))])
        self.ids = np.array(list(indices),str)
        self.arcs = segments
        self.km = sum(sh.from_wkb(k[0]).length for k in segments)/1000
        eligible = sorted(k for k,f in segments.items() if f[2])
        self.lines = sh.from_wkb([k[0] for k in eligible])
        self.tree = sh.STRtree(self.lines)
        self.ends = np.array([k[1:] for k in eligible],int).reshape(-1,2)
        self.allowed = np.array([segments[k][:2] for k in eligible],bool).reshape(-1,2)
        self.length = sh.length(self.lines)
        ij = np.array(list(arcs)).T
        self.matrix = csr_matrix((list(arcs.values()),tuple(ij)),shape=(len(indices),)*2)
        self.dist = dijkstra(self.matrix,directed=True)

    def snap(self, points):
        xy = sh.points(points.reshape(-1,2))
        edge = np.full(len(xy),-1,int)
        gap = np.full(len(xy),np.inf)
        offset = np.zeros(len(xy))
        projected = np.full((len(xy),2),np.nan)
        (ii,jj),dd = self.tree.query_nearest(xy,max_distance=500,return_distance=True)
        # Deterministic geometry order for equidistant segments.
        if len(ii):
            ix = np.lexsort((jj,ii))
            first = ix[np.r_[True,np.diff(ii[ix])!=0]]
            i,j = ii[first],jj[first]
            edge[i],gap[i] = j,dd[first]
            lines = self.lines[j]
            offset[i] = sh.line_locate_point(lines,xy[i])
            projected[i] = sh.get_coordinates(sh.line_interpolate_point(lines,offset[i]))
        return edge.reshape(-1,2),offset.reshape(-1,2),gap.reshape(-1,2),projected.reshape(-1,2,2)

    def routes(self, edges, offsets):
        lengths = np.full(len(edges),np.inf)
        valid = (edges>=0).all(axis=1)
        if not valid.any():
            return lengths
        a,b = edges[valid].T
        x,y = offsets[valid].T
        best = np.full(len(a),np.inf)
        for direction in (0,1):
            # Forward departures travel to the end. Forward arrivals start at the beginning.
            cost = x if direction else self.length[a]-x
            start = self.ends[a,1-direction]
            cost = np.where(self.allowed[a,direction] | (cost<1e-7), cost, np.inf)
            for end_dir in (0,1):
                tail = self.length[b]-y if end_dir else y
                end = self.ends[b,end_dir]
                tail = np.where(self.allowed[b,end_dir] | (tail<1e-7),tail,np.inf)
                best = np.minimum(best,cost+self.dist[start,end]+tail)
            along = x-y if direction else y-x
            best = np.minimum(best,np.where((a==b)&self.allowed[a,direction]&(along>=0),along,np.inf))
        lengths[valid] = best
        return lengths


def directness(d, path):
    if np.any(path+1e-4<d):
        raise ValueError('Path shorter than straight line')
    return np.minimum(1,d/path)


def evaluate(net,work,xy):
    edge,offset,gap,snapped = net.snap(xy)
    path = net.routes(edge,offset)
    origin = norm(xy[:,0]-xy[:,1])
    direct = norm(snapped[:,0]-snapped[:,1])
    lo,hi = BANDS[work]
    eligible = (direct>=lo)&(direct<hi)
    if work=='inbound':
        eligible &= norm(snapped[:,1])<=1000+1e-7
    service = directness(origin,path+gap.sum(axis=1))
    access = (edge>=0).all(axis=1)
    ids = edge[eligible].ravel()
    nodes = cKDTree(net.nodes).query(xy.reshape(-1,2),distance_upper_bound=500)[1].reshape(-1,2)
    ok = (nodes<len(net.nodes)).all(axis=1)
    left,right = nodes[ok].T
    node_paths = net.dist[left,right]+norm(xy[ok]-net.nodes[nodes[ok]]).sum(axis=1)
    node_d = directness(origin[ok],node_paths).sum()/len(xy)
    bins = ((direct[eligible]-lo)//500).astype(int)
    counts = np.bincount(bins,minlength=(hi-lo)//500)
    # Standardize projected distances to equal weight per nonempty half-km bin.
    enough = counts.min()>0
    metrics = dict(work=work, proposals=len(xy), no_access=int((~access).sum()),
                   disconnected=int((access&~np.isfinite(path)).sum()), area_d=service.mean(),
                   node_area_d=node_d, accepted=int(eligible.sum()), min_bin=int(counts.min()),
                   weak_support=bool(counts.min()<len(xy)/len(counts)/50),
                   segments=len(np.unique(ids)), top_share=np.bincount(ids).max()/len(ids) if len(ids) else None,
                   mean_gap_m=gap[eligible].mean() if len(ids) else None,
                   unreachable=int((eligible&~np.isfinite(path)).sum()),
                   road_d=np.average(directness(direct[eligible],path[eligible]),weights=1/counts[bins]) if enough else None)
    return metrics,dict(edge=edge,offset=offset,gap=gap,direct=direct,path=path,eligible=eligible)


def analyze(job):
    row,folder = job
    city = row['city_id']
    center,net = graph(row)
    rows = []
    arrays = dict(ids=net.ids, ends=net.ends, allowed=net.allowed, nodes=net.nodes,
                  length=net.length,center=center, graph_sha256=row['graph_sha256'])
    with np.load(folder/'proposals.npz') as proposals:
        for work in BANDS:
            result,ledger = evaluate(net,work,proposals[work])
            rows.append(dict(city_id=city,lon=center[0],lat=center[1],physical_km=net.km,**result))
            arrays.update({work+'_'+key:value for key,value in ledger.items()})
    np.savez(folder/(city+'.npz'),**arrays)
    return rows


def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output',type=Path,default=ROOT/'geometry')
    p.add_argument('--cities',nargs='+')
    args = p.parse_args()
    rows = [r for r in catalog() if not args.cities or r['city_id'] in args.cities]
    if args.cities and len(rows)!=len(set(args.cities)):
        p.error('Unknown city')
    args.output.mkdir(exist_ok=False,parents=True)
    np.savez(args.output/'proposals.npz',**{w:propose(w,10000) for w in BANDS})
    with ProcessPoolExecutor(args.workers) as pool:
        results = [item for group in pool.map(analyze,[(row,args.output) for row in rows]) for item in group]
    table(args.output/'static.csv',results)
    print(len(rows),'cities',len(results),'workloads')
