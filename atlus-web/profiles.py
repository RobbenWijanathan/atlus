"""Measure physical endpoint pairs in the catalog GraphML extracts."""
from pathlib import Path
import math,csv,json,collections,xml.etree.ElementTree as ET
here=Path(__file__).resolve().parent
from workspace import ROOT
data=ROOT/'atlus-pre-c2/dataset'
def measure(row):
    xml=ET.parse(data/row['graph_file']).getroot()
    keys={a.get('id'):a.get('attr.name') for a in xml.findall('{*}key')}
    coords={}
    for n in xml.iterfind('.//{*}node'):
        v={keys[a.get('key')]:a.text for a in n}
        coords[n.get('id')]=float(v['x']),float(v['y'])
    arcs={(a.get('source'),a.get('target')) for a in xml.iterfind('.//{*}edge') if a.get('source')!=a.get('target')}
    edges={tuple(sorted(edge)) for edge in arcs}
    deg=collections.Counter(i for edge in edges for i in edge)
    x,y=zip(*(coords[i] for i in deg))
    factor=math.cos(math.radians(sum(y)/len(y)))
    grid=[0]*36
    xmin,xmax,ymin,ymax=min(x),max(x),min(y),max(y)
    for a,b in zip(x,y):
        i=min(5,int(6*(a-xmin)/(xmax-xmin)))
        j=min(5,int(6*(b-ymin)/(ymax-ymin)))
        grid[6*j+i]+=1
    a=b=0
    for u,v in edges:
        p,q=coords[u],coords[v]
        ang=math.atan2(p[1]-q[1],factor*(p[0]-q[0]))
        a+=math.cos(4*ang)
        b+=math.sin(4*ang)
    return dict(name=row['City'],degree=round(2*len(edges)/len(deg),3),
        axis=round(math.atan2(b,a)/4,4),alignment=round(math.hypot(a,b)/len(edges),3),
        one=round(2-len(arcs)/len(edges),3),grid=grid,
        hist=[round(sum(min(d,5)==i for d in deg.values())/len(deg),4) for i in range(1,6)])
if __name__=='__main__':
    with (data/'city_catalog.csv').open(encoding='utf-8-sig') as f:
        profiles={r['city_id']:measure(r) for r in csv.DictReader(f)}
    print(len(profiles),profiles['aachen__germany'])
    (here/'profiles.json').write_text(json.dumps(profiles,sort_keys=True))
