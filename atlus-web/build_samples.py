"""Qualify catalog samples by replaying a real light-demand job before listing them."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import engine as e
from library import shape
import catalog as c
import shapely as sh
import json
dest=e.HERE/'samples'
@lru_cache(None)
def models():
    e.score.torch.set_num_threads(1)
    return e.load()
def make(key):
    target=dest/(key+'.json')
    if target.exists():return e.read(target)['summary']
    raw,center=c.draw(key)
    for width in (5,3,7):
        try:
            row=c.scenario(key,width)
            g,d=c.network(row,raw)
            if not 40<=len(g.arcs)<=2600:continue
            pattern=row['pattern']
            n=row['loads'][0]
            pred=e.predict(models(),g,d,pattern,n)
            ref=e.simulate(g,d,pattern,n,row['seeds'][0])
            if not ref['counts'].get('arrived'):continue
            runs={'0':dict(pred=pred['pred'],ref=ref)}
            if key=='jakarta__indonesia':
                heavy=e.read(e.HERE/'jakarta-4.json')
                assert heavy['graph']==g.digest
                runs['4']=heavy
            name=c.catalog[key]['City']
            info=dict(title=name,km=width,key=key,graph=g.digest)
            # Context is for orientation only. Links crossing the square are excluded from the scored graph.
            ctx=[]
            for a in raw.links:
                if e.np.abs(a.points).min(axis=0).max()>width*1250 or e.np.abs(a.points).max()<=width*500:continue
                xy=sh.get_coordinates(sh.simplify(sh.LineString(a.points),width))
                ctx.append(e.np.round(xy).astype(int).tolist())
            card=dict(summary=info,area=d.km2,kind='catalog',pattern=pattern,runs=runs,
                      context=ctx,center=center,**info,**shape(g))
            target.write_text(json.dumps(card,separators=(',',':')))
            return info
        except Exception as exc:
            print(key,width,str(exc)[:160],flush=True)
    return None
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    keys=sorted(c.eligible,key=lambda k:(not k.startswith('jakarta'),k))
    with ProcessPoolExecutor(max_workers=3) as pool:
        cards=[]
        for i,res in enumerate(pool.map(make,keys)):
            if res:cards.append(res)
            if i%10==0:print(i,len(cards),flush=True)
    (dest/'index.json').write_text(json.dumps(cards))
    print(len(keys),len(cards))
