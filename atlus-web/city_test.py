"""Geometry and access checks with optional fresh inference and simulation."""
import sys
import engine
import city
import shapely as sh


def spec(i):
    return dict(seed=73412+i, km=(2.5,1,4,5)[(i+i//4)%4], centers=(i+2)%5+1,
                terrain=('River','Coast','Inland')[i%3], streets=('Mixed','Radial','Grid','Winding')[i%4],
                density=(2,3,1)[(i//3)%3], bridges=(i+1)%5+1, rings=(i+i//6)%4,
                connectivity=(55,95,25,0)[(i+i//5)%4], direction=(5,0,60,15)[(i+i//7)%4])


def check(d):
    row = city.scenario(d)
    g, domain = engine.network(row)
    info = row['info']
    assert len(info['centers']) == d['centers']
    assert len(info['bridges']) == (d['bridges'] if d['terrain']=='River' else 0)
    assert all(domain.polygon.contains(sh.Point(p)) for p in g.nodes)
    lines = [sh.LineString(r.points) for r in g.roads]
    assert sh.is_simple(sh.MultiLineString(lines))
    assert [i for i,r in enumerate(lines) if not domain.polygon.covers(r)] == info['bridges']
    return row,g,domain


if __name__ == '__main__':
    live = '--live' in sys.argv
    models = engine.load() if live else None
    for i in range(4 if live else 100):
        d = spec(i)
        try:
            row,g,domain = check(d)
            if live:
                pattern = engine.score.PATTERNS[i]
                n = row['loads'][0]
                pred = engine.predict(models,g,domain,pattern,n)
                assert len(pred['pred'])==12
                ref = engine.simulate(g,domain,pattern,n,row['seeds'][0])
                print(d['terrain'],d['streets'],pattern,len(g.roads),ref['service'],flush=True)
        except Exception:
            print(d)
            raise
    if not live:
        d = dict(spec(0), direction=0, connectivity=50, rings=1)
        one, a, first = check(dict(d,bridges=1))
        many, b, last = check(dict(d,bridges=5))
        def streets(row, graph):
            return {r.points for i,r in enumerate(graph.roads) if i not in row['info']['bridges']}
        assert streets(one,a) == streets(many,b)
        assert first == last and one['seeds'] == many['seeds']
        assert check(dict(d,bridges=1))[1].digest == a.digest
    print('Passed',i+1,'cities')
