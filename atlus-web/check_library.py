"""Verify live, raw graph to score parity on the entire offline presentation library."""
import json
import engine as e

library=json.loads((e.HERE/'library.js').read_text()[len('const library='):-1])
models=e.load()
dev={tag:0 for tag in models}
for i,(key,card) in enumerate(library.items()):
    r=e.PLAN[key]
    g,d=e.network(r)
    data=e.score.prepare(g,d,card['pattern'],[r['loads'][lv] for lv in [0,4]])
    for tag,model in models.items():
        y=model.predict_prepared(*data)
        ref=e.np.array([card['runs'][lv]['pred'][tag] for lv in ['0','4']])
        dev[tag]=max(dev[tag],float(abs(ref-y).max()))
        e.np.testing.assert_allclose(y,ref,rtol=.0001,atol=.001)
    if i%10==9:print(i+1,flush=True)
print(len(library),max(dev.values()))
(e.HERE/'library-check.json').write_text(json.dumps(dict(map_count=len(library),max_abs_points=dev),indent=2))
