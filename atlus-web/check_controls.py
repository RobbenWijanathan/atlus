"""Exercise the presentation adapter against the frozen generator."""
import engine  # Load the presentation runtime before the generator.
import street_map as sm

def graph(spec):
    return sm.network(sm.scenario(spec))[0].digest

def check():
    assert len(sm.DEFAULTS.keys()-sm.RETIRED)==32
    assert all(sm.scenario(dict(seed=73412,**{f:100}))['design'][f]==sm.DEFAULTS[f] for f in sm.RETIRED)
    base=dict(seed=73412)
    print('Default',graph(base),flush=True)
    # These designs previously emitted sub-mm fragments inside a single compiled node.
    for spec in [dict(base,angles=85),dict(base,hierarchySpread=50,hierarchyScale=100),
                 dict(seed=902,patch=0)]:
        assert graph(spec)
    baseline=dict(base,**{k:40 for k in sm.DEFAULTS})
    baseline['amount']=20
    original=graph(baseline)
    unchanged=[]
    for key,fields in sm.FIELDS.items():
        ref=sm.distribution(dict(baseline,property=key))
        assert sum(ref['bins'])==4096
        extras=tuple(d[key] for d in (sm.SKEW,sm.FAMILIES) if key in d)
        for i,field in enumerate(fields+extras):
            if field in sm.RETIRED:continue
            edited=dict(baseline,property=key)
            edited[field]=75 if field!='amount' else 30
            new=sm.distribution(edited)
            if field!='amount':
                assert new['pixels']!=ref['pixels'],field
                assert (new['bins']==ref['bins'])==(i==3),field
            if graph(edited)==original:
                unchanged.append(field)
        print(key,'checked',flush=True)
    print('Unchanged graphs on this seed',unchanged)
    # A shape edit can leave discrete link or one-way decisions unchanged.
    # Confirm those fields affect at least one paired graph at wider settings.
    for number in (24,98,318):
        if not unchanged:break
        sample=dict(baseline,seed=number,linkSpread=65)
        for field in unchanged.copy():
            if graph(dict(sample,**{field:0}))!=graph(dict(sample,**{field:100})):
                print(field,'changed on',number)
                unchanged.remove(field)
    assert not unchanged,unchanged

if __name__=='__main__':
    check()
