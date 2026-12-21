"""Numerical checks for the bounded input distributions, independent of road growth."""
from itertools import product
import numpy as np
from street_profiles import profile, targets, N, RANKS
from statistics import NormalDist

def moments(x):
    z=(x-x.mean())/x.std()
    return x.mean(),x.std(),np.mean(z**3),np.mean(z**4)

def check_named():
    for m,limit in [(.005,1.),(.5,1.),(.995,1.),(1.,12.)]:
        for v in (.01,.5,1.):
            r=v*(.55 if limit==12 else 1)
            def sample(pos):
                x=profile(m,r,(.5,.5,pos),limit)
                return .05+.95*x if limit==12 else x
            assert np.array_equal(profile(m,r,(.5,.5,0),limit),profile(m,r,(.5,.5),limit))
            for pos in range(101):
                x=sample(pos)
                assert x.min()>=-1e-12 and x.max()<=limit+1e-12 and (np.diff(x)>0).all()
                assert abs(x.mean()-m)<(.0002 if pos<25 else 1e-12)
            for start in range(0,100,25):
                assert np.allclose(sample(start+12.5),(sample(start)+sample(start+25))/2)
            assert np.max(abs(np.diff(sample(25),2)))<1e-12
            # Recover the CDF from the named shapes after rescaling.
            for pos,fn,low,high in [(50,NormalDist().cdf,-3,3),(75,lambda x:1-np.exp(-x),0,5)]:
                x=sample(pos)
                unit=(x-x.min())/np.ptp(x)
                quant=NormalDist().inv_cdf if pos==50 else lambda p:-np.log1p(-p)
                a,b=[quant(fn(low)+p*(fn(high)-fn(low))) for p in (RANKS[0],RANKS[-1])]
                cdf=np.array([fn(z) for z in a+(b-a)*unit])
                assert np.max(abs((cdf-fn(low))/(fn(high)-fn(low))-RANKS))<1e-9
            inv=1/sample(100)
            assert np.max(abs((inv[0]-inv)/(inv[0]-inv[-1])-np.linspace(0,1,N)))<1e-9
    print('Named distributions and blends passed across 12 sweeps')

def check():
    check_named()
    errors=[]
    for m,r,t,s in product([.005,.01,.05,.12,.25,.5,.75,.99,.995,1/12],
                           [.01,.1,.3,.5,.8,1.],[0,.5,1.],[0,.5,1.]):
        x=profile(m,r,(t,s))
        assert x.shape==(N,) and x.min()>0 and x.max()<1 and (np.diff(x)>0).all()
        sd=.88*r*np.sqrt(m*(1-m))
        _,_,skew,kurt=targets(m,sd,1,s,t)
        mu,sigma,sample_skew,sample_kurt=moments(x)
        errors.append([abs(mu-m),abs(sigma/sd-1),abs(sample_skew-skew)/(1+abs(skew)),
                       abs(sample_kurt/kurt-1)])
    print(len(errors),'bounded profiles. Maximum errors in mean, relative SD, scaled skew and relative fourth moment',np.max(errors,axis=0))
    assert (np.max(errors,axis=0)<[.0002,.025,.15,.2]).all()
    for m in (0.,.2,1.):
        assert np.all(profile(m,0,(0.,1.))==m)
    # At this mean and variance the neutral reference is exactly uniform.
    uniform=profile(.5,1/(.88*np.sqrt(3)),(.5,.5))
    assert np.max(abs(uniform-(np.arange(N)+.5)/N))<1e-5
    for m,r,limit in [(1.,.65*.55,12.),(.5,.4,1.),(.75,.5,1.),(.725,.8,1.)]:
        for axis in (2,3):
            rows=[]
            for v in np.linspace(0,1,101):
                x=profile(m,r,(.5,v) if axis==2 else (v,.5),limit)
                rows.append(moments(x))
            table=np.array(rows)
            assert (np.diff(table[:,axis])>0).all(),(m,axis)
            print(m,axis,'range',table[[0,-1],axis].round(3),'mean and SD drift',np.ptp(table[:,:2],axis=0).round(6))
            if axis==3:assert np.ptp(table[:,2])<.01
    print('Uniform reference, fixed fields and 8 monotone sweeps passed')

if __name__=='__main__':check()
