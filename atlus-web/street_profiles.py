"""Bounded, continuous input distributions for spatial street preferences."""
from functools import lru_cache
from statistics import NormalDist
import numpy as np

N=4096
RANKS=(np.arange(N)+.5)/N
# Quadrature cells are smaller near either boundary to resolve narrow peaks.
EDGES=-np.cos(np.linspace(0,np.pi,2049))
X=(EDGES[:-1]+EDGES[1:])/2
BASIS=np.array([X,X**2,X**3,X**4])
LOG_WIDTH=np.log(np.diff(EDGES))

def _fit(target):
    """Solve the convex log-partition dual. Its Hessian is the feature covariance."""
    f=BASIS-target[:,None]
    def evaluate(lam):
        logw=lam@f+LOG_WIDTH
        high=logw.max()
        w=np.exp(logw-high)
        total=w.sum()
        return high+np.log(total),w/total
    lam=np.zeros(4)
    objective,p=evaluate(lam)
    for _ in range(100):
        gradient=f@p
        if max(abs(gradient))<2e-11:return p
        diff=f-gradient[:,None]
        hessian=(diff*p)@diff.T
        step=np.linalg.solve(hessian+np.eye(4)*1e-15,gradient)
        reduction=step@gradient
        rate=1.
        for _ in range(40):
            value,trial=evaluate(lam-rate*step)
            if value<=objective-1e-4*rate*reduction+1e-13:break
            rate*=.5
        else:break
        lam-=rate*step
        objective,p=value,trial
    if max(abs(f@p))>1e-8:raise ValueError('Distribution fit failed')
    return p

def _bend(t,mid):
    # Slider midpoint follows the beta reference. Avoid the singular two-point limits.
    return mid+(t-.5)*2*(mid if t<.5 else 1-mid)*.78

def targets(m,sd,limit,skew,tail):
    # Standardized support [-a,b]. Trim distant tails for numerical conditioning,
    # keeping enough support for skewed inputs even near a physical boundary.
    a,b=m/sd,(limit-m)/sd
    a,b=min(a,max(4.5,2/b)),min(b,max(4.5,2/a))
    ab=a*b
    # For E[Z]=0, E[Z²]=1, positivity of (Z+a)(Z-t)² and
    # (b-Z)(Z-t)² bounds skewness. The fourth moment bounds follow
    # from (Z²-sZ-1)² and (Z+a)(b-Z)(Z-t)² respectively.
    lo,hi=1/a-a,b-1/b
    ref=2*(b-a)/(ab+1)
    s=lo+_bend(skew,(ref-lo)/(hi-lo))*(hi-lo)
    def bounds(u):
        return 1+u*u,ab+(b-a)*u-(u-(b-a))**2/(ab-1)
    bottom,top=bounds(ref)
    kurt=3+6*((a-b)**2-ab-1)/((ab+1)*(ab+2))
    fraction=_bend(tail,(kurt-bottom)/(top-bottom))
    low,high=bounds(s)
    return a,b,s,low+fraction*(high-low)

# Midpoint quantiles of three reference shapes. Affine rescaling below
# preserves the family, including the two truncation points.
_normal=NormalDist()
_bell=np.array([_normal.inv_cdf(_normal.cdf(-3)+p*(_normal.cdf(3)-_normal.cdf(-3))) for p in RANKS])
_reference=(RANKS,_bell,-np.log1p(-RANKS*(1-np.exp(-5))))

@lru_cache(256)
def _max_ratio(m,lo,hi):
    """Largest upper/lower ratio for a bounded inverse-square law at mean m."""
    # For x in [1,R], Q(p)=1/(1-p*(1-1/R)). After scaling to mean m
    # the endpoints are a=m/mean(Q) and aR. Check both, before sampling.
    left,right=1.,hi/m*N
    for _ in range(48):
        ratio=(left+right)/2
        a=m/(1/(1-RANKS*(1-1/ratio))).mean()
        if a>=lo and a*ratio<=hi:left=ratio
        else:right=ratio
    return left

def _named(stop,m,r,limit):
    # Streets applies a floor to density before normalizing. Build the
    # distribution in actual intensity units, then undo that transform.
    density=limit==12.
    lo,hi,v=(.05,11.45,r/.55) if density else (0.,limit,r)
    if stop==4:
        ratio=_max_ratio(m,lo,hi)**v
        q=1/(1-RANKS*(1-1/ratio))
        values=q*(m/q.mean())
    else:
        q=_reference[stop-1]
        z=q-q.mean()
        width=min((m-lo)/-z[0],(hi-m)/z[-1])
        values=m+(v*width)*z
    return (values-.05)/.95 if density else values

def _blend(m,r,manual,position,limit):
    # Interpolate at equal ranks so spatial order and bounds are preserved.
    left=int(position//25)
    weight=(position-25*left)/25
    a=profile(m,r,manual,limit) if left==0 else _named(left,m,r,limit)
    if not weight:return a
    b=_named(left+1,m,r,limit)
    return a+(b-a)*weight

@lru_cache(512)
def profile(m,r,h,limit=1.):
    """4096 increasing midpoint quantiles. h optionally adds a shape slider to (tail, skew)."""
    if r==0 or m<=0 or m>=limit:return np.full(N,m)
    if isinstance(h,tuple) and len(h)==3:
        if h[2]:return _blend(m,r,h[:2],h[2],limit)
        h=h[:2]
    tail,skew=h if isinstance(h,tuple) else (h,.5)
    sd=.88*r*np.sqrt(m*(limit-m))
    a,b,s,k=targets(m,sd,limit,skew,tail)
    # Transform to [-1,1] before fitting the four polynomial coefficients.
    u=(a-b)/(a+b)
    v=2/(a+b)
    target=np.array([u,u*u+v*v,u**3+3*u*v*v+v**3*s,
                     u**4+6*u*u*v*v+4*u*v**3*s+v**4*k])
    p=_fit(target)
    z=np.interp(RANKS,np.r_[0.,p.cumsum()],EDGES)
    return m+sd*((z-u)/v)

