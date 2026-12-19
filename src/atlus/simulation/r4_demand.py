"""Road-independent paired area requests. Coordinates in the compiled graph's metric frame."""
from dataclasses import dataclass
from math import floor, isfinite, sqrt
import numpy as np
import shapely as sh
from scipy.spatial.distance import cdist
from .geometry import BANDS

DENSITIES = (10,20,30,40)


@dataclass(frozen=True)
class Domain:
    polygon: object
    anchor: tuple | None
    coverage: str = 'unknown'

    def __post_init__(self):
        p = self.polygon
        if (not isinstance(p,(sh.Polygon,sh.MultiPolygon)) or not p.is_valid or
                not isfinite(p.area) or p.area<=0 or p.has_z or
                self.coverage not in ('closed','verified','unknown')):
            raise ValueError('Require valid positive-area metric domain and coverage status')
        if self.anchor is not None and (np.shape(self.anchor)!=(2,) or not np.isfinite(self.anchor).all()):
            raise ValueError('Invalid anchor')
        hull = sh.get_coordinates(p.convex_hull)[:-1]
        diameter = max(cdist(hull[i:i+128],hull).max() for i in range(0,len(hull),128))
        object.__setattr__(self,'diameter',float(diameter))
        object.__setattr__(self,'km2',p.area/1e6)

    @classmethod
    def square(cls,km,coverage='closed'):
        if not isfinite(km) or km<=0:
            raise ValueError('Invalid scale')
        h = 500*km
        return cls(sh.box(-h,-h,h,h),(0.,0.),coverage)


@dataclass(frozen=True)
class Offers:
    xy: np.ndarray
    scheduled: np.ndarray
    speeds: np.ndarray
    strata: np.ndarray
    acceptance: tuple
    driver: int

    @property
    def metres(self):
        return np.linalg.norm(self.xy[:,0]-self.xy[:,1],axis=1)


def count(area, density, seed):
    q = area*density
    if not isfinite(q) or area<=0 or density<=0:
        raise ValueError('Invalid demand')
    return floor(q+np.random.default_rng([seed,119]).random())


def sample(domain, workload, seed, n, absolute=False, limit=2_000_000):
    """Equal stratum allocation in random blocks. Each stream has a count-independent prefix."""
    if workload not in BANDS or not isinstance(n,int) or n<0:
        raise ValueError('Invalid request specification')
    if workload=='inbound' and domain.anchor is None:
        raise ValueError('Inbound requires an explicit anchor')
    low,high = BANDS[workload]
    k = (high-low)//500
    scale = 1. if absolute else domain.diameter/sqrt(200_000_000)
    key = [seed,list(BANDS).index(workload)]
    rng = np.random.default_rng(key+[1])
    strata = rng.random(((n+k-1)//k,k)).argsort(axis=1).ravel()[:n]
    xy = np.empty((n,2,2))
    p = domain.polygon
    sh.prepare(p)
    bounds = np.asarray(p.bounds).reshape(2,2)
    lo,hi = (np.tile(a,(2,1)) for a in bounds)
    if workload=='inbound':
        lo[1] = np.asarray(domain.anchor)-1000*scale
        hi[1] = np.asarray(domain.anchor)+1000*scale
    acceptance = []
    for j in range(k):
        ids = np.flatnonzero(strata==j)
        rng = np.random.default_rng(key+[2,j])
        proposals = accepted = filled = 0
        while filled<len(ids):
            size = min(4096,limit-proposals)
            if size<=0:
                raise ValueError(f'Insufficient geometric support for {workload} stratum {j}')
            pairs = lo+rng.random((size,2,2))*(hi-lo)
            d = np.linalg.norm(pairs[:,1]-pairs[:,0],axis=1)/scale
            good = (d>=low+500*j)&(d<low+500*(j+1))
            if workload=='inbound':
                good &= np.linalg.norm(pairs[:,1]-domain.anchor,axis=1)<=1000*scale
            pairs = pairs[good]
            pairs = pairs[sh.contains_xy(p,pairs[:,:,0],pairs[:,:,1]).all(axis=1)]
            proposals += size
            accepted += len(pairs)
            take = min(len(pairs),len(ids)-filled)
            xy[ids[filled:filled+take]] = pairs[:take]
            filled += take
        acceptance.append((accepted,proposals))
    times = np.random.default_rng(key+[3]).integers(0,3600,n)
    # Truncated Gaussian via inverse CDF, stable even when a shorter bank is used.
    from scipy.special import ndtr, ndtri
    driver = int(np.random.default_rng(key+[4]).integers(1,2**31))
    draws = np.random.default_rng([driver,12073]).uniform(ndtr(-8),ndtr(10),n)
    speeds = np.round(1+.1*ndtri(draws),6)
    return Offers(xy,times,speeds,strata,tuple(acceptance),driver)


def snap(g, xy, radius):
    if not isfinite(radius) or radius<=0:
        raise ValueError('Invalid access radius')
    eligible = np.array([i for i,r in enumerate(g.roads) if r.access],int)
    pts = sh.points(xy.reshape(-1,2))
    ids = np.full(len(pts),-1,int)
    offsets = np.zeros(len(pts))
    walks = np.full(len(pts),np.inf)
    if len(eligible) and len(pts):
        lines = np.array([sh.LineString(g.roads[i].points) for i in eligible])
        (rows,links),dist = sh.STRtree(lines).query_nearest(pts,max_distance=radius,return_distance=True)
        if len(rows):
            order = np.lexsort((links,dist,rows))
            first = order[np.flatnonzero(np.diff(rows[order],prepend=-1))]
            rows,links = rows[first],links[first]
            ids[rows],walks[rows] = eligible[links],dist[first]
            lengths = np.array([g.roads[i].length for i in ids[rows]])
            positions = sh.line_locate_point(lines[links],pts[rows])
            offsets[rows] = np.where(positions>=lengths-1e-8,lengths,positions)
    return tuple(v.reshape(-1,2) for v in (ids,offsets,walks))
