import heapq
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as sparse_dijkstra

DIRS=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

def neighbors(c,r,k,dx,dy):
    h,w=c.shape
    for dr,dc in DIRS:
        a,b=r+dr,k+dc
        if not (0<=a<h and 0<=b<w and np.isfinite(c[a,b])): continue
        if dr and dc and not (np.isfinite(c[r,b]) and np.isfinite(c[a,k])): continue
        yield a,b,0.5*(float(c[r,k])+float(c[a,b]))*math.hypot(dr*dy,dc*dx)

def graph(c,dx,dy):
    h,w=c.shape; ids=np.arange(h*w).reshape(h,w); valid=np.isfinite(c)
    rows=[]; cols=[]; vals=[]
    for dr,dc in DIRS:
        r0=max(0,-dr); r1=min(h,h-dr); k0=max(0,-dc); k1=min(w,w-dc)
        a=(slice(r0,r1),slice(k0,k1)); b=(slice(r0+dr,r1+dr),slice(k0+dc,k1+dc))
        ok=valid[a]&valid[b]
        if dr and dc:
            ok &= valid[r0:r1,k0+dc:k1+dc]&valid[r0+dr:r1+dr,k0:k1]
        rows.append(ids[a][ok]); cols.append(ids[b][ok])
        vals.append((c[a][ok].astype(float)+c[b][ok].astype(float))*0.5*math.hypot(dr*dy,dc*dx))
    return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(h*w,h*w)).tocsr()

def label(g,shape,s,t,delta=.05):
    w=shape[1]; si=s[0]*w+s[1]; ti=t[0]*w+t[1]
    ds=sparse_dijkstra(g,indices=si,directed=True)
    dt=sparse_dijkstra(g.T.tocsr(),indices=ti,directed=True)
    optimum=ds[ti]
    if not np.isfinite(optimum): return None,None
    y=np.isfinite(ds)&np.isfinite(dt)&(ds+dt<=optimum*(1+delta)+1e-8)
    return y.reshape(shape).astype(np.uint8),float(optimum)

def _min_finite(c):
    """Smallest finite cost, ignoring NaN/inf obstacles; 0.0 if none."""
    f=c[np.isfinite(c)]
    return float(f.min()) if f.size else 0.0

def solve(c,s,t,dx=1.,dy=1.,mask=None,astar=False,incumbent=None):
    # Sparse state: memory proportional to explored cells, not full edge table.
    h,w=c.shape
    for r,k in (s,t):
        if not (0<=r<h and 0<=k<w and np.isfinite(c[r,k])): return None
        if mask is not None and not mask[r,k]: return None
    mincost=_min_finite(c) if astar else 0.
    def heuristic(r,k): return mincost*math.hypot((r-t[0])*dy,(k-t[1])*dx)
    si=s[0]*w+s[1]; ti=t[0]*w+t[1]
    dist={si:0.}; parent={}; q=[(heuristic(*s),0.,si)]; expanded=0
    bound=incumbent['cost'] if incumbent is not None else math.inf
    while q:
        f,d,i=heapq.heappop(q)
        if d!=dist.get(i): continue
        if f>=bound: break
        expanded+=1
        if i==ti:
            path=[i]
            while path[-1]!=si: path.append(parent[path[-1]])
            return dict(path=[divmod(j,w) for j in path[::-1]],cost=d,expanded=expanded)
        r,k=divmod(i,w)
        for a,b,edge in neighbors(c,r,k,dx,dy):
            if mask is not None and not mask[a,b]: continue
            j=a*w+b; nd=d+edge
            if nd+heuristic(a,b)>=bound: continue
            if nd<dist.get(j,math.inf):
                dist[j]=nd; parent[j]=i; heapq.heappush(q,(nd+heuristic(a,b),nd,j))
    if incumbent is not None: return dict(incumbent,expanded=expanded)
    return None

def verify(c,s,t,dx,dy,upper,eps=0.):
    """Bounded verification with incumbent upper bound U.

    Runs A* with pruning threshold B=U/(1+eps). If a path cheaper than B exists it
    is returned and is provably optimal (C*<B). Otherwise no path costs less than B,
    so B is a valid global lower bound and U<=(1+eps)C* is certified.
    """
    h,w=c.shape
    for r,k in (s,t):
        if not (0<=r<h and 0<=k<w and np.isfinite(c[r,k])): return None
    mincost=_min_finite(c)
    bound=upper/(1+eps) if eps>0 else upper
    def heuristic(r,k): return mincost*math.hypot((r-t[0])*dy,(k-t[1])*dx)
    si=s[0]*w+s[1]; ti=t[0]*w+t[1]
    dist={si:0.}; parent={}; q=[(heuristic(*s),0.,si)]; expanded=0
    while q:
        f,d,i=heapq.heappop(q)
        if d!=dist.get(i): continue
        if f>=bound: break
        expanded+=1
        if i==ti:
            path=[i]
            while path[-1]!=si: path.append(parent[path[-1]])
            return dict(path=[divmod(j,w) for j in path[::-1]],cost=d,expanded=expanded,
                        lower_bound=d,certified_exact=True,gap_bound=0.,eps=float(eps))
        r,k=divmod(i,w)
        for a,b,edge in neighbors(c,r,k,dx,dy):
            j=a*w+b; nd=d+edge; hf=nd+heuristic(a,b)
            if hf>=bound: continue
            if nd<dist.get(j,math.inf):
                dist[j]=nd; parent[j]=i; heapq.heappush(q,(hf,nd,j))
    return dict(path=None,cost=None,expanded=expanded,lower_bound=bound,
                certified_exact=bool(eps<=0),gap_bound=float(eps),eps=float(eps))
