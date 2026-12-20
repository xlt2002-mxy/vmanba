"""Spatial augmentation for scalar, nonnegative, square-pixel cost rasters."""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt

def geometry(c,s,t,k,flip):
    h,w=c.shape
    def point(p):
        r,j=map(int,p); hh,ww=h,w
        for _ in range(k%4):
            r,j=ww-1-j,r; hh,ww=ww,hh
        return (r,ww-1-j if flip else j)
    a=np.rot90(c,k)
    if flip: a=np.flip(a,1)
    return np.ascontiguousarray(a),point(s),point(t)

def field(shape,rng,sigma):
    z=gaussian_filter(rng.normal(size=shape),sigma,mode='reflect')
    return np.clip((z-z.mean())/(z.std()+1e-8),-3,3)

def perturb(c,rng,strength=.15,sigma=8):
    a=c.copy(); v=np.isfinite(a)
    z=field(a.shape,rng,sigma)
    a[v]*=np.exp(strength*z[v]).astype(np.float32)
    return a

def structure(c,s,t,rng):
    a=c.copy(); h,w=a.shape
    rr,cc=np.ogrid[:h,:w]
    kind=str(rng.choice(['obstacle','high_cost','low_corridor','barrier_gap']))
    r,j=rng.uniform(.2,.8,2)*[h,w]
    ellipse=((rr-r)/max(2,h*.13))**2+((cc-j)/max(2,w*.12))**2<=1
    if kind=='obstacle': a[ellipse]=np.inf
    elif kind=='high_cost': a[ellipse]*=float(rng.uniform(1.5,3))
    elif kind=='low_corridor':
        line=rng.uniform(.2,.8)*h+np.sin(cc/max(w,1)*np.pi*2)*h*.12
        band=np.abs(rr-line)<=max(1,h*.025)
        a[band]*=float(rng.uniform(.25,.6))
    else:
        wall=np.abs(cc-j)<=max(1,w*.025)
        gap=np.abs(rr-r)<=max(2,h*.06)
        a[wall & ~gap]=np.inf
    # Preserve original NoData and valid endpoints.
    a[~np.isfinite(c)]=np.inf
    a[s]=c[s]; a[t]=c[t]
    return a,kind

def synthetic(c,s,t,rng,scale):
    h,w=c.shape
    z=.65*field(c.shape,rng,max(2,min(h,w)/9))+.35*field(c.shape,rng,2)
    a=np.exp(np.log(max(1,scale))*(np.clip(z,-2,2)+2)/4).astype(np.float32)
    # Random obstacles; synthetic topology need not copy original NoData.
    mask=field(c.shape,rng,max(2,min(h,w)/12))>1.35
    a[mask]=np.inf
    a[s]=max(1,scale*.1); a[t]=max(1,scale*.1)
    return a

GROUPS={
    'E0':('original',),
    'E1':('original','geometry'),
    'E2':('original','geometry','noise'),
    'E3':('original','geometry','noise','structure'),
    'E4':('original','geometry','noise','structure','synthetic'),
    'E5':('synthetic',),
}
WEIGHTS={'original':.25,'geometry':.25,'noise':.25,'structure':.15,'synthetic':.10}

def schedule(group,n,seed):
    kinds=GROUPS[group]; weights=np.array([WEIGHTS[k] for k in kinds]); weights/=weights.sum()
    raw=weights*n; counts=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-counts))[:n-counts.sum()]: counts[i]+=1
    a=np.repeat(kinds,counts); np.random.default_rng(seed).shuffle(a)
    return a

def apply(c,s,t,kind,rng,scale,strength=.15,sigma=8):
    meta={'kind':kind}
    if kind=='geometry':
        # Exclude identity: seven nonidentity D4 transformations.
        i=int(rng.integers(1,8)); k=i%4; flip=i>=4
        c,s,t=geometry(c,s,t,k,flip); meta.update(k=k,flip=flip)
    elif kind=='noise':
        c=perturb(c,rng,strength,sigma); meta.update(strength=strength,sigma=sigma)
    elif kind=='structure':
        c,sub=structure(c,s,t,rng); meta['subtype']=sub
    elif kind=='synthetic': c=synthetic(c,s,t,rng,scale)
    elif kind!='original': raise ValueError(kind)
    return c,s,t,meta
