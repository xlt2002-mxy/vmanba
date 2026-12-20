import numpy as np
import rasterio
from rasterio.windows import Window

def read_cost(path, window=None):
    with rasterio.open(path) as src:
        if not src.crs or not src.crs.is_projected:
            raise ValueError("Use a projected CRS with linear units before planning.")
        if abs(src.transform.b)>1e-9 or abs(src.transform.d)>1e-9:
            raise ValueError("Rotated rasters are not supported.")
        a=src.read(1,window=window,masked=True)
        c=np.asarray(a.data,dtype=np.float32).copy()
        # Match original GIS loader: NoData/mask, non-finite, negative and zero are impassable.
        valid=~np.ma.getmaskarray(a)&np.isfinite(c)&(c>0)
        c[~valid]=np.inf
        return c,valid,src.window_transform(window) if window else src.transform,src.crs

def aggregate(c, factor):
    # Integer blocks, padded outside the original map as invalid.
    h,w=c.shape; f=int(factor)
    if f<1: raise ValueError("factor must be positive")
    p=np.pad(c,((0,(-h)%f),(0,(-w)%f)),constant_values=np.inf)
    b=p.reshape(p.shape[0]//f,f,p.shape[1]//f,f).transpose(0,2,1,3)
    v=np.isfinite(b); n=v.sum((2,3)); safe=np.where(v,b,0).astype(np.float64)
    mean=safe.sum((2,3))/np.maximum(n,1)
    var=(safe**2).sum((2,3))/np.maximum(n,1)-mean**2
    lo=np.min(b,axis=(2,3)); hi=np.max(np.where(v,b,-np.inf),axis=(2,3))
    lo[n==0]=0; hi[n==0]=0
    return np.stack([mean,lo,hi,np.sqrt(np.maximum(var,0)),1-n/(f*f)]).astype(np.float32)

def features(c,s,t,factor,scale):
    x=aggregate(c,factor)
    x[:4]=np.log1p(x[:4])/np.log1p(scale)
    h,w=x.shape[1:]
    y=np.zeros((7,h,w),np.float32); y[:5]=x
    y[5,s[0]//factor,s[1]//factor]=1
    y[6,t[0]//factor,t[1]//factor]=1
    return y

def pool_label(y,f):
    h,w=y.shape
    p=np.pad(y,((0,(-h)%f),(0,(-w)%f)))
    return p.reshape(p.shape[0]//f,f,p.shape[1]//f,f).max((1,3))

def project_probability(p,f,shape):
    return np.repeat(np.repeat(p,f,0),f,1)[:shape[0],:shape[1]]
