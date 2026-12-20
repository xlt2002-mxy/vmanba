import argparse,json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from torch.utils.data import Dataset
from .geo import read_cost,features,pool_label
from .search import graph,label

def regions(path):
    with rasterio.open(path) as src: h,w=src.shape
    # Disjoint geographic blocks; one-raster pilot, not external generalization.
    a=h//2; b=w//2
    return {'train':[(0,0,a,b),(a,b,h-a,w-b)],
            'val':[(0,b,a,w-b)],'test':[(a,0,h-a,b)]}

def build(path,out,n=100,patches=(64,128),factors=(1,2,4),delta=.05,seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed); reg=regions(path)
    # Fit scale on training regions only, via window reads.
    maxima=[]
    for r,k,h,w in reg['train']:
        c,v,_,_=read_cost(path,Window(k,r,w,h))
        if v.any(): maxima.append(float(c[v].max()))
    scale=max(1.,max(maxima))
    manifest={'source':str(path),'scale':scale,'seed':seed,'delta':delta,'regions':reg,'counts':{}}
    for split,blocks in reg.items():
        folder=out/split; folder.mkdir(exist_ok=True)
        if list(folder.glob('*.npz')): raise ValueError(f"Use a fresh output directory: {folder}")
        target=n if split=='train' else max(1,n//5)
        made=0; tries=0
        while made<target and tries<target*30:
            tries+=1
            r,k,h,w=blocks[int(rng.integers(len(blocks)))]
            p=min(int(rng.choice(patches)),h,w)
            rr=r+int(rng.integers(h-p+1)); kk=k+int(rng.integers(w-p+1))
            c,v,tr,_=read_cost(path,Window(kk,rr,p,p))
            pts=np.argwhere(v)
            if len(pts)<max(2,p*p*.5): continue
            s,t=map(tuple,pts[rng.choice(len(pts),2,replace=False)])
            if np.linalg.norm(np.subtract(s,t))<p*.2: continue
            g=graph(c,abs(tr.a),abs(tr.e))
            y,cstar=label(g,c.shape,s,t,delta)
            if y is None: continue
            f=int(rng.choice(factors)); x=features(c,s,t,f,scale); yy=pool_label(y,f)
            np.savez_compressed(folder/f'{made:06d}.npz',x=x,y=yy,origin=[rr,kk],factor=f,
                                start=s,goal=t,cstar=cstar,cost=c,shape=c.shape,spacing=[abs(tr.a),abs(tr.e)])
            made+=1
        if made<target: raise RuntimeError(f"Only {made}/{target} samples for {split}")
        manifest['counts'][split]=made
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest

class Samples(Dataset):
    def __init__(self,folder,online=False):
        self.files=sorted(Path(folder).glob('*.npz')); self.online=online
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        with np.load(self.files[i]) as z:
            x,y=z['x'],z['y'][None].astype(np.float32)
            if self.online and np.all(z["shape"] % int(z["factor"]) == 0):
                if not np.isclose(*z['spacing']): raise ValueError('Online D4 requires square pixels')
                k=np.random.randint(4)
                x=np.rot90(x,k,axes=(-2,-1)); y=np.rot90(y,k,axes=(-2,-1))
                if np.random.random()<.5: x=np.flip(x,-1); y=np.flip(y,-1)
            return np.ascontiguousarray(x),np.ascontiguousarray(y)

def collate(batch):
    import torch
    h=max(x.shape[1] for x,y in batch); w=max(x.shape[2] for x,y in batch)
    h=(h+7)//8*8; w=(w+7)//8*8
    x=np.zeros((len(batch),7,h,w),np.float32); x[:,4]=1
    y=np.zeros((len(batch),1,h,w),np.float32); valid=np.zeros_like(y)
    for i,(a,b) in enumerate(batch):
        ah,aw=a.shape[1:]; x[i,:,:ah,:aw]=a; y[i,:,:ah,:aw]=b; valid[i,:,:ah,:aw]=1
    return tuple(torch.from_numpy(a) for a in (x,y,valid))
