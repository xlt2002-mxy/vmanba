import argparse,csv,json,math,time,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import binary_dilation
from .data import build,Samples,collate
from .geo import read_cost,features,project_probability
from .model import VMLCP
from .search import solve,verify

def loss_fn(z,y,valid,obstacle):
    p=z.sigmoid(); weight=1+2*y
    bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*weight*valid).sum()/valid.sum().clamp_min(1)
    dice=1-(2*(p*y*valid).sum()+1e-6)/((p*valid).sum()+(y*valid).sum()+1e-6)
    obs=(obstacle>=1).float()*valid
    return .5*bce+.4*dice+.1*(p*obs).sum()/obs.sum().clamp_min(1)

def epoch(model,loader,device,opt=None):
    model.train(opt is not None); losses=[]; tp=fp=fn=0
    with torch.set_grad_enabled(opt is not None):
        for x,y,v in loader:
            x,y,v=[a.to(device) for a in (x,y,v)]
            z=model(x); loss=loss_fn(z,y,v,x[:,4:5])
            if opt is not None:
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            losses.append(float(loss.detach()))
            pred=(z.detach()>0)&(v>0); truth=(y>0)&(v>0)
            tp+=int((pred&truth).sum()); fp+=int((pred&~truth).sum()); fn+=int((~pred&truth).sum())
    return dict(loss=float(np.mean(losses)),dice=2*tp/max(1,2*tp+fp+fn),recall=tp/max(1,tp+fn),iou=tp/max(1,tp+fp+fn))

def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device(a.device); torch.set_num_threads(a.threads)
    folder=Path(a.data); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((folder/'manifest.json').read_text())
    loaders={k:DataLoader(Samples(folder/k,online=(k=='train' and a.online_geometry)),batch_size=a.batch,shuffle=k=='train',collate_fn=collate) for k in ('train','val','test')}
    model=VMLCP(a.width,a.state,use_fused=getattr(a,'use_fused',False)).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    best=float('inf'); history=[]
    for i in range(a.epochs):
        tr=epoch(model,loaders['train'],device,opt); va=epoch(model,loaders['val'],device); scheduler.step()
        row={'epoch':i+1,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}}
        history.append(row); print(row)
        if va['loss']<best:
            best=va['loss']; torch.save(dict(model=model.state_dict(),width=a.width,state=a.state,scale=meta['scale'],seed=a.seed,use_fused=model.use_fused,scan_backend='fused' if model.use_fused else 'reference'),out/'best.pt')
    with (out/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]); w.writeheader(); w.writerows(history)
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model'])
    test=epoch(model,loaders['test'],device)
    (out/'test_metrics.json').write_text(json.dumps(test,indent=2)); print('test',test)

def load(path,device,use_fused=None):
    ck=torch.load(path,map_location=device,weights_only=True)
    backend=ck.get('use_fused',False) if use_fused is None else bool(use_fused)
    model=VMLCP(ck['width'],ck['state'],use_fused=backend).to(device); model.load_state_dict(ck['model']); model.eval()
    return model,ck['scale']

def predict(c,s,t,model,scale,device,max_dim=128):
    start=time.perf_counter(); factor=max(1,math.ceil(max(c.shape)/max_dim))
    x=features(c,s,t,factor,scale)
    with torch.inference_mode():
        p=model(torch.from_numpy(x[None]).to(device)).sigmoid()[0,0].cpu().numpy()
    p=project_probability(p,factor,c.shape)
    return p,time.perf_counter()-start,factor

def guided(c,s,t,dx,dy,model,scale,device,max_dim=128,mode='fast',prediction=None,eps=.02):
    if prediction is None:
        p,pred_time,factor=predict(c,s,t,model,scale,device,max_dim)
    else:
        p,pred_time,factor=prediction
    start=time.perf_counter(); total_exp=0; attempts=0; result=None; ratio=1.
    for threshold,radius in [(0.7,2),(0.5,4),(0.3,8),(0.1,16)]:
        attempts+=1
        mask=binary_dilation(p>=threshold,iterations=radius*factor)&np.isfinite(c)
        mask[s]=np.isfinite(c[s]); mask[t]=np.isfinite(c[t])
        ratio=float(mask.mean())
        result=solve(c,s,t,dx,dy,mask=mask)
        if result is not None:
            total_exp+=result['expanded']; break
        # Failed search expansion count not available in baseline implementation.
    fallback=result is None; lower_bound=''; gap_bound=''; exact=False
    if fallback:
        result=solve(c,s,t,dx,dy); ratio=1.
        if result: total_exp+=result['expanded']; exact=True; lower_bound=result['cost']; gap_bound=0.
    elif mode=='exact':
        result=solve(c,s,t,dx,dy,astar=True,incumbent=result)
        total_exp+=result['expanded']; exact=True; lower_bound=result['cost']; gap_bound=0.
    elif mode=='bounded':
        v=verify(c,s,t,dx,dy,result['cost'],eps)
        total_exp+=v['expanded']
        if v['path'] is not None: result=dict(path=v['path'],cost=v['cost'])
        exact=v['certified_exact']; lower_bound=v['lower_bound']
        gap_bound=100*max(1e-12,result['cost']/v['lower_bound']-1) if not exact else 0.
    if result is not None:
        result.update(expanded_successful_searches=total_exp,attempts=attempts,fallback=fallback,
                      corridor_ratio=ratio,factor=factor,inference_s=pred_time,
                      total_s=pred_time+time.perf_counter()-start,certified_exact=exact,lower_bound=lower_bound,
                      gap_bound_pct=gap_bound)
    return result,p

def infer(a):
    import rasterio
    torch.set_num_threads(a.threads)
    device=torch.device(a.device); model,scale=load(a.checkpoint,device)
    c,v,tr,crs=read_cost(a.raster); s=tuple(a.start); t=tuple(a.goal)
    for r,k in (s,t):
        if not (0<=r<c.shape[0] and 0<=k<c.shape[1] and v[r,k]): raise ValueError("Invalid endpoint (row,col)")
    result,p=guided(c,s,t,abs(tr.a),abs(tr.e),model,scale,device,a.max_dim,a.mode,eps=a.eps)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    p[~v]=-9999
    with rasterio.open(out/'corridor_probability.tif','w',driver='GTiff',height=c.shape[0],width=c.shape[1],
                       count=1,dtype='float32',crs=crs,transform=tr,nodata=-9999,compress='deflate') as dst: dst.write(p.astype(np.float32),1)
    if result:
        coords=[list(tr*(k+.5,r+.5)) for r,k in result['path']]
        # GeoJSON standard coordinates are WGS84 longitude/latitude.
        from rasterio.warp import transform
        xx,yy=transform(crs,'EPSG:4326',[p[0] for p in coords],[p[1] for p in coords])
        geom={'type':'LineString','coordinates':list(zip(xx,yy))} if len(xx)>1 else {'type':'Point','coordinates':[xx[0],yy[0]]}
        props={k:v for k,v in result.items() if k!='path'}
        (out/'path.geojson').write_text(json.dumps({'type':'FeatureCollection','features':[{'type':'Feature','geometry':geom,'properties':props}]}))
    (out/'result.json').write_text(json.dumps(result,indent=2)); print('result',None if result is None else {k:v for k,v in result.items() if k!='path'})

def benchmark(a):
    torch.set_num_threads(a.threads); device=torch.device(a.device); model,scale=load(a.checkpoint,device)
    files=sorted((Path(a.data)/'test').glob('*.npz'))[:a.limit]
    if not files: raise ValueError("No test samples")
    # One untimed prediction warms up CUDA kernels; fast/exact then reuse one prediction.
    with np.load(files[0]) as z:
        predict(z['cost'],tuple(map(int,z['start'])),tuple(map(int,z['goal'])),model,scale,device,a.max_dim)
    rows=[]
    for file in files:
        with np.load(file) as z:
            c=z['cost']; s=tuple(map(int,z['start'])); t=tuple(map(int,z['goal'])); dx,dy=z['spacing']; truth=float(z['cstar'])
        prediction=predict(c,s,t,model,scale,device,a.max_dim)
        for method in ['dijkstra','astar','vmamba_fast','vmamba_bounded','vmamba_exact']:
            start=time.perf_counter()
            if method.startswith('vmamba'):
                r,_=guided(c,s,t,dx,dy,model,scale,device,a.max_dim,method.split('_')[1],prediction=prediction)
                elapsed=prediction[1]+time.perf_counter()-start
            else:
                r=solve(c,s,t,dx,dy,astar=method=='astar'); elapsed=time.perf_counter()-start
            if method in ('dijkstra','astar'): cert=True; gb=0.
            else: cert=r.get('certified_exact','') if r else ''; gb=r.get('gap_bound_pct','') if r else ''
            rows.append(dict(sample=file.stem,method=method,success=r is not None,
                cost=r['cost'] if r else '',gap_pct=100*(r['cost']/truth-1) if r and truth>0 else '',
                total_s=elapsed,expanded_successful_searches=(r.get('expanded_successful_searches',r.get('expanded','')) if r else ''),
                fallback=r.get('fallback','') if r else '',corridor_ratio=r.get('corridor_ratio','') if r else '',
                inference_s=r.get('inference_s','') if r else '',certified_exact=cert,gap_bound_pct=gb))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare'); q.add_argument('--raster',required=True); q.add_argument('--out',required=True)
    q.add_argument('--n',type=int,default=1000); q.add_argument('--patches',type=int,nargs='+',default=[64,128,256])
    q.add_argument('--factors',type=int,nargs='+',default=[1,2,4]); q.add_argument('--delta',type=float,default=.05); q.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('train'); q.add_argument('--data',required=True); q.add_argument('--out',required=True)
    q.add_argument('--epochs',type=int,default=50); q.add_argument('--batch',type=int,default=4); q.add_argument('--width',type=int,default=24)
    q.add_argument('--online-geometry',action='store_true'); q.add_argument('--use-fused',action='store_true'); q.add_argument('--state',type=int,default=8); q.add_argument('--lr',type=float,default=1e-4); q.add_argument('--seed',type=int,default=42)
    for name in ['infer','benchmark']:
        q=sub.add_parser(name); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True); q.add_argument('--max-dim',type=int,default=128)
        if name=='infer':
            q.add_argument('--raster',required=True); q.add_argument('--start',type=int,nargs=2,required=True); q.add_argument('--goal',type=int,nargs=2,required=True); q.add_argument('--mode',choices=['fast','bounded','exact'],default='fast'); q.add_argument('--eps',type=float,default=.02)
        else:
            q.add_argument('--data',required=True); q.add_argument('--limit',type=int,default=100)
    for name in ['train','infer','benchmark']:
        sub.choices[name].add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
        sub.choices[name].add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.cmd=='prepare': print(build(a.raster,a.out,a.n,a.patches,a.factors,a.delta,a.seed))
    else: globals()[a.cmd](a)

if __name__=='__main__': main()
