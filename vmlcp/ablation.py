"""Prepare matched datasets and run controlled augmentation ablations."""
import argparse,csv,hashlib,json,shutil,sys,subprocess
from pathlib import Path
from collections import Counter
import numpy as np
from .data import build
from .geo import features,pool_label
from .search import graph,label
from .augmentation import GROUPS,schedule,apply

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(a):
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    shared=out/'shared'
    if shared.exists(): raise ValueError("Use a fresh experiment directory")
    meta=build(a.raster,shared,a.n,a.patches,a.factors,a.delta,a.data_seed)
    meta['source_sha256']=digest(a.raster)
    files=sorted((shared/'train').glob('*.npz'))
    heldout={k:{p.name:digest(p) for p in sorted((shared/k).glob('*.npz'))} for k in ('val','test')}
    dump(out/'protocol.json',dict(source=meta['source'],source_sha256=meta['source_sha256'],
         data_seed=a.data_seed,delta=a.delta,patches=a.patches,factors=a.factors,
         n=a.n,heldout_sha256=heldout,groups=a.groups,strength=a.strength,sigma=a.sigma))
    for group in a.groups:
        dest=out/group; (dest/'train').mkdir(parents=True)
        for split in ('val','test'): shutil.copytree(shared/split,dest/split)
        kinds=schedule(group,len(files),a.data_seed); counts=Counter(); retries=0
        with (dest/'augmentation.jsonl').open('w',encoding='utf-8') as log:
            for i,(file,kind) in enumerate(zip(files,kinds)):
                with np.load(file) as z: raw={k:z[k] for k in z.files}
                c=raw['cost']; s=tuple(map(int,raw['start'])); t=tuple(map(int,raw['goal']))
                dx,dy=map(float,raw['spacing']); f=int(raw['factor'])
                if not np.isclose(dx,dy): raise ValueError("D4 augmentation requires square pixels")
                # Stable task-specific random stream; shared variants across groups
                # when the same base task receives the same augmentation.
                rng=np.random.default_rng(np.random.SeedSequence([a.data_seed,i,list(('original','geometry','noise','structure','synthetic')).index(kind)]))
                for attempt in range(40):
                    cc,ss,tt,info=apply(c,s,t,kind,rng,meta['scale'],a.strength,a.sigma)
                    y,truth=label(graph(cc,dx,dy),cc.shape,ss,tt,a.delta)
                    if y is not None: break
                    retries+=1
                else: raise RuntimeError(f"{group}/{file.name}: no reachable variant; adjust settings")
                # Recompute all labels, including geometry, before pooling. No stale labels.
                np.savez_compressed(dest/'train'/file.name,x=features(cc,ss,tt,f,meta['scale']),
                    y=pool_label(y,f),cost=cc,start=ss,goal=tt,cstar=truth,factor=f,
                    shape=cc.shape,spacing=[dx,dy],origin=raw['origin'],augmentation=str(kind))
                counts[str(kind)]+=1
                log.write(json.dumps(dict(sample=file.name,base=file.name,origin=raw['origin'].tolist(),
                     factor=f,attempts=attempt+1,cstar=truth,**info))+'\n')
        dump(dest/'manifest.json',dict(meta,group=group,augmentation_counts=dict(counts),retries=retries))
        print(group,dict(counts),'retries',retries,flush=True)

def invoke(args):
    subprocess.run([sys.executable,'-m','vmlcp.cli',*map(str,args)],check=True)

def run(a):
    root=Path(a.data); protocol=json.loads((root/'protocol.json').read_text())
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    groups=a.groups or protocol['groups']
    for group in groups:
        data=root/group
        for split,files in protocol['heldout_sha256'].items():
            actual={p.name:digest(p) for p in (data/split).glob('*.npz')}
            if actual!=files: raise RuntimeError(f"Held-out mismatch: {group}/{split}")
        for seed in a.seeds:
            dest=out/group/f'seed_{seed}'
            if dest.exists(): raise ValueError(f"Run already exists: {dest}")
            invoke(['train','--data',data,'--out',dest,'--epochs',a.epochs,'--batch',a.batch,
                    '--width',a.width,'--state',a.state,'--lr',a.lr,'--seed',seed,'--device',a.device,'--threads',a.threads])
            if not getattr(a,'no_benchmark',False):
                invoke(['benchmark','--data',data,'--checkpoint',dest/'best.pt','--out',dest/'benchmark.csv',
                        '--limit',a.limit,'--max-dim',a.max_dim,'--device',a.device,'--threads',a.threads])
            dump(dest/'run_config.json',dict(group=group,seed=seed,**{k:v for k,v in vars(a).items() if k not in ('cmd','groups','seeds')}))
    if not getattr(a,'no_benchmark',False): summarize(out)

def summarize(out):
    out=Path(out); rows=[]
    for p in sorted(out.glob('E*/seed_*/test_metrics.json')):
        if not (p.parent/'benchmark.csv').exists() or not (p.parent/'run_config.json').exists(): continue
        m=json.loads(p.read_text()); group=p.parent.parent.name; seed=int(p.parent.name.split('_')[-1])
        with (p.parent/'benchmark.csv').open() as f: bench=list(csv.DictReader(f))
        for method in sorted({r['method'] for r in bench}):
            b=[r for r in bench if r['method']==method]
            row=dict(group=group,seed=seed,method=method,n_tasks=len(b),**m)
            row['success_rate']=np.mean([r['success']=='True' for r in b])
            for key in ('gap_pct','total_s','corridor_ratio','inference_s'):
                vals=[float(r[key]) for r in b if r[key]!='']
                row[key]=float(np.mean(vals)) if vals else ''
            vals=[r['fallback']=='True' for r in b if r['fallback']!='']
            row['fallback_rate']=float(np.mean(vals)) if vals else ''
            vals=[r.get('certified_exact','')=='True' for r in b if r.get('certified_exact','')!='']
            row['cert_rate']=float(np.mean(vals)) if vals else ''
            vals=[float(r['gap_bound_pct']) for r in b if r.get('gap_bound_pct','')!='']
            row['gap_bound_pct']=float(np.mean(vals)) if vals else ''
            rows.append(row)
    if not rows: raise ValueError("No completed runs")
    def write(name,rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write('per_seed.csv',rows)
    agg=[]
    for group,method in sorted({(r['group'],r['method']) for r in rows}):
        subset=[r for r in rows if r['group']==group and r['method']==method]
        row=dict(group=group,method=method,n_seeds=len(subset))
        for k in ('loss','dice','recall','iou','success_rate','gap_pct','total_s','corridor_ratio','inference_s','fallback_rate','cert_rate','gap_bound_pct'):
            vals=[float(r[k]) for r in subset if r[k]!='']
            row[k+'_mean']=float(np.mean(vals)) if vals else ''
            row[k+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else ''
        agg.append(row)
    write('summary.csv',agg)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare'); q.add_argument('--raster',required=True); q.add_argument('--out',required=True)
    q.add_argument('--n',type=int,default=1000); q.add_argument('--patches',type=int,nargs='+',default=[64,128,256])
    q.add_argument('--factors',type=int,nargs='+',default=[1,2,4]); q.add_argument('--delta',type=float,default=.05)
    q.add_argument('--data-seed',type=int,default=42); q.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    q.add_argument('--strength',type=float,default=.15); q.add_argument('--sigma',type=float,default=8)
    q=sub.add_parser('run'); q.add_argument('--data',required=True); q.add_argument('--out',required=True)
    q.add_argument('--groups',nargs='+',choices=GROUPS); q.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    q.add_argument('--epochs',type=int,default=50); q.add_argument('--batch',type=int,default=4)
    q.add_argument('--width',type=int,default=24); q.add_argument('--state',type=int,default=8)
    q.add_argument('--lr',type=float,default=1e-4); q.add_argument('--device',default='cpu')
    q.add_argument('--threads',type=int,default=4); q.add_argument('--limit',type=int,default=100)
    q.add_argument('--max-dim',type=int,default=128)
    q.add_argument('--no-benchmark',dest='no_benchmark',action='store_true')
    q=sub.add_parser('summarize'); q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.cmd=='prepare':
        if a.n<1 or min(a.patches)<8 or min(a.factors)<1 or a.delta<0 or not 0<=a.strength<=1 or a.sigma<=0: p.error("Invalid dataset settings")
        prepare(a)
    elif a.cmd=='run': run(a)
    else: summarize(a.out)
if __name__=='__main__': main()
