"""Recompute labels and verify stored features, endpoints and reference costs."""
import argparse,json
from pathlib import Path
import numpy as np
from .geo import features,pool_label
from .search import graph,label

def audit(folder,limit=None):
    folder=Path(folder); m=json.loads((folder/'manifest.json').read_text())
    count=0
    for split in ('train','val','test'):
        files=sorted((folder/split).glob('*.npz'))
        if len(files)!=m['counts'][split]: raise AssertionError(f"Wrong count: {split}")
        for p in files[:limit]:
            with np.load(p) as z:
                c=z['cost']; s=tuple(z['start']); t=tuple(z['goal']); f=int(z['factor'])
                assert np.isfinite(c[s]) and np.isfinite(c[t]),p
                y,truth=label(graph(c,*z['spacing']),c.shape,s,t,m['delta'])
                assert y is not None and np.isclose(truth,z['cstar'],rtol=1e-8),p
                assert np.array_equal(pool_label(y,f),z['y']),p
                assert np.allclose(features(c,s,t,f,m['scale']),z['x']),p
                count+=1
    return count

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--limit',type=int)
    a=p.parse_args(); print('Audited samples:',audit(a.data,a.limit))
