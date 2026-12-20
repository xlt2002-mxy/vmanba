import numpy as np
from vmlcp.augmentation import geometry,perturb,structure,synthetic,schedule,apply
from vmlcp.search import graph,label,solve
from vmlcp.geo import features,pool_label

def test_d4_invariance():
    c=np.arange(1,100,dtype=np.float32).reshape(9,11)
    c[3:6,5]=np.inf; s=(0,1); t=(8,9)
    y,cost=label(graph(c,30,30),c.shape,s,t)
    for k in range(4):
        for flip in (False,True):
            a,ss,tt=geometry(c,s,t,k,flip)
            yy,truth=label(graph(a,30,30),a.shape,ss,tt)
            expected=np.rot90(y,k)
            if flip: expected=np.flip(expected,1)
            assert np.isclose(cost,truth)
            assert np.array_equal(yy,expected)
            assert a[ss]==c[s] and a[tt]==c[t]

def test_noise_and_structure():
    c=np.ones((32,32),np.float32)*10; c[0,:]=np.inf
    s=(2,2); t=(29,29); rng=np.random.default_rng(42)
    for kind in ('noise','structure','synthetic'):
        a,ss,tt,_=apply(c,s,t,kind,rng,96)
        assert np.isfinite(a[ss]) and np.isfinite(a[tt])
        assert (a[np.isfinite(a)]>=0).all()
        if kind!='synthetic': assert np.isinf(a[0]).all()
        y,truth=label(graph(a,30,30),a.shape,ss,tt)
        if y is not None:
            r=solve(a,ss,tt,30,30)
            assert np.isclose(r['cost'],truth)
            assert all(y[p] for p in r['path'])

def test_schedule():
    from collections import Counter
    assert Counter(schedule('E4',20000,42))==dict(original=5000,geometry=5000,noise=5000,structure=3000,synthetic=2000)
    assert np.array_equal(schedule('E3',100,42),schedule('E3',100,42))
