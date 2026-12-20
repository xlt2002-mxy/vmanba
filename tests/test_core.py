import numpy as np
import torch
from vmlcp.search import graph,label,solve,verify
from vmlcp.geo import features,pool_label,project_probability
from vmlcp.model import reference_scan,VMLCP

def test_search():
    c=np.ones((9,11),np.float32); c[2:8,5]=np.inf
    s=(4,1); t=(4,9)
    y,truth=label(graph(c,30,30),c.shape,s,t)
    r=solve(c,s,t,30,30)
    assert np.isclose(r['cost'],truth)
    assert all(y[p] for p in r['path'])
    mask=np.zeros_like(c,dtype=bool)
    for p in r['path']: mask[p]=True
    candidate=solve(c,s,t,30,30,mask=mask)
    assert np.isclose(solve(c,s,t,30,30,astar=True,incumbent=candidate)['cost'],truth)

def test_verify_bounded():
    rng=np.random.default_rng(1)
    c=rng.uniform(1,50,(24,28)).astype(np.float32); c[3:9,10:12]=np.inf
    s=(1,1); t=(22,26); r=solve(c,s,t,30,30); truth=r['cost']
    v=verify(c,s,t,30,30,truth*1.3,.02)
    assert v['certified_exact'] and np.isclose(v['cost'],truth) and all(c[p]<np.inf for p in v['path'])
    v=verify(c,s,t,30,30,truth,.02)
    assert v['path'] is None and np.isclose(v['lower_bound'],truth/1.02) and v['lower_bound']<=truth+1e-9
    v=verify(c,s,t,30,30,truth,0.)
    assert v['path'] is None and v['certified_exact'] and np.isclose(v['lower_bound'],truth)

def test_odd_shape():
    c=np.ones((17,19),np.float32); x=features(c,(0,0),(16,18),3,96)
    assert x.shape==(7,6,7)
    assert project_probability(x[0],3,c.shape).shape==c.shape
    assert pool_label(c,3).shape==(6,7)
    m=VMLCP(4,2); z=m(torch.tensor(x[None])); assert z.shape==(1,1,6,7)
    z.mean().backward()

def test_scan():
    torch.manual_seed(0)
    u=torch.randn(2,3,9); dt=torch.rand_like(u); A=-torch.rand(3,2); B=torch.rand(2,2,9); C=torch.rand_like(B); D=torch.rand(3)
    state=torch.zeros(2,3,2); out=[]
    for i in range(9):
        state=torch.exp(dt[:,:,i,None]*A)*state+dt[:,:,i,None]*B[:,None,:,i]*u[:,:,i,None]
        out.append((state*C[:,None,:,i]).sum(2)+D*u[:,:,i])
    assert torch.allclose(reference_scan(u,dt,A,B,C,D),torch.stack(out,-1),atol=1e-5)
