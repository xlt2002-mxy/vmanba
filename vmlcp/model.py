import math
import torch
from torch import nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except (ImportError,OSError):
    selective_scan_fn=None

def reference_scan(u,dt,A,B,C,D):
    # Differentiable associative prefix scan, O(L log L) work.
    # u,dt: B,D,L; A: D,N; B,C: B,N,L
    a=torch.exp(dt.unsqueeze(2)*A[None,:,:,None])
    b=dt.unsqueeze(2)*B[:,None,:,:]*u.unsqueeze(2)
    step=1
    while step<u.shape[-1]:
        b=torch.cat((b[...,:step],b[...,step:]+a[...,step:]*b[...,:-step]),-1)
        a=torch.cat((a[...,:step],a[...,step:]*a[...,:-step]),-1)
        step*=2
    return (b*C[:,None,:,:]).sum(2)+D[None,:,None]*u

class SS2D(nn.Module):
    def __init__(self,d,n=8,use_fused=False):
        super().__init__()
        self.use_fused=bool(use_fused)
        if self.use_fused and selective_scan_fn is None:
            raise RuntimeError("use_fused=True requires mamba_ssm with CUDA kernels; install it and run the GPU parity test first")
        self.d=d; self.n=n
        self.in_proj=nn.Conv2d(d,2*d,1)
        self.dw=nn.Conv2d(d,d,3,padding=1,groups=d)
        self.params=nn.ModuleList(nn.Conv1d(d,d+2*n,1) for _ in range(4))
        self.A_log=nn.Parameter(torch.log(torch.arange(1,n+1,dtype=torch.float32)).repeat(4,d,1))
        self.D=nn.Parameter(torch.ones(4,d))
        self.out=nn.Conv2d(d,d,1)
        self.norm=nn.GroupNorm(1,d)
    def forward(self,x):
        u,z=self.in_proj(x).chunk(2,1); u=F.silu(self.dw(u))
        b,d,h,w=u.shape
        row=u.flatten(2); col=u.transpose(2,3).flatten(2)
        seq=[row,row.flip(-1),col,col.flip(-1)]
        outputs=[]
        for k,v in enumerate(seq):
            dt,B,C=self.params[k](v).split([d,self.n,self.n],1)
            dt=F.softplus(dt.float()-3); A=-self.A_log[k].float().exp()
            v=v.float().contiguous(); B=B.float().contiguous(); C=C.float().contiguous()
            if self.use_fused:
                o=selective_scan_fn(v,dt.contiguous(),A,B,C,self.D[k].float(),delta_softplus=False)
            else:
                o=reference_scan(v,dt,A,B,C,self.D[k].float())
            if k%2: o=o.flip(-1)
            if k>=2: o=o.reshape(b,d,w,h).transpose(2,3)
            else: o=o.reshape(b,d,h,w)
            outputs.append(o)
        y=sum(outputs)/4
        return self.out(self.norm(y.to(z.dtype))*F.silu(z))

class VSS(nn.Module):
    def __init__(self,d,n,use_fused=False):
        super().__init__(); self.norm=nn.GroupNorm(1,d); self.ssm=SS2D(d,n,use_fused)
        self.ff=nn.Sequential(nn.GroupNorm(1,d),nn.Conv2d(d,2*d,1),nn.GELU(),nn.Conv2d(2*d,d,1))
    def forward(self,x):
        x=x+self.ssm(self.norm(x)); return x+self.ff(x)

class VMLCP(nn.Module):
    # Lightweight VMamba-style encoder-decoder, not official pretrained VMamba.
    # Default scan backend is the tested pure-PyTorch reference_scan; fused
    # mamba_ssm kernels are opt-in only (see SS2D).
    def __init__(self,width=24,state=8,use_fused=False):
        super().__init__()
        self.use_fused=bool(use_fused)
        self.local=nn.Sequential(nn.Conv2d(7,width,3,padding=1),nn.GELU())
        self.patch=nn.Conv2d(width,width,4,stride=4)
        self.enc=VSS(width,state,self.use_fused)
        self.down=nn.Conv2d(width,2*width,2,stride=2)
        self.deep=VSS(2*width,state,self.use_fused)
        self.fuse=nn.Sequential(nn.Conv2d(3*width,width,3,padding=1),nn.GELU())
        self.head=nn.Sequential(nn.Conv2d(2*width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,1,1))
    def forward(self,x):
        h,w=x.shape[-2:]; x=F.pad(x,(0,(-w)%8,0,(-h)%8))
        l=self.local(x); a=self.enc(self.patch(l)); b=self.deep(self.down(a))
        b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
        a=self.fuse(torch.cat([a,b],1))
        a=F.interpolate(a,size=l.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(torch.cat([a,l],1))[...,:h,:w]
