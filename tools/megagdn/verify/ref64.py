import os

_VD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".work", "deepseek", "megagdn-pto", "extra-info")


def _data(name):
    """Captured real Qwen3.6 GDN-prefill inputs: persistent copy first, /tmp fallback."""
    p = os.path.join(_VD, name)
    return p if os.path.exists(p) else os.path.join("/tmp", name)

import torch
def ref64(x, C=64, dtype=torch.float64):
    q=x['q'].to(dtype); k=x['k'].to(dtype); v=x['v'].to(dtype); g=x['g'].to(dtype); beta=x['beta'].to(dtype)
    B,T,Hg,D=q.shape; H=v.shape[2]; G=H//Hg; nc=(T+C-1)//C; scale=D**-0.5
    Tp=nc*C
    if Tp!=T:  # zero-pad a partial last chunk: zero g is flat, zero k/v/beta/q contribute nothing
        z=lambda t,n: torch.cat([t,torch.zeros(B,n,*t.shape[2:],dtype=t.dtype)],1)
        q,k,v,beta,g=z(q,Tp-T),z(k,Tp-T),z(v,Tp-T),z(beta,Tp-T),z(g,Tp-T)
        T=Tp
    kh=k.repeat_interleave(G,dim=2); qh=q.repeat_interleave(G,dim=2)          # [B,T,H,D]
    gc=g.view(B,nc,C,H).cumsum(2)                                              # [B,nc,C,H]
    def blk(t): return t.view(B,nc,C,H,D).permute(0,1,3,2,4)                   # [B,nc,H,C,D]
    K=blk(kh); V=blk(v); Q=blk(qh); BE=beta.view(B,nc,C,H).permute(0,1,3,2)   # [B,nc,H,C]
    Gc=gc.permute(0,1,3,2)                                                      # [B,nc,H,C]
    KK=torch.matmul(K,K.transpose(-1,-2))
    A=torch.tril(KK*torch.exp(Gc[...,None]-Gc[...,None,:])*BE[...,None],diagonal=-1)
    Ai=torch.linalg.inv(torch.eye(C,dtype=dtype)+A)
    eG=torch.exp(Gc)
    u=torch.matmul(Ai,(V*BE[...,None])); w=torch.matmul(Ai,(K*BE[...,None]*eG[...,None]))
    S=torch.zeros(B,H,D,D,dtype=dtype); Sb=torch.zeros(B,nc,H,D,D,dtype=dtype); Vn=torch.zeros_like(u)
    gl=Gc[...,-1]                                                               # [B,nc,H]
    for c in range(nc):
        Sb[:,c]=S
        vn=u[:,c]-torch.matmul(w[:,c],S)
        kt=K[:,c]*torch.exp(gl[:,c][...,None,None]-Gc[:,c][...,None])
        S=torch.exp(gl[:,c])[...,None,None]*S+torch.matmul(kt.transpose(-1,-2),vn)
        Vn[:,c]=vn
    QK=torch.matmul(Q,K.transpose(-1,-2))
    m=torch.tril(torch.ones(C,C,dtype=dtype),diagonal=0)
    intra=torch.tril(QK*torch.exp(Gc[...,None]-Gc[...,None,:])*m,diagonal=0)
    o=torch.matmul(intra,Vn)+torch.matmul(Q*torch.exp(Gc)[...,None],Sb)
    o=o.permute(0,1,3,2,4).reshape(B,T,H,D)*scale
    fs=S
    return dict(o=o,fs=fs,w=w.view(B,nc,H,C,D).permute(0,1,3,2,4).reshape(B,T,H,D),u=u.view(B,nc,H,C,D).permute(0,1,3,2,4).reshape(B,T,H,D),A=A,Ai=Ai,gc=Gc,Sb=Sb,Vn=Vn)
if __name__=='__main__':
    import sys, time
    x=torch.load(_data('pto_debug_inputs.pt'),map_location='cpu'); tri=torch.load(_data('triton_ref.pt'),map_location='cpu')
    torch.set_num_threads(24)
    for C in (64,128):
        t=time.time(); r=ref64(x,C); o=r['o'].float(); fs=r['fs'].float(); ro=tri['o']; rf=tri['fs']
        d=(o-ro).abs(); df=(fs.view(1,32,128,128)-rf).abs()
        ss=float(((ro-ro.mean())**2).sum()); r2=1-float(((o-ro)**2).sum())/ss
        print(f"C={C}: o max={float(o.abs().max()):.4f} ref max={float(ro.abs().max()):.4f} maxdiff={float(d.max()):.2e} r2={r2:.6f} | fs max={float(fs.abs().max()):.3f} ref={float(rf.abs().max()):.3f} maxdiff={float(df.max()):.2e} | {time.time()-t:.1f}s")
        torch.save({k:t for k,t in r.items()}, f'/tmp/kilo/mgd/ref64_C{C}.pt')
