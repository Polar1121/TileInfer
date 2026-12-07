import os, sys, torch

_VD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".work", "deepseek", "megagdn-pto", "extra-info")


def _data(name):
    """Captured real Qwen3.6 GDN-prefill inputs: persistent copy first, /tmp fallback."""
    p = os.path.join(_VD, name)
    return p if os.path.exists(p) else os.path.join("/tmp", name)

os.environ.setdefault("PTO_MEMORY_MODEL","REGISTER_BASE")
from megagdn_pto.kernel_libs import (run_chunk_cumsum, run_scaled_dot_kkt, transpose_gates, transpose_beta,
    chunk_gdn_causal_masks, run_wy_fast, run_chunk_h, run_chunk_o, total_chunks)
from megagdn_pto.fast_inverse import solve_tril, load_tri_inverse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ref64 import ref64
x=torch.load(_data('pto_debug_inputs.pt'),map_location='cpu'); dev=torch.device('npu:0'); H=32;Hg=16;D=128;C=128
fn=load_tri_inverse(); ml,mf=chunk_gdn_causal_masks('npu',0,C)
def st(tag,got,ref):
    g=got.detach().float().cpu(); r=ref.detach().float().cpu(); fin=torch.isfinite(g); d=(g-r).abs()
    rel=float(d[fin].pow(2).mean().sqrt())/max(float(r.pow(2).mean().sqrt()),1e-12)
    flag='' if rel<3e-2 else '   <-- BAD'
    print(f"  {tag:11s} maxdiff={float(d[fin].max()) if fin.any() else float('nan'):.3e} relRMSE={rel:.2e} nan={int((~torch.isfinite(g)).sum())}{flag}", flush=True)
def take(t,T):
    """Slice when short, else tile the 1K capture (keeps gates realistic)."""
    if T<=t.shape[1]: return t[:,:T]
    n=(T+t.shape[1]-1)//t.shape[1]; return torch.cat([t]*n,1)[:,:T]
for T in (int(a) for a in sys.argv[1].split(',')):
    xs={k:take(x[k],T) for k in ('q','k','v','g','beta')}; R=ref64(xs,C); nc=(T+C-1)//C
    q=xs['q'].to(dev).half().contiguous(); k=xs['k'].to(dev).half().contiguous(); v=xs['v'].to(dev).half().contiguous()
    beta=xs['beta'].to(dev).half().contiguous(); g=xs['g'].to(dev).float().contiguous(); cu=torch.tensor([0,T],dtype=torch.int32,device=dev)
    print(f"=== T={T} ({nc} chunks, last valid={T-(nc-1)*C}) ===", flush=True)
    g_sum=torch.empty(1,T,H,device=dev,dtype=torch.float32); run_chunk_cumsum(g,g_sum,chunk_size=C,cu_seqlens=cu,batch_size_override=1); torch.npu.synchronize()
    st('cumsum',g_sum,R['gc'].permute(0,1,3,2).reshape(1,nc*C,H)[:,:T])
    g_t=transpose_gates(g_sum); beta_t=transpose_beta(beta)
    A=torch.zeros(1,T,H,C,device=dev,dtype=torch.float16); run_scaled_dot_kkt(k,beta,g_sum,ml,A,g_t=g_t,beta_t=beta_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg); torch.npu.synchronize()
    st('kkt_raw',A,R['A'].permute(0,1,3,2,4).reshape(1,nc*C,H,C)[:,:T])
    Ai=solve_tril(A,cu,C,H,fn); torch.npu.synchronize(); st('solve_tril',Ai,R['Ai'].permute(0,1,3,2,4).reshape(1,nc*C,H,C)[:,:T])
    w=torch.empty_like(v); u=torch.empty_like(v); run_wy_fast(k,v,beta,g_sum,Ai,w,u,g_t=g_t,beta_t=beta_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg); torch.npu.synchronize()
    st('wy_w',w,R['w'][:,:T]); st('wy_u',u,R['u'][:,:T])
    tc=total_chunks(1,T,C,cu); s=torch.zeros(tc*H,D,D,device=dev,dtype=torch.float16); vn=torch.empty_like(u); fs=torch.zeros(H,D,D,device=dev,dtype=torch.float16)
    run_chunk_h(k,w,u,g_sum,s,vn,fs,g_t=g_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg); torch.npu.synchronize()
    st('chunkh_s',s,R['Sb'].reshape(tc*H,D,D)); st('chunkh_vnew',vn,R['Vn'].permute(0,1,3,2,4).reshape(1,nc*C,H,D)[:,:T]); st('chunkh_fs',fs.view(1,H,D,D),R['fs'])
    o=torch.empty_like(vn); run_chunk_o(q,k,vn,s,g_sum,mf,o,g_t=g_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg); torch.npu.synchronize()
    st('chunk_o',o.float()*D**-0.5,R['o'][:,:T])
