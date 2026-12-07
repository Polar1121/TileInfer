import os, sys, torch, time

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
x=torch.load(_data('pto_debug_inputs.pt'),map_location='cpu'); dev=torch.device('npu:0'); T=1024;H=32;Hg=16;D=128;C=128;nc=T//C
k=x['k'].to(dev).half().contiguous(); q=x['q'].to(dev).half().contiguous(); v=x['v'].to(dev).half().contiguous()
beta=x['beta'].to(dev).half().contiguous(); g=x['g'].to(dev).float().contiguous(); cu=x['cu'].to(dev).int().contiguous()
R=ref64(x,C); fn=load_tri_inverse(); ml,mf=chunk_gdn_causal_masks('npu',0,C); tc=total_chunks(1,T,C,cu)
g_sum=torch.empty(1,T,H,device=dev,dtype=torch.float32); run_chunk_cumsum(g,g_sum,chunk_size=C,cu_seqlens=cu,batch_size_override=1)
g_t=transpose_gates(g_sum); beta_t=transpose_beta(beta)
A=torch.zeros(1,T,H,C,device=dev,dtype=torch.float16); run_scaled_dot_kkt(k,beta,g_sum,ml,A,g_t=g_t,beta_t=beta_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg); torch.npu.synchronize()
Ai=solve_tril(A,cu,C,H,fn); torch.npu.synchronize()
outs=[]
for it in range(4):
    w=torch.empty_like(v); u=torch.empty_like(v); s=torch.zeros(tc*H,D,D,device=dev,dtype=torch.float16); vn=torch.empty_like(u); fs=torch.zeros(H,D,D,device=dev,dtype=torch.float16); o=torch.empty_like(vn)
    t=time.time()
    run_wy_fast(k,v,beta,g_sum,Ai,w,u,g_t=g_t,beta_t=beta_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg)
    run_chunk_h(k,w,u,g_sum,s,vn,fs,g_t=g_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg)
    run_chunk_o(q,k,vn,s,g_sum,mf,o,g_t=g_t,chunk_size=C,cu_seqlens=cu,batch_size_override=1,key_heads=Hg)
    torch.npu.synchronize(); dt=time.time()-t
    oc=(o.float()*D**-0.5).cpu(); fsc=fs.float().cpu()
    do=float((oc-R['o']).abs().max()); df=float((fsc.view(1,H,D,D)-R['fs']).abs().max())
    print(f"run{it}: o maxdiff={do:.3e} fs maxdiff={df:.3e} nan={int(torch.isnan(oc).sum())} wall={dt*1e3:.2f}ms", flush=True)
    outs.append((oc,fsc))
for i in range(1,4): print(f"  run{i} vs run0: o {float((outs[i][0]-outs[0][0]).abs().max()):.3e} fs {float((outs[i][1]-outs[0][1]).abs().max()):.3e}")
