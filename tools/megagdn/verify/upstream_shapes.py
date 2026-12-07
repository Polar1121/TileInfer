import os, sys, importlib.util, torch, torch.nn.functional as F
os.environ.setdefault("PTO_MEMORY_MODEL","REGISTER_BASE")
R='/home/userlist/ww/TileInfer_xjx1/.work/deepseek/megagdn-pto'; sys.path.insert(0,R+'/kernels/triton_baseline'); pd=R+'/vllm_patch'; sys.path.insert(0,pd)
spec=importlib.util.spec_from_file_location('mgd_apply', pd+'/apply.py'); apply=importlib.util.module_from_spec(spec); spec.loader.exec_module(apply); apply.apply_pto_patch()
from chunk_gated_delta_rule import bind_triton
from fla_vendor.chunk import chunk_gated_delta_rule_fwd
fn=bind_triton(lambda *a,**k: (_ for _ in ()).throw(RuntimeError('vendor')))
dev=torch.device('npu:0'); H,Hg,D,C=32,16,128,128; scale=D**-0.5
SHAPES=[(256,None),(512,None),(1024,None),([0,256,512],512),([0,128,384,768],768),([0,384,512],512),([0,128,256,512],512)]
def r2(a,b):
    a=a.ravel().double(); b=b.ravel().double(); return float(1-((a-b)**2).sum()/((a-a.mean())**2).sum())
allok=True
for T_or_cu,T_total in SHAPES:
    cu_list=T_or_cu if isinstance(T_or_cu,list) else None; T=T_total if cu_list else T_or_cu
    torch.manual_seed(0)
    q=F.normalize(torch.randn(1,T,Hg,D,device=dev,dtype=torch.float16),dim=-1); k=F.normalize(torch.randn(1,T,Hg,D,device=dev,dtype=torch.float16),dim=-1)
    v=torch.randn(1,T,H,D,device=dev,dtype=torch.float16); g=F.logsigmoid(torch.randn(1,T,H,device=dev,dtype=torch.float32)); beta=torch.rand(1,T,H,device=dev,dtype=torch.float16)
    cu=torch.tensor(cu_list if cu_list else [0,T],dtype=torch.int32,device=dev)
    o,fs=fn(q,k,v,g,beta,scale=scale,initial_state=None,output_final_state=True,cu_seqlens=cu,use_qk_l2norm_in_kernel=False); torch.npu.synchronize()
    _,o_t,*_=chunk_gated_delta_rule_fwd(q,k,v,g,beta,scale,None,True,cu.long()); torch.npu.synchronize()
    oc=o.float().cpu(); ot=o_t.float().cpu(); d=(oc-ot).abs(); ratio=float((d*d).mean().sqrt())/float(ot.abs().mean()); R2=r2(oc,ot)
    ok=ratio<=0.02 and R2>=0.999 and int(torch.isnan(oc).sum())==0; allok&=ok
    print(f"{'varlen '+str(cu_list) if cu_list else 'T='+str(T):26s} {'PASS' if ok else 'FAIL'} rmse_ratio={ratio:.2e} r2={R2:.6f} maxdiff={float(d.max()):.3e} omax={float(oc.abs().max()):.3g} nan={int(torch.isnan(oc).sum())}", flush=True)
print("ALL PASS" if allok else "SOME FAILED")
