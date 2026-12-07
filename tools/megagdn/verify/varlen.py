import os, sys, importlib.util, torch

_VD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".work", "deepseek", "megagdn-pto", "extra-info")


def _data(name):
    """Captured real Qwen3.6 GDN-prefill inputs: persistent copy first, /tmp fallback."""
    p = os.path.join(_VD, name)
    return p if os.path.exists(p) else os.path.join("/tmp", name)

os.environ.setdefault("PTO_MEMORY_MODEL","REGISTER_BASE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ref64 import ref64
pd='/home/userlist/ww/TileInfer_xjx1/.work/deepseek/megagdn-pto/vllm_patch'; sys.path.insert(0,pd)
spec=importlib.util.spec_from_file_location('mgd_apply', pd+'/apply.py'); apply=importlib.util.module_from_spec(spec); spec.loader.exec_module(apply); apply.apply_pto_patch()
from chunk_gated_delta_rule import bind_triton
fn=bind_triton(lambda *a,**k: (_ for _ in ()).throw(RuntimeError('vendor')))
x=torch.load(_data('pto_debug_inputs.pt'),map_location='cpu'); dev=torch.device('npu:0'); D=128; sc=D**-0.5
lens=[300,56,668,128,1000]; T=sum(lens); cu_cpu=[0]
for l in lens: cu_cpu.append(cu_cpu[-1]+l)
cat=lambda t,n: torch.cat([t]*n,1)
x2={k:cat(x[k],3)[:,:T] for k in ('q','k','v','g','beta')}
def devt(t,dt): return t.to(dev).to(dt).contiguous()
cu=torch.tensor(cu_cpu,dtype=torch.int32,device=dev)
o_v,fs_v=fn(devt(x2['q'],torch.bfloat16),devt(x2['k'],torch.bfloat16),devt(x2['v'],torch.bfloat16),devt(x2['g'],torch.float32),devt(x2['beta'],torch.bfloat16),scale=sc,initial_state=None,output_final_state=True,cu_seqlens=cu,use_qk_l2norm_in_kernel=False)
torch.npu.synchronize(); print("varlen fs shape",tuple(fs_v.shape),"o",tuple(o_v.shape))
ok=True
for i,l in enumerate(lens):
    s,e=cu_cpu[i],cu_cpu[i+1]; xs={k:x2[k][:,s:e] for k in ('q','k','v','g','beta')}; R=ref64(xs,128)
    ov=o_v[0,s:e].float().cpu(); fv=fs_v[i].float().cpu(); ro=R['o'][:,:l]; rf=R['fs']; d=(ov-ro).abs(); df=(fv-rf[0]).abs()
    rel=float(d.pow(2).mean().sqrt())/float(ro.pow(2).mean().sqrt()); good=rel<3e-2 and int(torch.isnan(ov).sum())==0; ok&=good
    print(f" seq{i} len={l:4d}: o relRMSE={rel:.2e} maxdiff={float(d.max()):.3e} nan={int(torch.isnan(ov).sum())} | fs maxdiff={float(df.max()):.3e} {'OK' if good else 'BAD'}")
print("VARLEN_OK" if ok else "VARLEN_BAD")
