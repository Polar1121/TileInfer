"""Build the Qwen3.6 hotspot table: theoretical roof vs measured, per module and E2E.

Model facts come from /home/models/Qwen3.6-35B-A3B/config.json:
  40 layers = 30 GDN linear-attention + 10 full-attention, hidden 2048,
  256 experts top-8 (+ one 512-wide shared expert), full attention 16 Q / 2 KV at
  head_dim 256 with an output gate, GDN 16 K / 32 V at 128/128, bf16.

Inputs:
  --hardware  tools/perf/calibrate.py output
  --gemm      tools/deepseek/bench_gemm_qwen36.py output (vendor ACLNN timings)
  --moe       tools/deepseek/bench_moe_fusedmoe.py output (real unquant_apply_mlp timings)
  --gate      tools/deepseek/bench_gate_qwen36.py output
  (E2E numbers are embedded from the graph-mode runs recorded in /tmp/b0g_*.json.)

The table deliberately separates:
  * T_roof: max(weight/activation bytes / HBM BW, FLOPs / bf16 peak)
  * T_meas: measured where a matching microbench exists, else "-"
  * unattributed: E2E measured minus the sum of measured modules, which is where
    attention / GDN recurrence / norms / graph-internal gaps live.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field

# ---- model facts -----------------------------------------------------------
H = 2048
I = 512
E = 256
TOPK = 8
SHARED = 512
LAYERS = 40
FULL_LAYERS = 10
GDN_LAYERS = 30

NQ = 16
NKV = 2
HD = 256
QOUT = NQ * HD            # 4096
GATE_OUT = QOUT           # attn_output_gate
QKV_OUT = QOUT * 2 + 2 * NKV * HD  # 9216

GDN_K = 16 * 128          # 2048
GDN_V = 32 * 128          # 4096
CONV_DIM = 2 * GDN_K + GDN_V       # 8192
IN_QKVZ = 2 * GDN_K + 2 * GDN_V    # 12288
IN_BA = 2 * 32            # 64
STATE_CONV = CONV_DIM * 3         # 24576
STATE_SSM = 32 * 128 * 128        # 524288

VOCAB = 248320
BF16 = 2
FP32 = 4


@dataclass
class Row:
    module: str
    scope: str            # "layer-full", "layer-gdn", "layer-moe", "e2e", "final"
    count: int
    bytes_per: float
    flops_per: float
    measured_per: float | None
    note: str = ""

    # filled later
    t_mem_ms: float = 0.0
    t_comp_ms: float = 0.0
    t_roof_ms: float = 0.0
    t_meas_ms: float | None = None
    eta: float | None = None
    bound: str = ""


def lin(m: int, k: int, n: int) -> tuple[float, float]:
    b = (m * k + n * k + m * n) * BF16
    f = 2.0 * m * n * k
    return b, f


def roof(row: Row, hw: dict) -> None:
    # Weight-read-dominated decode/prefill: use the measured read bandwidth (higher than
    # copy bandwidth), otherwise the roof is too optimistic and eta exceeds 1.
    bw = hw.get("hbm_read_tbs") or hw["hbm_bandwidth_tbs"]
    peak = hw["bf16_mma_peak_tflops"]
    row.t_mem_ms = row.bytes_per / (bw * 1e9)
    row.t_comp_ms = row.flops_per / (peak * 1e9)
    row.t_roof_ms = max(row.t_mem_ms, row.t_comp_ms)
    row.bound = "mem" if row.t_mem_ms >= row.t_comp_ms else "compute"
    if row.measured_per is not None:
        row.t_meas_ms = row.measured_per
        row.eta = row.t_roof_ms / row.t_meas_ms if row.t_meas_ms else None


def _attn_ms(attn: dict, phase: str, batch: int, seq: int) -> float | None:
    if phase == "prefill":
        for row in attn.get("prefill", []):
            if row["seq"] == seq:
                return row.get("causal_estimate_ms")
        return None
    for row in attn.get("decode", []):
        if row["batch"] == batch and row["seq"] == seq:
            return row["ms"]
    return None


def _gdn_conv(gdn: dict, batch: int, seq: int) -> float | None:
    for row in gdn.get("conv_proxy", []):
        if row["batch"] == batch and row["seq"] == seq:
            return row["ms"]
    return None


def _gdn_recur(gdn: dict, phase: str, batch: int, seq: int) -> float | None:
    if phase == "decode":
        for row in gdn.get("recurrent", []):
            if row["batch"] == batch:
                return row["ms"]
        return None
    for row in gdn.get("chunk_prefill", []):
        if row["seq"] == seq:
            return row["ms"]
    return None


def _lookup(rows: list[dict], name: str, m: int, key: str) -> float | None:
    exact = [r for r in rows if r.get("name") == name and r.get("m") == m]
    if exact:
        return exact[0][key]
    same = sorted([r for r in rows if r.get("name") == name], key=lambda r: r["m"])
    if not same:
        return None
    base = same[0]
    for r in same:
        if r["m"] <= m:
            base = r
    if base["m"] == 0:
        return None
    return base[key] * (m / base["m"])


def build(phase: str, batch: int, seq: int, hw: dict, gemm: list[dict], moe: list[dict],
          gate: list[dict], attn: dict, gdn: dict) -> list[Row]:
    m = batch if phase == "decode" else seq
    rows: list[Row] = []

    def add(module, scope, count, b, f, meas, note=""):
        rows.append(Row(module, scope, count, b, f, meas, note))

    # ---- embedding (prefill only) ----
    if phase == "prefill":
        add("embedding", "final", 1, m * H * BF16, 0, None, "gather")

    # ---- full attention layers ----
    b, f = lin(m, H, QKV_OUT)
    add("full_qkv", "layer-full", FULL_LAYERS, b, f, _lookup(gemm, "full_qkv", m, "aclnn_ms"))
    add("qk_norm_rope", "layer-full", FULL_LAYERS, 2 * m * (QOUT + NKV * HD) * BF16, m * (QOUT + NKV * HD) * 4,
        None, "norm + rope, read/write")
    if phase == "prefill":
        attn_f = 2.0 * m * seq * NQ * HD
        attn_b = (2 * m * NKV * HD + 2 * m * QOUT) * BF16
    else:
        attn_f = 4.0 * m * NQ * HD * seq
        attn_b = (2 * m * NKV * HD * seq + 2 * m * QOUT) * BF16
    add("full_attn", "layer-full", FULL_LAYERS, attn_b, attn_f,
        _attn_ms(attn, phase, batch, seq),
        "FIA full/2 (prefill) or FIA decode; GQA 16Q/2KV, head_dim 256")
    add("out_gate", "layer-full", FULL_LAYERS, 2 * m * QOUT * BF16, m * QOUT * 2, None, "sigmoid * gate")
    b, f = lin(m, QOUT, H)
    add("full_o", "layer-full", FULL_LAYERS, b, f, _lookup(gemm, "full_o", m, "aclnn_ms"))
    add("full_norms", "layer-full", FULL_LAYERS, 4 * m * H * BF16, m * H * 4, None, "input + post RMSNorm")

    # ---- GDN layers ----
    b, f = lin(m, H, IN_QKVZ)
    add("gdn_in_qkvz", "layer-gdn", GDN_LAYERS, b, f, _lookup(gemm, "gdn_in_qkvz", m, "aclnn_ms"))
    b, f = lin(m, H, IN_BA)
    add("gdn_ba", "layer-gdn", GDN_LAYERS, b, f, _lookup(gemm, "gdn_ba", m, "aclnn_ms"))
    conv_b = m * CONV_DIM * BF16 * 2 + batch * 2 * STATE_CONV * FP32
    conv_f = m * CONV_DIM * 4 * 2
    add("gdn_conv", "layer-gdn", GDN_LAYERS, conv_b, conv_f,
        _gdn_conv(gdn, batch, 1 if phase == "decode" else seq), "torch depthwise causal-conv proxy")
    rec_b = batch * 2 * STATE_SSM * FP32
    rec_f = m * 32 * 128 * 128 * 2
    add("gdn_recur", "layer-gdn", GDN_LAYERS, rec_b, rec_f,
        _gdn_recur(gdn, phase, batch, seq),
        "CANN recurrent (decode) / chunk single-call (prefill ref); roof counts state FLOPs only")
    add("gdn_norm", "layer-gdn", GDN_LAYERS, 2 * m * GDN_V * BF16, m * GDN_V * 2, None, "RMSNormGated")
    b, f = lin(m, GDN_V, H)
    add("gdn_out", "layer-gdn", GDN_LAYERS, b, f, _lookup(gemm, "gdn_out", m, "aclnn_ms"))
    add("gdn_norms", "layer-gdn", GDN_LAYERS, 4 * m * H * BF16, m * H * 4, None, "input + post RMSNorm")

    # ---- MoE, every layer ----
    gate_ms = None
    for r in gate:
        if r.get("m") == m:
            gate_ms = r["vendor_ms"]
            break
    if gate_ms is None:
        gate_ms = gate[min(range(len(gate)), key=lambda i: abs(gate[i]["m"] - m))]["vendor_ms"]
    gate_b, gate_f = lin(m, H, E)
    add("moe_gate", "layer-moe", LAYERS, gate_b, gate_f, gate_ms, "router + softmax top-k + renorm")

    if phase == "prefill":
        e_act = E
    else:
        e_act = E * (1.0 - (1.0 - 1.0 / E) ** (batch * TOPK))
    routed_b = e_act * 3 * H * I * BF16 + m * TOPK * H * BF16 * 2
    routed_f = 2.0 * m * TOPK * 3 * H * I
    if phase == "decode":
        moe_key = "decode_b1" if batch == 1 else "decode_b16"
    else:
        moe_key = {
            1024: "prefill_1024",
            4096: "prefill_4096",
            8192: "prefill_no_pad_65536",
        }.get(seq)
    moe_meas = next((c["vendor_fusedmoe_ms"] for c in moe if c["case"] == moe_key), None)
    add("moe_routed", "layer-moe", LAYERS, routed_b, routed_f, moe_meas,
        f"E_act={e_act:.1f}/{E}, GMM1+SwiGLU+GMM2")

    # Shared-expert weights are read once per step, not once per token.
    shared_b = 3 * H * SHARED * BF16 + m * H * BF16 * 2
    shared_f = 2.0 * m * 3 * H * SHARED
    gu = _lookup(gemm, "shared_gate_up", m, "aclnn_ms")
    dn = _lookup(gemm, "shared_down", m, "aclnn_ms")
    shared_meas = (gu + dn) if (gu is not None and dn is not None) else None
    add("moe_shared", "layer-moe", LAYERS, shared_b, shared_f, shared_meas, "always active")
    add("moe_combine", "layer-moe", LAYERS, 2 * m * H * BF16, 0, None, "combine + shared add")

    # ---- final ----
    add("final_norm", "final", 1, 2 * m * H * BF16, m * H * 2, None, "")
    # Standard serving computes logits for the last prompt token (prefill) or all decode
    # tokens, not for every prefill token.
    m_final = batch if phase == "decode" else 1
    b, f = lin(m_final, H, VOCAB)
    add("lm_head", "final", 1, b, f, _lookup(gemm, "lm_head", m_final, "aclnn_ms"))
    add("sampling", "final", 1, m_final * VOCAB * FP32, 0, None, "logits read + top-k")

    for row in rows:
        roof(row, hw)
    return rows


E2E = {
    ("decode", 1, 1024): (9.316, "TPOT"),
    ("decode", 1, 4096): (9.505, "TPOT"),
    ("decode", 1, 8192): (9.751, "TPOT"),
    ("decode", 16, 128): (15.12, "TPOT"),  # short-context conc16 run
    ("prefill", 1, 1024): (106.07, "TTFT"),
    ("prefill", 1, 4096): (339.72, "TTFT"),
    ("prefill", 1, 8192): (646.11, "TTFT"),
}


def summarize(rows: list[Row]) -> dict:
    sum_roof = sum(r.t_roof_ms * r.count for r in rows)
    sum_meas = sum(r.measured_per * r.count for r in rows if r.measured_per is not None)
    sum_mem = sum(r.t_mem_ms * r.count for r in rows)
    sum_comp = sum(r.t_comp_ms * r.count for r in rows)
    return {
        "sum_roof_ms": sum_roof,
        "sum_measured_modules_ms": sum_meas,
        "sum_mem_ms": sum_mem,
        "sum_comp_ms": sum_comp,
    }


def _phase_cn(phase: str) -> str:
    return "解码" if phase == "decode" else "预填充"


def _scope_cn(scope: str) -> str:
    return {
        "layer-moe": "MoE 层",
        "layer-gdn": "GDN 层",
        "layer-full": "全注意力层",
        "final": "最终",
    }.get(scope, scope)


def md_table(phase: str, batch: int, seq: int, rows: list[Row], hw: dict) -> str:
    e2e_ms, e2e_kind = E2E[(phase, batch, seq)]
    s = summarize(rows)
    unattr = e2e_ms - s["sum_measured_modules_ms"]
    mem_roof = sum(r.t_roof_ms * r.count for r in rows if r.bound == "mem")
    lines = [
        f"### {_phase_cn(phase)}  B={batch}  S={seq}",
        "",
        f"`{e2e_kind}` 实测 **{e2e_ms:.2f} ms** | 理论下限合计 **{s['sum_roof_ms']:.2f} ms** | "
        f"已测模块合计 {s['sum_measured_modules_ms']:.2f} ms | 未归因 {unattr:.2f} ms",
        "",
        "| 模块 | 作用域 | 次数 | 字节/次 | FLOPs/次 | 瓶颈 | 单次理论 | 理论合计 | 单次实测 | 实测合计 | η | 备注 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(rows, key=lambda x: -x.t_roof_ms * x.count):
        total_roof = r.t_roof_ms * r.count
        if r.t_meas_ms is not None:
            total_meas = r.t_meas_ms * r.count
            meas = f"{r.t_meas_ms:.3f}"
            meas_total = f"{total_meas:.3f}"
            eta = f"{r.eta:.2f}"
        else:
            meas = meas_total = eta = "-"
        bound = "带宽" if r.bound == "mem" else "算力"
        lines.append(
            f"| {r.module} | {_scope_cn(r.scope)} | {r.count} | {r.bytes_per/1e6:.1f} MB | "
            f"{r.flops_per/1e9:.2f} GF | {bound} | {r.t_roof_ms:.3f} | {total_roof:.3f} | "
            f"{meas} | {meas_total} | {eta} | {r.note} |"
        )
    lines.append("")
    lines.append(
        f"端到端效率 **η={s['sum_roof_ms']/e2e_ms:.2f}**（理论下限 / 实测）；"
        f"理论下限中带宽瓶颈占比 {mem_roof/s['sum_roof_ms']*100:.0f}%。"
    )
    return "\n".join(lines)


def overview_table(items: list[tuple]) -> str:
    lines = [
        "## 理论上限总览",
        "",
        "“理论下限”= 在给定硬件与形状下，单步/单请求**最低可能耗时**（`T_roof`）；"
        "“理论上限吞吐”= 1000 / `T_roof`。decode 是单流 tok/s，prefill 是单请求 req/s。",
        "",
        "| 场景 | 实测 | 理论下限 | 效率 η | 实测吞吐 | 理论上限吞吐 | 理论最多还能快 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for phase, batch, seq, kind, e2e_ms, summary in items:
        theory = summary["sum_roof_ms"]
        unit = "tok/s" if phase == "decode" else "req/s"
        lines.append(
            f"| {_phase_cn(phase)} B={batch} S={seq} | {e2e_ms:.2f} ms | {theory:.2f} ms | "
            f"{theory/e2e_ms:.2f} | {1000/e2e_ms:.1f} {unit} | {1000/theory:.1f} {unit} | "
            f"{e2e_ms/theory:.2f}× |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", default="/tmp/hardware_950pr.json")
    parser.add_argument("--gemm", default="/tmp/gemm_dense_qwen_cold2.json")
    parser.add_argument("--moe", default="/tmp/moe_fused_qwen.json")
    parser.add_argument("--gate", default="/tmp/gate.json")
    parser.add_argument("--attn", default="/tmp/attn_qwen36.json")
    parser.add_argument("--gdn", default="/tmp/gdn_qwen36.json")
    parser.add_argument("--out", default="/tmp/hotspot-qwen36-raw.md",
                        help="raw generated table; the curated doc is docs/notes/hotspot-qwen36.md")
    parser.add_argument("--json-out", default="/tmp/hotspot-qwen36.json")
    args = parser.parse_args()

    hw = json.load(open(args.hardware))
    gemm = json.load(open(args.gemm))["dense"]
    moe = json.load(open(args.moe))["cases"]
    gate = json.load(open(args.gate))["rows"]
    attn = json.load(open(args.attn))
    gdn = json.load(open(args.gdn))

    scenarios = [
        ("decode", 1, 1024),
        ("decode", 1, 4096),
        ("decode", 1, 8192),
        ("prefill", 1, 1024),
        ("prefill", 1, 4096),
        ("prefill", 1, 8192),
    ]
    parts = [
        "# Qwen3.6 热点表",
        "",
        f"硬件：{hw['device']} | HBM 读 {hw.get('hbm_read_tbs', hw['hbm_bandwidth_tbs'])} TB/s | "
        f"bf16 峰值 {hw['bf16_mma_peak_tflops']} TFLOPS | 发射 {hw['launch_overhead_us']} µs",
        "",
        "公式：`T_roof = max(字节 / 带宽, FLOPs / 峰值)`；`η = T_roof / T_meas`；"
        "`未归因 = 端到端实测 - 已测模块合计`（attention / GDN / norm / 图内空隙）。",
        "",
        "已测模块：vendor ACLNN GEMM、真实 `unquant_apply_mlp` MoE MLP、vendor router gate、"
        "FIA attention（prefill 用 full/2 估计 causal）、CANN recurrent delta rule（decode）、"
        "CANN chunked-delta 参考（prefill）、torch causal-conv 代理。vLLM 实际用的 Triton FLA "
        "在这套环境编译不过，所以 prefill 递归用 CANN chunk 作为参考。",
        "",
    ]
    payload = {"hardware": hw, "scenarios": []}
    overview_items: list[tuple] = []
    scenario_parts: list[str] = []
    for phase, batch, seq in scenarios:
        rows = build(phase, batch, seq, hw, gemm, moe, gate, attn, gdn)
        summary = summarize(rows)
        e2e_ms, e2e_kind = E2E[(phase, batch, seq)]
        overview_items.append((phase, batch, seq, e2e_kind, e2e_ms, summary))
        scenario_parts.append(md_table(phase, batch, seq, rows, hw))
        payload["scenarios"].append(
            {
                "phase": phase,
                "batch": batch,
                "seq": seq,
                "e2e_ms": E2E[(phase, batch, seq)][0],
                "e2e_kind": E2E[(phase, batch, seq)][1],
                "summary": summarize(rows),
                "rows": [
                    {
                        "module": r.module,
                        "scope": r.scope,
                        "count": r.count,
                        "bytes": r.bytes_per,
                        "flops": r.flops_per,
                        "t_mem_ms": r.t_mem_ms,
                        "t_comp_ms": r.t_comp_ms,
                        "t_roof_ms": r.t_roof_ms,
                        "t_meas_ms": r.t_meas_ms,
                        "eta": r.eta,
                        "bound": r.bound,
                        "note": r.note,
                    }
                    for r in rows
                ],
            }
        )
    parts.append(overview_table(overview_items))
    parts.append("")
    parts.extend(scenario_parts)
    parts.extend(
        [
            "## 关键结论",
            "",
            "1. **解码是带宽瓶颈，routed MoE 是最大单项缺口。** B=1/S=1024 时 router+MLP 只有其"
            "读权重下限的 40%（0.037 ms/层 下限 vs 0.092 ms 实测），而 `gdn_in_qkvz` 是 0.94、"
            "`lm_head` 是 1.01。差距来自 8 个路由 token 下的发射/利用率，不是 HBM。attention"
            "（0.20 ms）、GDN conv（0.38 ms）、GDN 递归（0.25 ms）现在已经测到，decode 的未归因"
            "只剩 ~0.25 ms，剩下要做的就是 MoE low-latency + gate 融合。",
            "2. **小算子是发射瓶颈，不是带宽瓶颈。** `moe_gate`（η=0.03）、`gdn_ba`（0.06）、"
            "shared expert（0.47）权重都很小，成本由 kernel/op 发射主导；这是图融合/减少 kernel"
            " 数最值钱的地方。",
            "3. **预填充被“读一遍 256 个专家”主导。** S=1024 时所有专家都被命中："
            "40 × 1.61 GB = 64.4 GB 路由权重，按 1.36 TB/s 约 47 ms；实测 routed MLP 已经到"
            " η=0.94。专家 FP4 化能把这层下限降到 1/4，这是量化最有力的理由。",
            "4. **长上下文预填充：attention + GDN 只能解释一部分。** 8K 时 FIA attention"
            " 4.19 ms/层 full（causal 估计 2.10；10 层约 21 ms），GDN conv 代理 0.52 ms/层"
            "（30 层约 15.5 ms），CANN chunk 预填充参考 2.62 ms/层（30 层约 79 ms）。三者合计"
            " ~115 ms，但未归因还有 373 ms；剩下的是 norm、调度空隙和 Triton-FLA 与 CANN chunk"
            " 的差异。vLLM 的 Triton FLA 在这套环境编译不过，所以 CANN chunk（1K/4K/8K 分别为"
            " 0.34/1.33/2.62 ms/层）只是参考。",
            "5. **B=16 暂不进表。** 128 路由 token 下 standalone MoE MLP 实测 0.63 ms/层，已经"
            "超过实测端到端 TPOT，不能代表真实融合路径；要等真实 `AscendFusedMoE` 的 batch-16"
            " profiling。",
            "6. **P1 已证不可行。** bf16 MoE 的 op 级融合（fused gate、shared 并 grouped）比基线"
            "慢 4–15%，Triton kernel 级 fused MoE 比 vendor 慢约 30%；说明 vendor 的 bf16 MoE"
            "路径已高度优化，缺口是小 batch 利用率问题而非融合问题。详见 `p1-moe-fusion-qwen36.md`。"
            "后续不做 bf16 融合 provider，转向量化与调度。",
            "",
            "注意事项：prefill attention 用 FIA **full** / 2 估计（设备拒绝 causal mask 路径）；"
            "GDN conv 是 torch depthwise-conv 代理（CANN fused conv 返回 561002，vllm-ascend"
            " 自定义 op 在当前安装未注册）；Triton FLA prefill kernel 在本机编译失败"
            "（`NameError: i_t is not defined`），所以 prefill 递归用 CANN chunk 参考；GDN 递归"
            "是算法性的（solve_tril/WY/小矩阵乘），其 roof 只统计状态更新 FLOPs，η≈0.01 不代表"
            "真实空间；GEMM 微基准用 2 GiB 读冲刷 L2，因为 `aclrtDeviceL2CacheFlush` 在本机失败；"
            "bf16 峰值（371.9 TFLOPS）是保守校准。",
            "",
            "## 复现",
            "",
            "```bash",
            "# 1) 硬件校准",
            "python tools/perf/calibrate.py --json-out /tmp/hardware_950pr.json",
            "# 2) 模块微基准（GEMM / MoE / gate / attention / GDN）",
            "python tools/deepseek/bench_gemm_qwen36.py --json-out /tmp/gemm_dense_qwen_cold2.json",
            "python tools/deepseek/bench_moe_fusedmoe.py --json-out /tmp/moe_fused_qwen.json",
            "python tools/deepseek/bench_gate_qwen36.py --json-out /tmp/gate.json",
            "python tools/deepseek/bench_attention_qwen36.py --json-out /tmp/attn_qwen36.json",
            "python tools/deepseek/bench_gdn_qwen36.py --json-out /tmp/gdn_qwen36.json",
            "# 3) 生成中文热点表（中间 JSON 只写 /tmp，不进仓库）",
            "python tools/perf/qwen36_hotspot.py",
            "```",
        ]
    )
    text = "\n".join(parts)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(text)
    print("SAVED", args.out, args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
