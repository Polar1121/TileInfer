"""C4-style end-to-end benchmark with ABSOLUTE numbers (TTFT / TPOT / throughput).

Unlike e2e_ab.py (wall-time ratio only), this reports, per scenario and per port:
  ttft_ms (p50/p90), tpot_ms (p50/p90), throughput_tok_s
for the baseline arm and the candidate arm, measured alternately (paired rounds).

Scenarios:
  decode:B:S   B concurrent streams, S-token prompt, 128 output tokens
  prefill:S    one S-token prompt, 1 output token (TTFT)
  conc:C       C concurrent streams, short prompt, 128 output tokens

Usage:
  python tools/perf/c4_bench.py --port-a 8360 --port-b 8362 --rounds 4 \
      --scenarios decode:1:1024 decode:4:1024 decode:16:1024 \
                  prefill:1024 prefill:4096 prefill:8192 conc:4 conc:16 \
      --correctness --json-out /tmp/c4.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


def _post_stream(port: int, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": "qwen36",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    last = None
    text_chunks = 0
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if choices:
                text = choices[0].get("text") or ""
                if text:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    text_chunks += 1
            if obj.get("usage"):
                usage_tokens = obj["usage"].get("completion_tokens")
    end = time.perf_counter()
    if first is None:
        first = end
    n = usage_tokens or text_chunks or 1
    tpot = ((last - first) * 1000 / (n - 1)) if (last is not None and n > 1) else 0.0
    return {
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": tpot,
        "wall_ms": (end - start) * 1000,
        "tokens": n,
    }


def _run_scenario(port: int, name: str) -> dict:
    if name.startswith("decode"):
        _, b, s = name.split(":")
        batch, seq = int(b), int(s)
        prompt = open(f"/tmp/prompt-{seq}.txt").read() if seq > 1024 else "The capital of France is"
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
            results = list(pool.map(lambda _: _post_stream(port, prompt, 128), range(batch)))
        total_tokens = sum(r["tokens"] for r in results)
        max_wall = max(r["wall_ms"] for r in results) / 1000
        return {
            "ttft_ms": [r["ttft_ms"] for r in results],
            "tpot_ms": [r["tpot_ms"] for r in results],
            "throughput_tok_s": total_tokens / max_wall if max_wall else 0.0,
        }
    if name.startswith("prefill"):
        _, s = name.split(":")
        seq = int(s)
        prompt = open(f"/tmp/prompt-{seq}.txt").read()
        r = _post_stream(port, prompt, 1)
        return {"ttft_ms": [r["ttft_ms"]], "tpot_ms": [r["tpot_ms"]], "throughput_tok_s": 1 / (r["wall_ms"] / 1000)}
    if name.startswith("conc"):
        _, c = name.split(":")
        conc = int(c)
        prompt = "Explain mixture of experts in one sentence."
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            results = list(pool.map(lambda _: _post_stream(port, prompt, 128), range(conc)))
        total_tokens = sum(r["tokens"] for r in results)
        max_wall = max(r["wall_ms"] for r in results) / 1000
        return {
            "ttft_ms": [r["ttft_ms"] for r in results],
            "tpot_ms": [r["tpot_ms"] for r in results],
            "throughput_tok_s": total_tokens / max_wall if max_wall else 0.0,
        }
    raise ValueError(name)


def _p50(values):
    return statistics.median(values) if values else 0.0


def _p90(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, int(len(ordered) * 0.9) - 1)]


def _correctness(port_a: int, port_b: int, prompts: list[str]) -> dict:
    def text(port, prompt):
        payload = {"model": "qwen36", "prompt": prompt, "max_tokens": 16, "temperature": 0}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        out = json.loads(urllib.request.urlopen(req, timeout=120).read())
        return out["choices"][0]["text"]

    rows = []
    for prompt in prompts:
        a = text(port_a, prompt)
        b = text(port_b, prompt)
        rows.append({"prompt": prompt[:40], "same_text": a == b})
    return {"cases": rows, "all_same": all(r["same_text"] for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port-a", type=int, required=True)
    parser.add_argument("--port-b", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    report = {
        "port_a": args.port_a,
        "port_b": args.port_b,
        "rounds": args.rounds,
        "scenarios": [],
    }
    for name in args.scenarios:
        a_runs, b_runs = [], []
        for _ in range(args.rounds):
            a_runs.append(_run_scenario(args.port_a, name))
            b_runs.append(_run_scenario(args.port_b, name))

        def combine(runs):
            ttft = [v for r in runs for v in r["ttft_ms"]]
            tpot = [v for r in runs for v in r["tpot_ms"]]
            tput = [r["throughput_tok_s"] for r in runs]
            return {
                "ttft_p50_ms": _p50(ttft),
                "ttft_p90_ms": _p90(ttft),
                "tpot_p50_ms": _p50(tpot),
                "tpot_p90_ms": _p90(tpot),
                "throughput_tok_s": _p50(tput),
            }

        a = combine(a_runs)
        b = combine(b_runs)
        row = {"scenario": name, "baseline": a, "candidate": b}
        report["scenarios"].append(row)
        print(json.dumps(row), flush=True)

    if args.correctness:
        prompts = [
            "The capital of France is",
            "Explain mixture of experts in one sentence.",
            open("/tmp/prompt-1024.txt").read()[:2000],
        ]
        report["correctness"] = _correctness(args.port_a, args.port_b, prompts)
        print(json.dumps({"correctness": report["correctness"]}), flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)


if __name__ == "__main__":
    main()
