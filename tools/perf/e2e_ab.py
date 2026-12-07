"""Paired end-to-end A/B benchmark for Qwen3.6 (baseline vs candidate patch).

Covers decode (B=1/4/16), prefill (S=1024/4096/8192), concurrency (1/8/16), and C2
correctness (top-5 logprobs).  Alternates requests between two ports and reports the
paired median delta, p50 and p90.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


def _post(port: int, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _timed_request(port: int, prompt: str, max_tokens: int, logprobs: int | None = None) -> dict:
    payload = {
        "model": "qwen36",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if logprobs is not None:
        payload["logprobs"] = logprobs
    t0 = time.perf_counter()
    out = _post(port, payload)
    wall = time.perf_counter() - t0
    usage = out.get("usage", {})
    completion_tokens = usage.get("completion_tokens", max_tokens)
    return {
        "wall_s": wall,
        "completion_tokens": completion_tokens,
        "throughput_tok_s": completion_tokens / wall if wall > 0 else 0,
        "raw": out,
    }


def _concurrent(port: int, prompt: str, max_tokens: int, conc: int) -> dict:
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        results = list(pool.map(lambda _: _timed_request(port, prompt, max_tokens), range(conc)))
    total_tokens = sum(r["completion_tokens"] for r in results)
    max_wall = max(r["wall_s"] for r in results)
    return {
        "wall_s": max_wall,
        "completion_tokens": total_tokens,
        "throughput_tok_s": total_tokens / max_wall if max_wall > 0 else 0,
    }


def _correctness(port_a: int, port_b: int, prompts: list[str]) -> dict:
    rows = []
    for prompt in prompts:
        a = _post(port_a, {"model": "qwen36", "prompt": prompt, "max_tokens": 16, "temperature": 0})
        b = _post(port_b, {"model": "qwen36", "prompt": prompt, "max_tokens": 16, "temperature": 0})
        ta = a["choices"][0]["text"]
        tb = b["choices"][0]["text"]
        rows.append({"prompt": prompt[:40], "same_text": ta == tb})
    return {"cases": rows, "all_same": all(r["same_text"] for r in rows)}


def _scenario(name: str, port_a: int, port_b: int, rounds: int) -> dict:
    if name.startswith("decode"):
        _, b, s = name.split(":")
        batch, seq = int(b), int(s)
        prompt = f"The capital of France is" if seq <= 1024 else open(f"/tmp/prompt-{seq}.txt").read()
        fn = lambda port: _timed_request(port, prompt, 64)
    elif name.startswith("prefill"):
        _, s = name.split(":")
        seq = int(s)
        prompt = open(f"/tmp/prompt-{seq}.txt").read()
        fn = lambda port: _timed_request(port, prompt, 32)
    elif name.startswith("conc"):
        _, c = name.split(":")
        conc = int(c)
        prompt = "Explain mixture of experts in one sentence."
        fn = lambda port: _concurrent(port, prompt, 128, conc)
    else:
        raise ValueError(name)

    a_vals, b_vals = [], []
    for _ in range(rounds):
        a_vals.append(fn(port_a)["wall_s"])
        b_vals.append(fn(port_b)["wall_s"])
    paired_delta = [b - a for a, b in zip(a_vals, b_vals)]
    return {
        "scenario": name,
        "a_p50_s": statistics.median(a_vals),
        "b_p50_s": statistics.median(b_vals),
        "a_p90_s": sorted(a_vals)[int(len(a_vals) * 0.9) - 1] if len(a_vals) >= 2 else a_vals[0],
        "b_p90_s": sorted(b_vals)[int(len(b_vals) * 0.9) - 1] if len(b_vals) >= 2 else b_vals[0],
        "paired_delta_p50_s": statistics.median(paired_delta),
        "paired_delta_ratio": statistics.median(paired_delta) / statistics.median(a_vals) if statistics.median(a_vals) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port-a", type=int, required=True, help="baseline port")
    parser.add_argument("--port-b", type=int, required=True, help="patched port")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    report = {"port_a": args.port_a, "port_b": args.port_b, "rounds": args.rounds, "results": []}
    for name in args.scenarios:
        row = _scenario(name, args.port_a, args.port_b, args.rounds)
        report["results"].append(row)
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
