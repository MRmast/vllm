#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible Agent + RAG Mixed-Workload Benchmark & Ablation Suite
for vLLM V1 Cache-Aware Aging Scheduling and Clock-LRU Hot-Block Protection.

Usage:
    # 1. Generate a deterministic mixed workload trace (once)
    python benchmarks/bench_cache_aware_ablation.py generate \
        --output workload_agent_rag.jsonl --num-requests 160 --seed 42

    # 2. Run against each server configuration (G0 / G1 / G2 / G3)
    python benchmarks/bench_cache_aware_ablation.py run \
        --workload workload_agent_rag.jsonl \
        --model /mnt/ssdData-01/home/wzh/work/models/Qwen3.5-9B \
        --name G0_baseline \
        --qps 4.0 \
        --output results/G0_baseline.json

    # 3. Print Markdown comparison table & generate 4-panel ablation figure
    python benchmarks/bench_cache_aware_ablation.py plot \
        results/G0_baseline.json results/G1_no_aging.json \
        results/G2_aging.json results/G3_full.json \
        --out-fig results/ablation_results.png
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Deterministic Realistic Prompt Generator (Agent System Prompts + Cold RAG)
# ---------------------------------------------------------------------------

_VOCAB_POOL = [
    "distributed", "inference", "scheduler", "kvcache", "prefix", "attention",
    "throughput", "latency", "memory", "bandwidth", "tensor", "pipeline",
    "quantization", "eviction", "policy", "workload", "multiturn", "agentic",
    "retrieval", "document", "context", "streaming", "checkpoint", "prefill",
    "decoding", "batching", "preemption", "starvation", "fairness", "goodput",
    "service", "objective", "routing", "locality", "capacity", "pressure",
    "hardware", "kernel", "fusion", "compiler", "runtime", "profiler",
    "telemetry", "metric", "histogram", "percentile", "baseline", "ablation",
    "architecture", "transformer", "deltanet", "mamba", "hybrid", "protocol",
    "schema", "function", "callback", "database", "storage", "analytics",
    "finance", "medical", "engineering", "research", "assistant", "workflow",
]


def _make_text_block(rng: random.Random, tag: str, approx_words: int) -> str:
    """Create non-degenerate realistic prose of ~approx_words words.

    Avoids repeating identical short phrases so tokenizers produce stable,
    realistic token counts and distinct prefix block hashes.
    """
    sentences: list[str] = [f"[Context Header: {tag}]"]
    words_so_far = 4
    sent_idx = 0
    while words_so_far < approx_words:
        length = rng.randint(14, 24)
        chosen = rng.choices(_VOCAB_POOL, k=length)
        sentence = (
            f"Section {sent_idx} ({tag}): "
            + " ".join(chosen).capitalize()
            + "."
        )
        sentences.append(sentence)
        words_so_far += length + 4
        sent_idx += 1
    return " ".join(sentences)


def generate_workload(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)

    # 1. Build K shared hot prefixes (Agent system prompts / tool schemas / hot docs)
    hot_prefixes: list[str] = []
    for k in range(args.num_hot_prefixes):
        hot_prefixes.append(
            _make_text_block(
                rng,
                tag=f"AGENT_SHARED_PREFIX_{k:02d}",
                approx_words=args.hot_prefix_words,
            )
        )

    # Zipf-like popularity weights so top prefixes are genuinely hot (hit_count >= 2)
    zipf_weights = [1.0 / ((k + 1) ** args.zipf_alpha) for k in range(args.num_hot_prefixes)]

    # Warmup items: one request per hot prefix (replayed before measurement)
    warmup_records: list[dict[str, Any]] = []
    for k, prefix in enumerate(hot_prefixes):
        suffix = f"\nUser warmup question {k}: Summarize key constraints briefly."
        warmup_records.append(
            {
                "phase": "warmup",
                "req_id": f"warmup_{k:03d}",
                "kind": "hot",
                "prefix_id": k,
                "prompt": prefix + suffix,
                "max_tokens": 16,
                "unit_arrival_time": 0.0,
            }
        )

    # 2. Main trace: interleave hot multi-turn requests and cold one-off long scans
    main_records: list[dict[str, Any]] = []
    unit_t = 0.0
    for idx in range(args.num_requests):
        # Normalized inter-arrival time (mean = 1.0 -> scaled by 1/qps at runtime)
        # Optional burstiness mixes short gaps with occasional pauses.
        if args.bursty and (idx % 12) < 8:
            unit_t += rng.expovariate(2.0)
        else:
            unit_t += rng.expovariate(1.0)

        is_hot = rng.random() < args.hot_ratio
        if is_hot:
            prefix_id = rng.choices(range(args.num_hot_prefixes), weights=zipf_weights, k=1)[0]
            user_query = (
                f"\nTurn {idx} User Query: "
                + _make_text_block(rng, tag=f"USER_Q_{idx:04d}", approx_words=args.hot_suffix_words)
                + "\nAnswer concisely:"
            )
            prompt = hot_prefixes[prefix_id] + user_query
            kind = "hot"
        else:
            prefix_id = -1
            cold_words = rng.randint(
                int(args.cold_prompt_words * 0.85),
                int(args.cold_prompt_words * 1.15),
            )
            prompt = (
                _make_text_block(rng, tag=f"COLD_RAG_DOC_{idx:04d}", approx_words=cold_words)
                + f"\nQuestion {idx}: Provide a short executive summary:"
            )
            kind = "cold"

        main_records.append(
            {
                "phase": "main",
                "req_id": f"req_{idx:04d}",
                "kind": kind,
                "prefix_id": prefix_id,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "unit_arrival_time": round(unit_t, 6),
            }
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in warmup_records + main_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_hot = sum(1 for r in main_records if r["kind"] == "hot")
    n_cold = len(main_records) - n_hot
    print(
        f"[OK] Generated {out_path}: {len(warmup_records)} warmup + "
        f"{len(main_records)} main requests (hot={n_hot}, cold={n_cold}, "
        f"K={args.num_hot_prefixes}, seed={args.seed})"
    )


# ---------------------------------------------------------------------------
# Prometheus /metrics Scraper (Exact Engine-Side Prefix Cache Hit Rate)
# ---------------------------------------------------------------------------

_METRIC_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _sum_prometheus_metric(metrics_text: str, base_name: str) -> float:
    """Sum a Prometheus counter across engines (handles optional _total & labels)."""
    pat = _METRIC_RE_CACHE.get(base_name)
    if pat is None:
        pat = re.compile(
            rf"^{re.escape(base_name)}(?:_total)?(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$",
            re.MULTILINE,
        )
        _METRIC_RE_CACHE[base_name] = pat
    return sum(float(m.group(1)) for m in pat.finditer(metrics_text))


async def scrape_vllm_metrics(session: Any, base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        async with session.get(url, timeout=10) as resp:
            if resp.status != 200:
                return {}
            text = await resp.text()
    except Exception:
        return {}
    return {
        "prefix_cache_hits": _sum_prometheus_metric(text, "vllm:prefix_cache_hits"),
        "prefix_cache_queries": _sum_prometheus_metric(text, "vllm:prefix_cache_queries"),
        "num_preemptions": _sum_prometheus_metric(text, "vllm:num_preemptions"),
    }


# ---------------------------------------------------------------------------
# Async Streaming Client
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


async def send_streaming_completion(
    session: Any,
    endpoint: str,
    model: str,
    rec: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": rec["prompt"],
        "max_tokens": rec["max_tokens"],
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first_token: float | None = None
    token_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    error_msg: str | None = None

    try:
        async with session.post(endpoint, json=payload, timeout=timeout_s) as resp:
            if resp.status != 200:
                body = await resp.text()
                error_msg = f"HTTP {resp.status}: {body[:200]}"
            else:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices") or []
                    if choices:
                        text = choices[0].get("text")
                        if text:
                            now = time.perf_counter()
                            if t_first_token is None:
                                t_first_token = now
                            token_chunks += 1

                    usage = chunk.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
                        details = usage.get("prompt_tokens_details") or {}
                        if details.get("cached_tokens") is not None:
                            cached_tokens = details["cached_tokens"]
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = (t_first_token - t_start) * 1000.0 if t_first_token is not None else e2e_ms
    out_toks = completion_tokens if completion_tokens > 0 else token_chunks
    if t_first_token is not None and out_toks > 1:
        tpot_ms = ((t_end - t_first_token) * 1000.0) / (out_toks - 1)
    else:
        tpot_ms = 0.0

    return {
        "req_id": rec["req_id"],
        "kind": rec["kind"],
        "prefix_id": rec["prefix_id"],
        "ok": error_msg is None and t_first_token is not None,
        "error": error_msg,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "prompt_tokens": prompt_tokens,
        "output_tokens": out_toks,
        "cached_tokens": cached_tokens,
    }


async def run_benchmark_async(args: argparse.Namespace) -> None:
    import aiohttp

    workload_path = Path(args.workload)
    records = [json.loads(line) for line in workload_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    warmup_recs = [r for r in records if r["phase"] == "warmup"]
    main_recs = [r for r in records if r["phase"] == "main"]
    if args.max_requests and args.max_requests < len(main_recs):
        main_recs = main_recs[: args.max_requests]

    endpoint = args.base_url.rstrip("/") + "/v1/completions"
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # 1. Quick Prefix Cache Sanity Check
        if not args.skip_sanity and warmup_recs:
            m0 = await scrape_vllm_metrics(session, args.base_url)
            probe_rec = dict(warmup_recs[0])
            probe_rec["req_id"] = "sanity_0"
            r0 = await send_streaming_completion(session, endpoint, args.model, probe_rec, args.request_timeout)
            probe_rec["req_id"] = "sanity_1"
            probe_rec["prompt"] = probe_rec["prompt"] + " Follow-up check."
            r1 = await send_streaming_completion(session, endpoint, args.model, probe_rec, args.request_timeout)
            m1 = await scrape_vllm_metrics(session, args.base_url)
            d_hits = m1.get("prefix_cache_hits", 0.0) - m0.get("prefix_cache_hits", 0.0)
            d_queries = m1.get("prefix_cache_queries", 0.0) - m0.get("prefix_cache_queries", 0.0)
            print(
                f"[Sanity] Req0 ok={r0['ok']} (TTFT={r0['ttft_ms']:.1f}ms, prompt_toks={r0['prompt_tokens']}), "
                f"Req1 ok={r1['ok']} (TTFT={r1['ttft_ms']:.1f}ms, cached_toks={r1['cached_tokens']}), "
                f"/metrics delta hits={d_hits:.0f}/{d_queries:.0f}"
            )
            if not (r0["ok"] and r1["ok"]):
                raise RuntimeError(f"Sanity check failed: r0={r0['error']}, r1={r1['error']}")
            if d_hits <= 0 and r1["cached_tokens"] <= 0:
                print(
                    "[WARNING] Prefix cache hits == 0 on sanity check! "
                    "Verify --enable-prefix-caching (and --enable-mamba-shared-prefix-checkpoint for Qwen3.5)."
                )

        # 2. Warmup Phase (identical across all ablation groups)
        print(f"[Warmup] Running {len(warmup_recs)} warmup requests...")
        sem = asyncio.Semaphore(4)

        async def _run_warmup(rec: dict[str, Any]) -> None:
            async with sem:
                await send_streaming_completion(session, endpoint, args.model, rec, args.request_timeout)

        await asyncio.gather(*[_run_warmup(r) for r in warmup_recs])
        await asyncio.sleep(0.5)

        # 3. Main Replay Phase
        metrics_before = await scrape_vllm_metrics(session, args.base_url)
        print(
            f"[Run: {args.name}] Replaying {len(main_recs)} requests at QPS={args.qps:.2f} "
            f"(SLO: TTFT<={args.slo_ttft_ms}ms, TPOT<={args.slo_tpot_ms}ms)..."
        )

        t_bench_start = time.perf_counter()
        tasks: list[asyncio.Task[dict[str, Any]]] = []
        base_unit_t = main_recs[0]["unit_arrival_time"] if main_recs else 0.0

        for idx, rec in enumerate(main_recs):
            target_offset = (rec["unit_arrival_time"] - base_unit_t) / args.qps
            now_offset = time.perf_counter() - t_bench_start
            if target_offset > now_offset:
                await asyncio.sleep(target_offset - now_offset)
            tasks.append(
                asyncio.create_task(
                    send_streaming_completion(session, endpoint, args.model, rec, args.request_timeout)
                )
            )
            if (idx + 1) % 40 == 0:
                print(f"  dispatched {idx + 1}/{len(main_recs)} requests...")

        results = await asyncio.gather(*tasks)
        t_bench_end = time.perf_counter()
        metrics_after = await scrape_vllm_metrics(session, args.base_url)

    wall_s = max(t_bench_end - t_bench_start, 1e-6)
    ok_res = [r for r in results if r["ok"]]
    hot_res = [r for r in ok_res if r["kind"] == "hot"]
    cold_res = [r for r in ok_res if r["kind"] == "cold"]

    ttfts = sorted(r["ttft_ms"] for r in ok_res)
    hot_ttfts = sorted(r["ttft_ms"] for r in hot_res)
    cold_ttfts = sorted(r["ttft_ms"] for r in cold_res)
    tpots = sorted(r["tpot_ms"] for r in ok_res if r["tpot_ms"] > 0)
    e2es = sorted(r["e2e_ms"] for r in ok_res)

    slo_met = [
        r
        for r in ok_res
        if r["ttft_ms"] <= args.slo_ttft_ms and r["tpot_ms"] <= args.slo_tpot_ms
    ]
    goodput_pct = (100.0 * len(slo_met) / len(results)) if results else 0.0

    delta_hits = metrics_after.get("prefix_cache_hits", 0.0) - metrics_before.get("prefix_cache_hits", 0.0)
    delta_queries = metrics_after.get("prefix_cache_queries", 0.0) - metrics_before.get("prefix_cache_queries", 0.0)
    delta_preemptions = metrics_after.get("num_preemptions", 0.0) - metrics_before.get("num_preemptions", 0.0)
    engine_hit_rate_pct = (100.0 * delta_hits / delta_queries) if delta_queries > 0 else 0.0

    summary = {
        "name": args.name,
        "model": args.model,
        "qps": args.qps,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "total_requests": len(results),
        "succeeded_requests": len(ok_res),
        "failed_requests": len(results) - len(ok_res),
        "wall_time_s": round(wall_s, 3),
        "throughput_req_s": round(len(ok_res) / wall_s, 3),
        "output_tok_s": round(sum(r["output_tokens"] for r in ok_res) / wall_s, 2),
        "prefix_cache_hit_rate_pct": round(engine_hit_rate_pct, 2),
        "prefix_cache_hits_tokens": int(delta_hits),
        "prefix_cache_queries_tokens": int(delta_queries),
        "num_preemptions": int(delta_preemptions),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "ttft_p99_ms": round(_percentile(ttfts, 99), 2),
        "hot_ttft_mean_ms": round(statistics.mean(hot_ttfts), 2) if hot_ttfts else 0.0,
        "cold_ttft_mean_ms": round(statistics.mean(cold_ttfts), 2) if cold_ttfts else 0.0,
        "cold_ttft_p99_ms": round(_percentile(cold_ttfts, 99), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
        "tpot_p99_ms": round(_percentile(tpots, 99), 2),
        "e2e_mean_ms": round(statistics.mean(e2es), 2) if e2es else 0.0,
        "e2e_p99_ms": round(_percentile(e2es, 99), 2),
        "slo_goodput_pct": round(goodput_pct, 2),
        "slo_goodput_req_s": round(len(slo_met) / wall_s, 3),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "requests": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print(f"RESULT SUMMARY: {args.name}  (saved -> {out_path})")
    print("=" * 72)
    for k, v in summary.items():
        print(f"  {k:<30s}: {v}")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Comparison Table & 4-Panel Publication-Ready Ablation Chart
# ---------------------------------------------------------------------------


def plot_results(args: argparse.Namespace) -> None:
    loaded = []
    for path_str in args.result_files:
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        loaded.append(data)

    # 1. Print GitHub Markdown Table (ready for README / resume)
    print("\n### Ablation Experiment Summary (Markdown)\n")
    headers = [
        "Group",
        "Prefix Hit Rate (%)",
        "Mean TTFT (ms)",
        "P99 TTFT (ms)",
        "Cold P99 TTFT (ms)",
        "Mean TPOT (ms)",
        "SLO Goodput (%)",
        "Preemptions",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for item in loaded:
        s = item["summary"]
        row = [
            s["name"],
            f"{s['prefix_cache_hit_rate_pct']:.2f}%",
            f"{s['ttft_mean_ms']:.1f}",
            f"{s['ttft_p99_ms']:.1f}",
            f"{s['cold_ttft_p99_ms']:.1f}",
            f"{s['tpot_mean_ms']:.1f}",
            f"{s['slo_goodput_pct']:.1f}%",
            str(s["num_preemptions"]),
        ]
        print("| " + " | ".join(row) + " |")
    print()

    # 2. Plot 4-panel figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [d["summary"]["name"] for d in loaded]
    x = list(range(len(names)))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.suptitle("vLLM V1 Cache-Aware Aging Scheduler + Clock-LRU Hot-Block Ablation", fontsize=14, fontweight="bold")

    # Panel 1: Prefix Cache Hit Rate (%)
    ax = axes[0, 0]
    vals = [d["summary"]["prefix_cache_hit_rate_pct"] for d in loaded]
    bars = ax.bar(x, vals, color=colors[: len(names)], width=0.55)
    ax.set_title("Prefix Cache Hit Rate (%) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Hit Rate (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    # Panel 2: Mean TTFT vs Overall P99 TTFT vs Cold P99 TTFT
    ax = axes[0, 1]
    w = 0.25
    mean_t = [d["summary"]["ttft_mean_ms"] for d in loaded]
    p99_t = [d["summary"]["ttft_p99_ms"] for d in loaded]
    cold_p99_t = [d["summary"]["cold_ttft_p99_ms"] for d in loaded]
    ax.bar([i - w for i in x], mean_t, width=w, label="Mean TTFT", color="#4C78A8")
    ax.bar(x, p99_t, width=w, label="Overall P99 TTFT", color="#F58518")
    ax.bar([i + w for i in x], cold_p99_t, width=w, label="Cold-Req P99 TTFT", color="#E45756")
    ax.set_title("TTFT Mean vs Tail Latency (ms) ↓")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 3: SLO Goodput (%)
    ax = axes[1, 0]
    gp = [d["summary"]["slo_goodput_pct"] for d in loaded]
    bars = ax.bar(x, gp, color=colors[: len(names)], width=0.55)
    ax.set_title("SLO Goodput Attainment (%) ↑")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Goodput (%)")
    ax.set_ylim(0, max(105, max(gp) * 1.15 if gp else 100))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, gp):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    # Panel 4: TTFT CDF
    ax = axes[1, 1]
    for idx, item in enumerate(loaded):
        ttfts = sorted(r["ttft_ms"] for r in item["requests"] if r["ok"])
        if not ttfts:
            continue
        ys = [(i + 1) / len(ttfts) * 100.0 for i in range(len(ttfts))]
        ax.plot(ttfts, ys, label=item["summary"]["name"], linewidth=2.0, color=colors[idx % len(colors)])
    ax.set_title("TTFT Empirical CDF (Left is Better)")
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("Percentile (%)")
    ax.axhline(99, color="gray", linestyle=":", alpha=0.6, label="P99")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_fig = Path(args.out_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig)
    print(f"[OK] Saved ablation figure -> {out_fig}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="vLLM Cache-Aware + Hot-Block Ablation Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate deterministic Agent + Cold RAG workload.jsonl")
    p_gen.add_argument("--output", default="workload_agent_rag.jsonl")
    p_gen.add_argument("--num-requests", type=int, default=160)
    p_gen.add_argument("--num-hot-prefixes", type=int, default=8)
    p_gen.add_argument("--hot-ratio", type=float, default=0.65)
    p_gen.add_argument("--zipf-alpha", type=float, default=1.1)
    p_gen.add_argument("--hot-prefix-words", type=int, default=1200, help="~1600-2000 tokens per shared prefix")
    p_gen.add_argument("--hot-suffix-words", type=int, default=50)
    p_gen.add_argument("--cold-prompt-words", type=int, default=1500, help="~2000-2500 tokens per one-off cold scan")
    p_gen.add_argument("--max-tokens", type=int, default=64)
    p_gen.add_argument("--bursty", action="store_true", default=True)
    p_gen.add_argument("--seed", type=int, default=42)

    p_run = sub.add_parser("run", help="Replay workload against a running vLLM OpenAI server")
    p_run.add_argument("--workload", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--name", required=True, help="Ablation label, e.g. G0_baseline")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_run.add_argument("--qps", type=float, default=3.0)
    p_run.add_argument("--max-requests", type=int, default=0, help="0 = run all requests in workload")
    p_run.add_argument("--slo-ttft-ms", type=float, default=1500.0)
    p_run.add_argument("--slo-tpot-ms", type=float, default=80.0)
    p_run.add_argument("--request-timeout", type=float, default=180.0)
    p_run.add_argument("--skip-sanity", action="store_true")
    p_run.add_argument("--output", required=True)

    p_plot = sub.add_parser("plot", help="Print Markdown table and render 4-panel ablation figure")
    p_plot.add_argument("result_files", nargs="+")
    p_plot.add_argument("--out-fig", default="results/ablation_results.png")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "generate":
        generate_workload(args)
    elif args.cmd == "run":
        asyncio.run(run_benchmark_async(args))
    elif args.cmd == "plot":
        plot_results(args)


if __name__ == "__main__":
    main()
