#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CUDA-Graph Microbenchmark & SM86 Ablation Suite for Triton Single-Pass
(Add +) (Gemma)RMSNorm + Per-Token Dynamic INT8 Quantization.

Runs ALL latency measurements inside CUDA Graph replay to avoid eager Python
dispatch distortion, and clearly distinguishes:
- Logical Effective Bandwidth (based on unique logical global memory traffic)
- Actual GDDR6X DRAM Bandwidth & L2 Hit Rate (via Nsight Compute `ncu`)

Usage:
    # Full benchmark + SM86 warp/eviction ablation + precision audit + 4-panel plot
    CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_triton_rms_norm_int8.py \
        --out-dir results/triton_int8_norm

    # Single-kernel mode for Nsight Compute (`ncu`) hardware counter capture
    CUDA_VISIBLE_DEVICES=0 ncu \
        --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
        python benchmarks/bench_triton_rms_norm_int8.py --profile-only --profile-mode triton_strict
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import torch

import vllm.ir.ops
from vllm import _custom_ops as ops
from vllm.kernels.triton.fused_rms_norm_int8_quant import (
    triton_fused_rms_norm_int8_quant,
)

# RTX 3090 peak theoretical GDDR6X bandwidth (GB/s)
RTX3090_PEAK_BW_GBS = 936.0


def benchmark_cuda_graph_us(
    fn: Callable[[], None],
    warmup_iters: int = 20,
    graph_replays: int = 50,
    measure_runs: int = 20,
) -> float:
    """Measure average per-call GPU kernel latency (us) via CUDA Graph replay."""
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(graph_replays):
            fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(measure_runs):
        g.replay()
    end.record()
    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    return (total_ms * 1000.0) / (measure_runs * graph_replays)


def logical_effective_bw_gbs(
    num_tokens: int, hidden_size: int, latency_us: float
) -> float:
    """Logical Effective Bandwidth for Add + Norm + INT8 (BF16 in/res/w, INT8 out):
    Unique logical global bytes touched across the batch:
    M*H*(2 read x + 2 read res + 2 write res + 1 write q) + H*2 (weight) + M*4 (scale).
    Note: L2 cache hits at small M can make logical effective BW exceed 936 GB/s;
    use Nsight Compute `dram__throughput` for physical GDDR6X DRAM utilization.
    """
    total_bytes = num_tokens * hidden_size * 7 + hidden_size * 2 + num_tokens * 4
    return (total_bytes / (latency_us * 1e-6)) / 1e9


def run_precision_audit(
    hidden_size: int = 4096, num_tokens: int = 256
) -> list[dict[str, Any]]:
    torch.manual_seed(42)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    rows: list[dict[str, Any]] = []

    for is_gemma in (False, True):
        w = (
            torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
            if is_gemma
            else torch.ones(hidden_size, device="cuda", dtype=torch.bfloat16)
            + torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
        )
        if is_gemma:
            w_ref = w.float() + 1.0
            y_ref, _ = vllm.ir.ops.fused_add_rms_norm(
                x.clone(), res.clone(), w_ref, 1e-6
            )
        else:
            y_ref = x.clone()
            res_ref = res.clone()
            torch.ops._C.fused_add_rms_norm(y_ref, res_ref, w, 1e-6)
        q_ref, s_ref, _ = ops.scaled_int8_quant(
            y_ref.contiguous(), None, None, symmetric=True
        )
        deq_ref = q_ref.float() * s_ref

        for fast_mode in (False, True):
            q = torch.empty_like(x, dtype=torch.int8)
            s = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)
            r = res.clone()
            triton_fused_rms_norm_int8_quant(
                q,
                s,
                x,
                w,
                1e-6,
                residual=r,
                is_gemma=is_gemma,
                fast_algebraic=fast_mode,
            )
            deq = q.float() * s
            code_match = (q == q_ref).float().mean().item() * 100.0
            max_code_diff = int((q.int() - q_ref.int()).abs().max().item())
            max_abs_err = (deq - deq_ref).abs().max().item()
            rel_l2 = (
                torch.linalg.norm(deq - deq_ref)
                / (torch.linalg.norm(deq_ref) + 1e-12)
            ).item()
            cos_sim = torch.nn.functional.cosine_similarity(
                deq.flatten(), deq_ref.flatten(), dim=0
            ).item()
            scale_rel = ((s - s_ref).abs() / (s_ref.abs() + 1e-12)).max().item()
            rows.append(
                {
                    "variant": f"{'Gemma' if is_gemma else 'Std'}_{'FastTuple' if fast_mode else 'Strict'}",
                    "int8_code_match_pct": round(code_match, 3),
                    "max_code_diff": max_code_diff,
                    "deq_max_abs_err": round(max_abs_err, 6),
                    "deq_rel_l2": round(rel_l2, 6),
                    "deq_cos_sim": round(cos_sim, 7),
                    "scale_max_rel_err": round(scale_rel, 6),
                }
            )
    return rows


def run_main_sweep(
    hidden_sizes: list[int], token_counts: list[int]
) -> dict[str, list[dict[str, Any]]]:
    all_results: dict[str, list[dict[str, Any]]] = {}

    for H in hidden_sizes:
        rows: list[dict[str, Any]] = []
        w_bf16 = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.1
        w_std = torch.ones(H, device="cuda", dtype=torch.bfloat16) + w_bf16

        # 真正的 TorchInductor 融合 GemmaAddRMSNorm 强基线（纯 PyTorch 数学表达 +
        # dynamic=True，与 vLLM VllmIRLoweringPass 展开后的 Inductor 编译路径一致）
        @torch.compile(fullgraph=True, dynamic=True)
        def _inductor_gemma_add_norm(
            inp: torch.Tensor, res_in: torch.Tensor, wt: torch.Tensor
        ):
            orig_dtype = inp.dtype
            h = inp.float() + res_in.float()
            res_out = h.to(orig_dtype)
            var = h.pow(2).mean(dim=-1, keepdim=True)
            y = (h * torch.rsqrt(var + 1e-6) * (wt.float() + 1.0)).to(orig_dtype)
            return y, res_out

        for M in token_counts:
            x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
            res = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
            q_out = torch.empty((M, H), device="cuda", dtype=torch.int8)
            s_out = torch.empty((M, 1), device="cuda", dtype=torch.float32)

            # 1. Baseline A: Unfused C++ AddRMSNorm + C++ dynamic_scaled_int8_quant
            x_a, r_a = x.clone(), res.clone()

            def _run_unfused_cpp_std():
                torch.ops._C.fused_add_rms_norm(x_a, r_a, w_std, 1e-6)
                torch.ops._C.dynamic_scaled_int8_quant(q_out, x_a, s_out, None)

            t_unfused_cpp = benchmark_cuda_graph_us(_run_unfused_cpp_std)

            # 2. Baseline B: TorchInductor GemmaAddRMSNorm + C++ dynamic_scaled_int8_quant
            x_b, r_b = x.clone(), res.clone()

            def _run_inductor_gemma():
                y_b, _ = _inductor_gemma_add_norm(x_b, r_b, w_bf16)
                torch.ops._C.dynamic_scaled_int8_quant(q_out, y_b, s_out, None)

            t_inductor_gemma = benchmark_cuda_graph_us(_run_inductor_gemma)

            # 3. Ours (Strict Mode, preserves BF16 rounding boundary, Gemma semantics)
            r_c = res.clone()

            def _run_triton_strict():
                triton_fused_rms_norm_int8_quant(
                    q_out,
                    s_out,
                    x,
                    w_bf16,
                    1e-6,
                    residual=r_c,
                    is_gemma=True,
                    fast_algebraic=False,
                )

            t_strict = benchmark_cuda_graph_us(_run_triton_strict)

            # 4. Ours (Fast Algebraic + Joint Tuple Reduction Mode)
            r_d = res.clone()

            def _run_triton_fast():
                triton_fused_rms_norm_int8_quant(
                    q_out,
                    s_out,
                    x,
                    w_bf16,
                    1e-6,
                    residual=r_d,
                    is_gemma=True,
                    fast_algebraic=True,
                )

            t_fast = benchmark_cuda_graph_us(_run_triton_fast)

            rows.append(
                {
                    "H": H,
                    "M": M,
                    "unfused_cpp_std_us": round(t_unfused_cpp, 3),
                    "inductor_gemma_us": round(t_inductor_gemma, 3),
                    "triton_strict_us": round(t_strict, 3),
                    "triton_fast_us": round(t_fast, 3),
                    "speedup_strict_vs_cpp": round(t_unfused_cpp / t_strict, 3),
                    "speedup_strict_vs_inductor": round(
                        t_inductor_gemma / t_strict, 3
                    ),
                    "speedup_fast_vs_cpp": round(t_unfused_cpp / t_fast, 3),
                    "speedup_fast_vs_inductor": round(
                        t_inductor_gemma / t_fast, 3
                    ),
                    "eff_bw_strict_gbs": round(
                        logical_effective_bw_gbs(M, H, t_strict), 1
                    ),
                    "eff_bw_fast_gbs": round(
                        logical_effective_bw_gbs(M, H, t_fast), 1
                    ),
                }
            )
        all_results[str(H)] = rows
    return all_results


def run_sm86_ablations(hidden_size: int = 4096) -> dict[str, Any]:
    w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1

    warp_rows: list[dict[str, Any]] = []
    for M in [1, 16, 128, 1024, 4096]:
        x = torch.randn(M, hidden_size, device="cuda", dtype=torch.bfloat16)
        res = torch.randn(M, hidden_size, device="cuda", dtype=torch.bfloat16)
        q_out = torch.empty((M, hidden_size), device="cuda", dtype=torch.int8)
        s_out = torch.empty((M, 1), device="cuda", dtype=torch.float32)
        entry: dict[str, Any] = {"M": M}
        for nw in [1, 2, 4, 8, 16]:
            r_buf = res.clone()
            t_us = benchmark_cuda_graph_us(
                lambda nw=nw, r_buf=r_buf: triton_fused_rms_norm_int8_quant(
                    q_out,
                    s_out,
                    x,
                    w,
                    1e-6,
                    residual=r_buf,
                    is_gemma=True,
                    fast_algebraic=False,
                    num_warps=nw,
                )
            )
            entry[f"warps_{nw}_us"] = round(t_us, 3)
        warp_rows.append(entry)

    evict_rows: list[dict[str, Any]] = []
    policies = [
        ("default", False, False),
        ("w_evict_last", False, True),
        ("act_evict_first", True, False),
        ("combined", True, True),
    ]
    for M in [16, 128, 1024, 4096]:
        x = torch.randn(M, hidden_size, device="cuda", dtype=torch.bfloat16)
        res = torch.randn(M, hidden_size, device="cuda", dtype=torch.bfloat16)
        q_out = torch.empty((M, hidden_size), device="cuda", dtype=torch.int8)
        s_out = torch.empty((M, 1), device="cuda", dtype=torch.float32)
        entry = {"M": M}
        for name, act_ev, w_ev in policies:
            r_buf = res.clone()
            t_us = benchmark_cuda_graph_us(
                lambda act_ev=act_ev, w_ev=w_ev, r_buf=r_buf: triton_fused_rms_norm_int8_quant(
                    q_out,
                    s_out,
                    x,
                    w,
                    1e-6,
                    residual=r_buf,
                    is_gemma=True,
                    fast_algebraic=False,
                    act_evict_first=act_ev,
                    w_evict_last=w_ev,
                )
            )
            entry[f"{name}_us"] = round(t_us, 3)
        evict_rows.append(entry)

    return {"warp_sweep": warp_rows, "eviction_ablation": evict_rows}


def plot_ablation_figure(
    main_sweep: dict[str, list[dict[str, Any]]],
    ablations: dict[str, Any],
    out_fig: Path,
    focus_h: str = "4096",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = main_sweep.get(focus_h) or next(iter(main_sweep.values()))
    ms = [r["M"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.suptitle(
        f"RTX 3090 (SM86) CUDA-Graph Benchmark: Add + (Gemma)RMSNorm + Dynamic INT8 (H={rows[0]['H']})",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(
        ms, [r["unfused_cpp_std_us"] for r in rows], "o-", label="Unfused C++ StdNorm+INT8"
    )
    ax.plot(
        ms, [r["inductor_gemma_us"] for r in rows], "s-", label="Inductor GemmaNorm+INT8"
    )
    ax.plot(ms, [r["triton_strict_us"] for r in rows], "^-", label="Triton Fused (Strict)")
    ax.plot(
        ms, [r["triton_fast_us"] for r in rows], "d--", label="Triton Fused (Fast TupleRed)"
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("CUDA-Graph Replay Latency (us) ↓")
    ax.set_xlabel("Num Tokens (M)")
    ax.set_ylabel("Latency (us)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[0, 1]
    ax.plot(ms, [r["speedup_strict_vs_cpp"] for r in rows], "^-", label="Strict vs Unfused C++")
    ax.plot(
        ms,
        [r["speedup_strict_vs_inductor"] for r in rows],
        "s-",
        label="Strict vs Inductor Gemma",
    )
    ax.plot(
        ms,
        [r["speedup_fast_vs_cpp"] for r in rows],
        "d--",
        label="Fast TupleRed vs Unfused C++",
    )
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_title("Speedup vs Baselines (x) ↑")
    ax.set_xlabel("Num Tokens (M)")
    ax.set_ylabel("Speedup (x)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[1, 0]
    ax.plot(ms, [r["eff_bw_strict_gbs"] for r in rows], "^-", label="Triton Strict (Logical BW)")
    ax.plot(
        ms,
        [r["eff_bw_fast_gbs"] for r in rows],
        "d--",
        label="Triton Fast TupleRed (Logical BW)",
    )
    ax.axhline(
        RTX3090_PEAK_BW_GBS,
        color="red",
        linestyle="--",
        alpha=0.6,
        label="RTX 3090 GDDR6X Peak (936 GB/s)",
    )
    ax.set_xscale("log", base=2)
    ax.set_title("Logical Effective Bandwidth (GB/s)")
    ax.set_xlabel("Num Tokens (M)")
    ax.set_ylabel("Effective BW (GB/s)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[1, 1]
    warp_rows = ablations["warp_sweep"]
    warp_ms = [r["M"] for r in warp_rows]
    for nw in [1, 2, 4, 8, 16]:
        ax.plot(warp_ms, [r[f"warps_{nw}_us"] for r in warp_rows], "o-", label=f"num_warps={nw}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("SM86 Warp Layout Ablation (H=4096) ↓")
    ax.set_xlabel("Num Tokens (M)")
    ax.set_ylabel("Latency (us)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig)
    print(f"[OK] Saved figure -> {out_fig}")


def run_profile_only(mode: str, num_tokens: int, hidden_size: int) -> None:
    """Minimal loop for clean Nsight Compute (`ncu`) profiling."""
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
    q = torch.empty((num_tokens, hidden_size), device="cuda", dtype=torch.int8)
    s = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)

    for _ in range(3):
        if mode == "triton_strict":
            triton_fused_rms_norm_int8_quant(
                q, s, x, w, 1e-6, residual=res, is_gemma=True, fast_algebraic=False
            )
        elif mode == "triton_fast":
            triton_fused_rms_norm_int8_quant(
                q, s, x, w, 1e-6, residual=res, is_gemma=True, fast_algebraic=True
            )
        elif mode == "unfused_cpp":
            torch.ops._C.fused_add_rms_norm(x, res, w, 1e-6)
            torch.ops._C.dynamic_scaled_int8_quant(q, x, s, None)
        else:
            raise ValueError(f"Unknown --profile-mode: {mode}")
    torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RTX 3090 Triton Add+RMSNorm+INT8 Benchmark"
    )
    parser.add_argument("--out-dir", default="results/triton_int8_norm")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[2048, 4096, 5120])
    parser.add_argument(
        "--token-counts",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    )
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument(
        "--profile-mode",
        choices=["triton_strict", "triton_fast", "unfused_cpp"],
        default="triton_strict",
    )
    parser.add_argument("--profile-tokens", type=int, default=1024)
    parser.add_argument("--profile-hidden", type=int, default=4096)
    args = parser.parse_args()

    if args.profile_only:
        run_profile_only(args.profile_mode, args.profile_tokens, args.profile_hidden)
        return

    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    precision = run_precision_audit(hidden_size=4096, num_tokens=256)
    main_sweep = run_main_sweep(args.hidden_sizes, args.token_counts)
    ablations = run_sm86_ablations(hidden_size=4096)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "precision_audit": precision,
                "main_sweep": main_sweep,
                "ablations": ablations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n### 1. Precision Audit (M=256, H=4096, BF16 -> INT8)\n")
    print(
        "| Variant | INT8 Code Match (%) | Max Code Diff | Dequant Max Abs Err | Rel L2 Err | Cosine Sim | Scale Max Rel Err |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in precision:
        print(
            f"| {r['variant']} | {r['int8_code_match_pct']:.3f}% | {r['max_code_diff']} | "
            f"{r['deq_max_abs_err']:.6f} | {r['deq_rel_l2']:.6f} | {r['deq_cos_sim']:.7f} | {r['scale_max_rel_err']:.6f} |"
        )

    print("\n### 2. CUDA-Graph Replay Benchmark (H=4096)\n")
    print(
        "| M | Unfused C++ (us) | Inductor Gemma (us) | Triton Strict (us) | Triton Fast Tuple (us) | Strict vs C++ | Strict vs Inductor | Logical BW Strict (GB/s) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in main_sweep.get("4096", next(iter(main_sweep.values()))):
        print(
            f"| {r['M']} | {r['unfused_cpp_std_us']:.2f} | {r['inductor_gemma_us']:.2f} | "
            f"{r['triton_strict_us']:.2f} | {r['triton_fast_us']:.2f} | "
            f"{r['speedup_strict_vs_cpp']:.2f}x | {r['speedup_strict_vs_inductor']:.2f}x | {r['eff_bw_strict_gbs']:.1f} |"
        )

    print("\n### 3. SM86 Cache Eviction Policy Ablation (H=4096, us)\n")
    print("| M | Default | Weight evict_last | Act evict_first | Combined |")
    print("| --- | --- | --- | --- | --- |")
    for r in ablations["eviction_ablation"]:
        print(
            f"| {r['M']} | {r['default_us']:.2f} | {r['w_evict_last_us']:.2f} | "
            f"{r['act_evict_first_us']:.2f} | {r['combined_us']:.2f} |"
        )

    print("\n### 4. SM86 Warp Layout Sweep (H=4096, us)\n")
    print("| M | warps=1 | warps=2 | warps=4 | warps=8 | warps=16 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in ablations["warp_sweep"]:
        print(
            f"| {r['M']} | {r['warps_1_us']:.2f} | {r['warps_2_us']:.2f} | "
            f"{r['warps_4_us']:.2f} | {r['warps_8_us']:.2f} | {r['warps_16_us']:.2f} |"
        )

    try:
        plot_ablation_figure(
            main_sweep, ablations, out_dir / "triton_int8_norm_ablation.png"
        )
    except Exception as exc:
        print(f"[WARN] Skipping plot generation: {exc}")


if __name__ == "__main__":
    main()
