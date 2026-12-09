# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Triton single-pass (Add +) (Gemma)RMSNorm + Per-Token Dynamic
INT8 Quantization kernels and the vLLM FX Pattern Rewrite integration.
"""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "CUDA is required for Triton INT8 RMSNorm fusion tests",
        allow_module_level=True,
    )

import vllm.ir.ops
from vllm import _custom_ops as ops
from vllm.kernels.triton.fused_rms_norm_int8_quant import (
    triton_fused_rms_norm_int8_quant,
)


def _ref_unfused_norm_int8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    is_gemma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if is_gemma:
        # GemmaRMSNorm 在 FP32 下计算 (1 + w)，走 vllm.ir.ops 语义
        w = weight.float() + 1.0
        if residual is not None:
            y, res_out = vllm.ir.ops.fused_add_rms_norm(
                x.clone(), residual.clone(), w, eps
            )
        else:
            y = vllm.ir.ops.rms_norm(x.clone(), w, eps)
            res_out = None
    else:
        # 标准 RMSNorm 直接对齐 vLLM GPU 真实执行的 CUDA C++ 算子，
        # 避免独立 pytest 未初始化 IR 调度优先级时回退到双次 BF16 截断的 PyTorch Native 实现
        if residual is not None:
            y = x.clone()
            res_out = residual.clone()
            torch.ops._C.fused_add_rms_norm(y, res_out, weight, eps)
        else:
            y = torch.empty_like(x)
            torch.ops._C.rms_norm(y, x, weight, eps)
            res_out = None
    q, scale, _ = ops.scaled_int8_quant(y.contiguous(), None, None, symmetric=True)
    return q, scale, res_out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
@pytest.mark.parametrize("hidden_size", [2048, 4096])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("is_gemma", [False, True])
def test_strict_mode_matches_unfused_reference(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_size: int,
    has_residual: bool,
    is_gemma: bool,
):
    torch.manual_seed(42)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
    residual = (
        torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
        if has_residual
        else None
    )
    weight = (
        torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1
        if is_gemma
        else torch.ones(hidden_size, device="cuda", dtype=dtype)
        + torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1
    )
    eps = 1e-6

    ref_q, ref_scale, ref_res = _ref_unfused_norm_int8(
        x, weight, eps, residual=residual, is_gemma=is_gemma
    )

    out_q = torch.empty_like(x, dtype=torch.int8)
    out_scale = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)
    out_res = residual.clone() if residual is not None else None

    triton_fused_rms_norm_int8_quant(
        result=out_q,
        scale=out_scale,
        input=x,
        weight=weight,
        epsilon=eps,
        residual=out_res,
        is_gemma=is_gemma,
        fast_algebraic=False,
    )

    if has_residual:
        assert out_res is not None and ref_res is not None
        torch.testing.assert_close(out_res, ref_res, atol=1e-2, rtol=1e-2)

    # Strict mode preserves the BF16/FP16 rounding boundary -> high INT8 code match.
    code_match_rate = (out_q == ref_q).float().mean().item()
    max_code_diff = (out_q.int() - ref_q.int()).abs().max().item()
    assert code_match_rate >= 0.98, f"code_match_rate={code_match_rate:.4f}"
    assert max_code_diff <= 1, f"max_code_diff={max_code_diff}"

    ref_deq = ref_q.float() * ref_scale
    out_deq = out_q.float() * out_scale
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_deq.flatten(), out_deq.flatten(), dim=0
    ).item()
    assert cos_sim > 0.9999, f"cos_sim={cos_sim:.6f}"


@pytest.mark.parametrize("is_gemma", [False, True])
def test_fast_algebraic_tuple_reduction_accuracy_and_zero_row(is_gemma: bool):
    torch.manual_seed(7)
    num_tokens, hidden_size = 32, 4096
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    # Include an explicit all-zero token to verify zero-division safety.
    x[0].zero_()
    res[0].zero_()
    w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1

    ref_q, ref_scale, ref_res = _ref_unfused_norm_int8(
        x, w, 1e-6, residual=res, is_gemma=is_gemma
    )

    out_q = torch.empty_like(x, dtype=torch.int8)
    out_scale = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)
    out_res = res.clone()
    triton_fused_rms_norm_int8_quant(
        result=out_q,
        scale=out_scale,
        input=x,
        weight=w,
        epsilon=1e-6,
        residual=out_res,
        is_gemma=is_gemma,
        fast_algebraic=True,
    )

    assert torch.all(out_q[0] == 0)
    assert out_scale[0].item() == 0.0
    assert not torch.isnan(out_scale).any()
    torch.testing.assert_close(out_res, ref_res, atol=1e-2, rtol=1e-2)

    ref_deq = ref_q[1:].float() * ref_scale[1:]
    out_deq = out_q[1:].float() * out_scale[1:]
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_deq.flatten(), out_deq.flatten(), dim=0
    ).item()
    assert cos_sim > 0.999, f"fast mode cos_sim={cos_sim:.6f}"


def test_eviction_policy_ablation_bit_identical():
    torch.manual_seed(123)
    x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4096, device="cuda", dtype=torch.bfloat16) * 0.1

    results = []
    for act_ev, w_ev in [(False, False), (True, False), (False, True), (True, True)]:
        q = torch.empty_like(x, dtype=torch.int8)
        s = torch.empty((64, 1), device="cuda", dtype=torch.float32)
        r = res.clone()
        triton_fused_rms_norm_int8_quant(
            q,
            s,
            x,
            w,
            1e-6,
            residual=r,
            is_gemma=True,
            act_evict_first=act_ev,
            w_evict_last=w_ev,
        )
        results.append((q, s, r))

    base_q, base_s, base_r = results[0]
    for q, s, r in results[1:]:
        assert torch.equal(q, base_q)
        assert torch.equal(s, base_s)
        assert torch.equal(r, base_r)


def test_custom_op_cuda_graph_capture_and_replay():
    torch.manual_seed(99)
    num_tokens, hidden_size = 16, 4096
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    res_init = torch.randn(
        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
    )
    w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1

    res_buf = res_init.clone()
    q_buf = torch.empty_like(x, dtype=torch.int8)
    s_buf = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)

    # Warmup Triton JIT compilation before capture.
    torch.ops.vllm.triton_fused_add_rms_norm_dynamic_int8_quant(
        q_buf, s_buf, x, res_buf, w, 1e-6, True
    )
    torch.cuda.synchronize()

    # Capture into CUDA Graph.
    res_buf.copy_(res_init)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.vllm.triton_fused_add_rms_norm_dynamic_int8_quant(
            q_buf, s_buf, x, res_buf, w, 1e-6, True
        )

    # Reset buffer and replay.
    res_buf.copy_(res_init)
    q_buf.zero_()
    s_buf.zero_()
    g.replay()
    torch.cuda.synchronize()

    ref_q, ref_scale, ref_res = _ref_unfused_norm_int8(
        x, w, 1e-6, residual=res_init, is_gemma=True
    )
    assert (q_buf == ref_q).float().mean().item() >= 0.98
    torch.testing.assert_close(res_buf, ref_res, atol=1e-2, rtol=1e-2)
