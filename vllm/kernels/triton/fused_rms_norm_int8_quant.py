# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-Pass Triton 融合算子：将 Residual Add + (Gemma)RMSNorm +
Per-Token Dynamic Symmetric INT8 量化合三为一。

核心设计要点（面向 Ampere SM86 / RTX 3090 GDDR6X 与 W8A8 INT8 推理）：
1. 双语义与混合精度兼容：同时支持标准 RMSNorm（`x * w`）与 GemmaRMSNorm
   （FP32 下计算 `x * (1 + w)`），支持 BF16/FP16 激活搭配 BF16/FP16/FP32 权重。
2. Single-Pass 寄存器驻留：在片上寄存器内一口气完成残差相加、归一化与动态量化，
   消除中间 BF16/FP16 归一化激活的全局显存物化，理论逻辑访存量降低约 27%～31%
   （带残差路径从 13 B/elem 降至 9 B/elem）。
3. 双数值模式（便于精度-延迟权衡消融实验）：
   - Strict 模式（`fast_algebraic=False`）：显式保留量化前的 BF16/FP16 舍入边界，
     与原生拆分执行 `AddRMSNorm -> dynamic_scaled_int8_quant` 的数值语义几乎逐位一致。
   - Fast 代数约分模式（`fast_algebraic=True`）：利用同行正标量 RMS 系数 `a` 可约去的性质，
     将原本串行的两次归约重构为单次 Triton Tuple Reduction 联合归约
     `(sum(r^2), max(|r * w_eff|))`。
4. 硬件消融与图编译支持：暴露 `num_warps` 和 `eviction_policy` 消融接口；通过
   `direct_register_custom_op`（含 `mutates_args` 与 `fake_impl`）注册为标准算子，
   完整兼容 TorchInductor FX 图改写与 CUDA Graph 捕获回放。
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _combine_sum_sq_and_absmax(sum_a, max_a, sum_b, max_b):
    """Tuple Reduction 联合归约合并器：同时合并平方和（加法）与绝对值最大值（取 max）。"""
    return sum_a + sum_b, tl.maximum(max_a, max_b)


@triton.jit
def _fused_rms_norm_int8_quant_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    q_out_ptr,
    scale_out_ptr,
    x_stride: tl.int64,
    res_stride: tl.int64,
    q_stride: tl.int64,
    H: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    IS_GEMMA: tl.constexpr,
    FAST_ALGEBRAIC: tl.constexpr,
    ACT_EVICT: tl.constexpr,
    W_EVICT: tl.constexpr,
):
    # 每个 Thread Block (CTA) 负责处理 1 个 token 行；行索引强转 int64 防止大 Batch 地址溢出
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H

    # 1. 加载输入激活 x（越界通道补 0.0，既不影响平方和也不影响非负 absmax）
    if ACT_EVICT == 1:
        x_raw = tl.load(
            x_ptr + row * x_stride + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
    else:
        x_raw = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0)

    x_fp32 = x_raw.to(tl.float32)#输入的x

    # 2. 若带残差分支：在 FP32 下完成残差相加，原地写回更新后的 residual，同时将 h 留在寄存器中
    if HAS_RESIDUAL:
        if ACT_EVICT == 1:
            r_raw = tl.load(
                res_ptr + row * res_stride + offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            r_raw = tl.load(res_ptr + row * res_stride + offs, mask=mask, other=0.0)#残差
        h = x_fp32 + r_raw.to(tl.float32)#h_i=x_i+residual_i
        # 按原激活精度写回更新后的残差，不写中间归一化结果到显存
        h_out = h.to(res_ptr.dtype.element_ty)
        # 按原激活精度写回更新后的残差，不写中间归一化结果到显存
        tl.store(
            res_ptr + row * res_stride + offs,
            h_out,
            mask=mask,
        )
        if not FAST_ALGEBRAIC and not IS_GEMMA:
            # Strict + 标准 RMSNorm：对齐 csrc/layernorm_kernels.cu:138-155
            # （原生 C++ 算子以原精度回读更新后的 residual 再计算方差与归一化，零额外显存开销）
            h = h_out.to(tl.float32)
    else:
        h = x_fp32

    # 3. 加载 1D 归一化权重（所有 token 行共享只读，消融实验可测试 evict_last 缓存提示）
    if W_EVICT == 1:
        w_raw = tl.load(
            w_ptr + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
    else:
        w_raw = tl.load(w_ptr + offs, mask=mask, other=0.0)

    # GemmaRMSNorm 语义：在 FP32 中计算 (1 + w)，避免 BF16 截断 0 附近的微小权重
    w_eff = w_raw.to(tl.float32) + 1.0 if IS_GEMMA else w_raw.to(tl.float32)

    # 4. 归一化 + Per-Token 动态对称 INT8 量化（双模式编译期裁剪，零运行时分支开销）
    if FAST_ALGEBRAIC:
        # Fast 代数约分 + 联合归约模式：
        # y_i = rrms * (h_i * w_eff_i)。同一行内 rrms > 0 为公共正标量，
        # 因此 absmax(y) = rrms * absmax(h * w_eff)，计算量化整数 q_i 时 rrms 自动约掉：
        # q_i = rint(y_i * (127 / absmax(y))) = rint(h_w_i * (127 / absmax(h_w)))。
        # 仅在最终输出 scale 时乘回 rrms，从而将两次串行归约合并为 1 次 Tuple Reduction。
        h_w = h * w_eff
        sum_sq, w_absmax = tl.reduce(
            (h * h, tl.abs(h_w)),
            axis=0,
            combine_fn=_combine_sum_sq_and_absmax,
        )
        rrms = tl.rsqrt(sum_sq / H + eps)
        scale = (w_absmax * rrms) / 127.0
        # 全零行保护：w_absmax == 0 时 inv_wmax 置 0，防止除零产生 NaN
        inv_wmax = tl.where(w_absmax == 0.0, 0.0, 127.0 / w_absmax)
        q_fp32 = tl.extra.cuda.libdevice.rint(h_w * inv_wmax)
    else:
        # Strict 严格对齐模式：完全复现原生 `AddRMSNorm -> BF16/FP16 -> dynamic_scaled_int8_quant`
        mean_sq = tl.sum(h * h, axis=0) / H
        rrms = tl.rsqrt(mean_sq + eps)
        y = (h * rrms) * w_eff
        # 显式保留量化前的 BF16/FP16 舍入边界，保证 INT8 编码与原生路径高度一致
        y_q_in = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        absmax = tl.max(tl.abs(y_q_in), axis=0)
        scale = absmax / 127.0
        # 全零行保护，与 csrc/quantization/w8a8/int8/scaled_quant.cu 语义完全一致
        inv_s = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
        q_fp32 = tl.extra.cuda.libdevice.rint(y_q_in * inv_s)

    # 5. 饱和截断至有符号 int8 [-128, 127]（对齐 CUDA PTX 指令 `cvt.rni.sat.s8.f32`）并写出结果与 scale
    q_i8 = tl.clamp(q_fp32, -128.0, 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * q_stride + offs, q_i8, mask=mask)
    tl.store(scale_out_ptr + row, scale)


def select_sm86_num_warps(hidden_size: int) -> int:
    """面向 Ampere SM86 (RTX 3090) 的默认 Warp 数启发式配置。"""
    if hidden_size <= 1024:
        return 4
    if hidden_size <= 4096:
        return 8
    return 16


def triton_fused_rms_norm_int8_quant(
    result: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor | None = None,
    is_gemma: bool = False,
    fast_algebraic: bool = False,
    act_evict_first: bool = False,
    w_evict_last: bool = False,
    num_warps: int | None = None,
) -> None:
    """启动 Single-Pass Triton (Add +) (Gemma)RMSNorm + 动态 INT8 量化算子。

    原地修改 `result`（int8）、`scale`（fp32，形状 `[M, 1]` 或 `[M]`）以及
    `residual`（当传入残差张量时）。
    """
    orig_shape = input.shape
    hidden_size = orig_shape[-1]
    num_tokens = input.numel() // hidden_size
    if num_tokens == 0:
        return

    x_2d = input.reshape(num_tokens, hidden_size)
    # 对原地写入的输出张量强制使用 `view`，若误传入非连续内存则直接报错，
    # 避免 `reshape` 静默生成临时副本导致原张量未被更新
    q_2d = result.view(num_tokens, hidden_size)
    scale_1d = scale.view(num_tokens)

    has_residual = residual is not None
    res_2d = residual.view(num_tokens, hidden_size) if has_residual else x_2d

    block_size = triton.next_power_of_2(hidden_size)
    warps = select_sm86_num_warps(hidden_size) if num_warps is None else num_warps

    # 1 个 CTA 处理 1 个 token，Grid 维度为 (num_tokens,)
    _fused_rms_norm_int8_quant_kernel[(num_tokens,)](
        x_2d,
        res_2d,
        weight,
        q_2d,
        scale_1d,
        x_2d.stride(0),
        res_2d.stride(0),
        q_2d.stride(0),
        H=hidden_size,
        eps=epsilon,
        BLOCK_SIZE=block_size,
        HAS_RESIDUAL=has_residual,
        IS_GEMMA=is_gemma,
        FAST_ALGEBRAIC=fast_algebraic,
        ACT_EVICT=1 if act_evict_first else 0,
        W_EVICT=1 if w_evict_last else 0,
        num_warps=warps,
    )


# ---------------------------------------------------------------------------
# CustomOp 注册（供 TorchInductor FX 图改写 Pass 与 CUDA Graph 捕获使用）
# ---------------------------------------------------------------------------


def _use_fast_algebraic_mode() -> bool:
    """通过环境变量一键切换 Strict（0）与 Fast 代数约分联合归约（1）模式。"""
    return os.getenv("VLLM_TRITON_INT8_NORM_FAST_MODE", "0") == "1"


def _triton_rms_norm_dynamic_int8_quant_impl(
    result: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    is_gemma: bool = False,
) -> None:
    """无残差版本（二合一：Norm + INT8 Quant）CustomOp 实际执行入口。"""
    triton_fused_rms_norm_int8_quant(
        result=result,
        scale=scale,
        input=input,
        weight=weight,
        epsilon=epsilon,
        residual=None,
        is_gemma=is_gemma,
        fast_algebraic=_use_fast_algebraic_mode(),
    )


def _triton_rms_norm_dynamic_int8_quant_fake(
    result: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    is_gemma: bool = False,
) -> None:
    """FakeTensor 符号追踪占位函数（输出全部原地修改，返回值恒为 None）。"""
    return None


def _triton_fused_add_rms_norm_dynamic_int8_quant_impl(
    result: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    is_gemma: bool = False,
) -> None:
    """带残差版本（三合一：Add + Norm + INT8 Quant）CustomOp 实际执行入口。"""
    triton_fused_rms_norm_int8_quant(
        result=result,
        scale=scale,
        input=input,
        weight=weight,
        epsilon=epsilon,
        residual=residual,
        is_gemma=is_gemma,
        fast_algebraic=_use_fast_algebraic_mode(),
    )


def _triton_fused_add_rms_norm_dynamic_int8_quant_fake(
    result: torch.Tensor,
    scale: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    is_gemma: bool = False,
) -> None:
    """FakeTensor 符号追踪占位函数（输出全部原地修改，返回值恒为 None）。"""
    return None


# 注册无残差二合一算子：显式声明 mutates_args 防止编译器 Functionalization / DCE 误删
direct_register_custom_op(
    op_name="triton_rms_norm_dynamic_int8_quant",
    op_func=_triton_rms_norm_dynamic_int8_quant_impl,
    mutates_args=["result", "scale"],
    fake_impl=_triton_rms_norm_dynamic_int8_quant_fake,
)

# 注册带残差三合一算子：显式声明原地修改 result、scale、residual 三个张量
direct_register_custom_op(
    op_name="triton_fused_add_rms_norm_dynamic_int8_quant",
    op_func=_triton_fused_add_rms_norm_dynamic_int8_quant_impl,
    mutates_args=["result", "scale", "residual"],
    fake_impl=_triton_fused_add_rms_norm_dynamic_int8_quant_fake,
)
