# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fused Triton FP8 inference kernels for separator transformer blocks.

Designed for Blackwell/Hopper GPUs with native float8_e4m3fn tensor cores.
Uses per-row dynamic scaling for norms/gates/QKV and per-1x128-block dynamic
scaling directly in registers for the FFN expansion so intermediate 4x-width
activations never materialize in bfloat16 DRAM.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from stem_fission import separator as sep_mod


@triton.jit
def _flash_attn_bias_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    b_ptr,
    o_ptr,
    H,
    Q_LEN,
    K_LEN,
    stride_qb,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vk,
    stride_vd,
    stride_bh,
    stride_bq,
    stride_bk,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_od,
    sm_scale,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < Q_LEN
    mask_d = offs_d < D

    q_ptrs = q_ptr + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qq + offs_d[None, :] * stride_qd
    if EVEN_D:
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    qk_scale = sm_scale * 1.4426950408889634
    q = (q.to(tl.float32) * qk_scale).to(q.dtype)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    b_base = b_ptr + pid_h * stride_bh
    k_base = k_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_h * stride_vh

    for start_n in range(0, K_LEN, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < K_LEN

        if EVEN_D:
            k = tl.load(
                k_base + offs_n[None, :] * stride_kk + offs_d[:, None] * stride_kd,
                mask=mask_n[None, :],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vk + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            k = tl.load(
                k_base + offs_n[None, :] * stride_kk + offs_d[:, None] * stride_kd,
                mask=mask_n[None, :] & mask_d[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vk + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )

        qk = tl.dot(q, k)
        bias = tl.load(
            b_base + offs_m[:, None] * stride_bq + offs_n[None, :] * stride_bk,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        qk = qk + bias * 1.4426950408889634
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = o_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_m[:, None] * stride_oq + offs_d[None, :] * stride_od
    if EVEN_D:
        tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask_m[:, None])
    else:
        tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])


def triton_flash_attention_bias(q: Tensor, k: Tensor, v: Tensor, bias: Tensor) -> Tensor:
    """FlashAttention forward pass supporting a shared 3D learned bias ``[H, Q, K]``.

    Supports broadcast ``q`` of shape ``[1, H, Q, D]`` (``stride_qb == 0``) to avoid
    materializing redundant copies of constant spectral queries.
    """
    b_dim, heads, k_len, head_dim = k.shape
    q_len = q.shape[2]
    block_d = max(16, triton.next_power_of_2(head_dim))
    out = torch.empty((b_dim, heads, q_len, head_dim), device=k.device, dtype=k.dtype)
    q_stride_b = 0 if q.shape[0] == 1 else q.stride(0)
    grid = (triton.cdiv(q_len, 128), b_dim * heads)
    _flash_attn_bias_fwd_kernel[grid](
        q, k, v, bias, out,
        heads, q_len, k_len,
        q_stride_b, q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias.stride(0), bias.stride(1), bias.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        head_dim ** -0.5,
        D=head_dim, BLOCK_D=block_d, BLOCK_M=128, BLOCK_N=64, EVEN_D=(head_dim == block_d),
        num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865475))


@triton.jit
def _rmsnorm_gate_fp8_kernel(
    x_ptr,
    w_ptr,
    gate_w_ptr,
    gate_b_ptr,
    out_ptr,
    scale_ptr,
    gate_out_ptr,
    L,
    K: tl.constexpr,
    H: tl.constexpr,
    stride_xb,
    stride_xl,
    stride_om,
    stride_gm,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // L
    l = row % L
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K

    x = tl.load(x_ptr + b * stride_xb + l * stride_xl + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = x * tl.rsqrt(var + eps) * w

    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(out_ptr + row * stride_om + cols, (y / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)

    for h in tl.static_range(H):
        gw = tl.load(gate_w_ptr + h * K + cols, mask=mask, other=0.0).to(tl.float32)
        gb = tl.load(gate_b_ptr + h).to(tl.float32)
        g = tl.sigmoid(tl.sum(y * gw, axis=0) + gb)
        tl.store(gate_out_ptr + row * stride_gm + h, g.to(tl.bfloat16))


@triton.jit
def _rmsnorm_row_fp8_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    K: tl.constexpr,
    stride_xm,
    stride_om,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = x * tl.rsqrt(var + eps) * w
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(out_ptr + row * stride_om + cols, (y / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _rmsnorm_row_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    K: tl.constexpr,
    stride_xm,
    stride_om,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = (x * tl.rsqrt(var + eps) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_om + cols, y, mask=mask)


@triton.jit
def _rmsnorm_add_res_bf16_kernel(
    x_ptr,
    w_ptr,
    res_ptr,
    out_ptr,
    FRAMES,
    BANDS,
    RES_L,
    K: tl.constexpr,
    stride_xm,
    stride_rb,
    stride_rl,
    stride_om,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    frame_idx = row // BANDS
    b = frame_idx // FRAMES
    l = frame_idx % FRAMES
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = x * tl.rsqrt(var + eps) * w
    if l < RES_L:
        r = tl.load(res_ptr + b * stride_rb + l * stride_rl + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + r
    tl.store(out_ptr + row * stride_om + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _fp8_gemm_qkv_rope_kernel(
    a_ptr,
    b_ptr,
    sa_ptr,
    sb_ptr,
    cos_ptr,
    sin_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    M,
    L,
    K,
    H: tl.constexpr,
    HD: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ob,
    stride_oh,
    stride_ol,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Each CTA computes one exact head of Q, K, or V (BLOCK_N == HD == 64).
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = 3 * H
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * HD + tl.arange(0, HD)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, HD), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=1.0)[:, None]
    sb = tl.load(sb_ptr + offs_n)[None, :]
    y = acc * sa * sb

    b_idx = offs_m // L
    l_idx = offs_m % L
    which = pid_n // H
    h_idx = pid_n % H
    base_out = b_idx[:, None] * stride_ob + h_idx * stride_oh + l_idx[:, None] * stride_ol

    if which < 2:
        half_d: tl.constexpr = HD // 2
        j = tl.arange(0, half_d)
        cos = tl.load(cos_ptr + l_idx[:, None] * half_d + j[None, :], mask=mask_m[:, None], other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + l_idx[:, None] * half_d + j[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        y0, y1 = tl.split(tl.reshape(y, (BLOCK_M, half_d, 2)))
        r0 = (y0 * cos - y1 * sin).to(tl.bfloat16)
        r1 = (y0 * sin + y1 * cos).to(tl.bfloat16)
        out_base = q_ptr if which == 0 else k_ptr
        tl.store(out_base + base_out + (2 * j)[None, :], r0, mask=mask_m[:, None])
        tl.store(out_base + base_out + (2 * j + 1)[None, :], r1, mask=mask_m[:, None])
    else:
        offs_d = tl.arange(0, HD)
        tl.store(v_ptr + base_out + offs_d[None, :], y.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _gated_row_fp8_from_bhld_kernel(
    att_ptr,
    gate_ptr,
    out_ptr,
    scale_ptr,
    L,
    H: tl.constexpr,
    HD: tl.constexpr,
    K: tl.constexpr,
    stride_ab,
    stride_ah,
    stride_al,
    stride_gm,
    stride_om,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // L
    l = row % L
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    h_idx = cols // HD
    d_idx = cols % HD
    a = tl.load(att_ptr + b * stride_ab + h_idx * stride_ah + l * stride_al + d_idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_gm + h_idx, mask=mask, other=0.0).to(tl.float32)
    y = a * g
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(out_ptr + row * stride_om + cols, (y / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _fp8_gemm_bias_gelu_blockscale_fp8_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    sa_ptr,
    sb_ptr,
    os_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    stride_osm,
    stride_osn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=1.0)[:, None]
    sb = tl.load(sb_ptr + offs_n, mask=mask_n, other=1.0)[None, :]
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    y = _gelu(acc * sa * sb + bias)

    amax = tl.max(tl.abs(y), axis=1)
    os = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        (y / os[:, None]).to(tl.float8e4nv),
        mask=mask_m[:, None] & mask_n[None, :],
    )
    tl.store(os_ptr + offs_m * stride_osm + pid_n * stride_osn, os, mask=mask_m)


@triton.jit
def _fp8_gemm_blockscale_bias_add_kernel(
    a_ptr,
    b_ptr,
    sa_ptr,
    sb_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    HAS_BIAS: tl.constexpr,
    M,
    L,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_sam,
    stride_sak,
    stride_rb,
    stride_rl,
    stride_om,
    stride_on,
    STRIDED_RES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(K // BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        tile_acc = tl.dot(a, b)
        sa = tl.load(sa_ptr + offs_m * stride_sam + (kb // (128 // BLOCK_K)) * stride_sak, mask=mask_m, other=0.0)
        acc += tile_acc * sa[:, None]
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sb = tl.load(sb_ptr + offs_n, mask=mask_n, other=1.0)[None, :]
    y = acc * sb
    if HAS_BIAS:
        y += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    if STRIDED_RES:
        rb = offs_m // L
        rl = offs_m % L
        res_ptrs = res_ptr + rb[:, None] * stride_rb + rl[:, None] * stride_rl + offs_n[None, :]
    else:
        res_ptrs = res_ptr + offs_m[:, None] * stride_rb + offs_n[None, :]
    res = tl.load(res_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        (y + res).to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _quantize_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    scale = (weight.float().abs().amax(dim=1) / 448.0).clamp(min=1e-12)
    quantized = (weight.float() / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.contiguous()


class FusedFP8TransformerBlock(nn.Module):
    """FP8-quantized, kernel-fused replacement for :class:`stem_fission.separator.TransformerBlock`."""

    def __init__(self, block: sep_mod.TransformerBlock, rotary_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]]) -> None:
        super().__init__()
        self.rotary_cache = rotary_cache
        attn = block.attention
        self.heads = attn.heads
        self.dim = block.norm.weight.shape[0]
        self.eps = block.norm.eps
        self.conv = block.conv
        self.value_gain = attn.value_gain
        self.bias = attn.bias
        self.block_k = triton.next_power_of_2(self.dim)
        self.qkv_k = triton.next_power_of_2(self.heads * sep_mod.HEAD_DIM)

        self.register_buffer("attn_norm_w", attn.norm.weight.detach().to(torch.bfloat16).contiguous())
        qkv_w, qkv_sb = _quantize_weight(attn.qkv.weight)
        self.register_buffer("qkv_w", qkv_w)
        self.register_buffer("qkv_sb", qkv_sb)
        self.register_buffer("gate_w", attn.gate.weight.detach().to(torch.bfloat16).contiguous())
        self.register_buffer("gate_b", attn.gate.bias.detach().to(torch.bfloat16).contiguous())
        out_w, out_sb = _quantize_weight(attn.out.weight)
        self.register_buffer("out_w", out_w)
        self.register_buffer("out_sb", out_sb)

        self.register_buffer("ff_norm_w", block.feed_forward[0].weight.detach().to(torch.bfloat16).contiguous())
        fc1_w, fc1_sb = _quantize_weight(block.feed_forward[1].weight)
        self.register_buffer("fc1_w", fc1_w)
        self.register_buffer("fc1_sb", fc1_sb)
        self.register_buffer("fc1_b", block.feed_forward[1].bias.detach().to(torch.bfloat16).contiguous())
        fc2_w, fc2_sb = _quantize_weight(block.feed_forward[3].weight)
        self.register_buffer("fc2_w", fc2_w)
        self.register_buffer("fc2_sb", fc2_sb)
        self.register_buffer("fc2_b", block.feed_forward[3].bias.detach().to(torch.bfloat16).contiguous())
        self.register_buffer("final_norm_w", block.norm.weight.detach().to(torch.bfloat16).contiguous())
        self.register_buffer("dummy_bias", torch.zeros(1, device=qkv_w.device, dtype=torch.bfloat16))

    def _get_cos_sin(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        key = (length, device)
        if key not in self.rotary_cache:
            frequencies = 10000 ** (-torch.arange(0, sep_mod.HEAD_DIM, 2, device=device) / sep_mod.HEAD_DIM)
            angles = torch.outer(torch.arange(length, device=device), frequencies)
            self.rotary_cache[key] = (angles.cos().contiguous(), angles.sin().contiguous())
        return self.rotary_cache[key]

    def forward(self, x: Tensor, _unused_rotary: Tensor, residual: Tensor | None = None, frames: int = 0) -> Tensor:
        b_all, length, dim = x.shape
        m = b_all * length
        heads = self.heads
        hd = sep_mod.HEAD_DIM
        k_dim = heads * hd
        device = x.device
        # 1 warp avoids cross-warp shared-mem barriers for dim <= 512.
        row_warps = 1 if self.block_k <= 512 else 4

        # 1. RMSNorm + rowwise FP8 quant + sigmoid attention gate.
        a_q = torch.empty((m, dim), device=device, dtype=torch.float8_e4m3fn)
        sa = torch.empty((m,), device=device, dtype=torch.float32)
        gate = torch.empty((m, heads), device=device, dtype=torch.bfloat16)
        _rmsnorm_gate_fp8_kernel[(m,)](
            x, self.attn_norm_w, self.gate_w, self.gate_b,
            a_q, sa, gate,
            length, dim, heads,
            x.stride(0), x.stride(1),
            a_q.stride(0), gate.stride(0),
            self.eps,
            BLOCK_K=self.block_k, num_warps=row_warps,
        )

        # 2. Fused QKV FP8 GEMM + RoPE + split directly into [b_all, heads, length, hd].
        cos, sin = self._get_cos_sin(length, device)
        q = torch.empty((b_all, heads, length, hd), device=device, dtype=torch.bfloat16)
        k = torch.empty((b_all, heads, length, hd), device=device, dtype=torch.bfloat16)
        v = torch.empty((b_all, heads, length, hd), device=device, dtype=torch.bfloat16)
        _fp8_gemm_qkv_rope_kernel[(triton.cdiv(m, 128) * 3 * heads,)](
            a_q, self.qkv_w, sa, self.qkv_sb, cos, sin,
            q, k, v,
            m, length, dim, heads, hd,
            a_q.stride(0), a_q.stride(1),
            self.qkv_w.stride(0), self.qkv_w.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            BLOCK_M=128, BLOCK_K=128, GROUP_M=8, num_stages=3, num_warps=8,
        )

        # 3. Backend-tuned SDPA (4D bias unlocks cuDNN on Blackwell; Flash wins on long time axes).
        if self.bias is not None:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                att = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias.unsqueeze(0))
        elif length > 256:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                att = F.scaled_dot_product_attention(q, k, v)
        else:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                att = F.scaled_dot_product_attention(q, k, v)
        if self.value_gain is not None:
            att = att + self.value_gain * v

        # 4. Fused gate * attention + rowwise FP8 quant directly from [b_all, heads, length, hd].
        ag_q = torch.empty((m, k_dim), device=device, dtype=torch.float8_e4m3fn)
        ag_s = torch.empty((m,), device=device, dtype=torch.float32)
        _gated_row_fp8_from_bhld_kernel[(m,)](
            att, gate, ag_q, ag_s,
            length, heads, hd, k_dim,
            att.stride(0), att.stride(1), att.stride(2),
            gate.stride(0), ag_q.stride(0),
            BLOCK_K=self.qkv_k, num_warps=row_warps,
        )

        # 5. Output projection FP8 GEMM + strided residual add.
        x_mid = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _fp8_gemm_blockscale_bias_add_kernel[(triton.cdiv(m, 128) * triton.cdiv(dim, 128),)](
            ag_q, self.out_w, ag_s, self.out_sb, self.dummy_bias, x, x_mid,
            False, m, length, dim, k_dim,
            ag_q.stride(0), ag_q.stride(1),
            self.out_w.stride(0), self.out_w.stride(1),
            1, 0,
            x.stride(0), x.stride(1),
            x_mid.stride(0), x_mid.stride(1),
            True,
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, num_stages=3, num_warps=8,
        )

        if self.conv is not None:
            x_mid = x_mid + self.conv(x_mid.view(b_all, length, dim)).reshape(m, dim)

        # 6. Fused FFN (overridden in hybrid NVFP4 subclass).
        x_ff = self._run_ffn(x_mid, m, dim, device, row_warps)

        # 7. Final RMSNorm (optionally fused with adapter residual add).
        out = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        if residual is not None:
            if residual.stride(-1) != 1:
                residual = residual.contiguous()
            _rmsnorm_add_res_bf16_kernel[(m,)](
                x_ff, self.final_norm_w, residual, out,
                frames, length, residual.shape[1], dim,
                x_ff.stride(0), residual.stride(0), residual.stride(1), out.stride(0),
                self.eps,
                BLOCK_K=self.block_k, num_warps=row_warps,
            )
        else:
            _rmsnorm_row_bf16_kernel[(m,)](
                x_ff, self.final_norm_w, out,
                dim, x_ff.stride(0), out.stride(0), self.eps,
                BLOCK_K=self.block_k, num_warps=row_warps,
            )
        return out.view(b_all, length, dim)

    def _run_ffn(self, x_mid: Tensor, m: int, dim: int, device: torch.device, row_warps: int) -> Tensor:
        a_q = torch.empty((m, dim), device=device, dtype=torch.float8_e4m3fn)
        sa = torch.empty((m,), device=device, dtype=torch.float32)
        _rmsnorm_row_fp8_kernel[(m,)](
            x_mid, self.ff_norm_w, a_q, sa,
            dim, x_mid.stride(0), a_q.stride(0), self.eps,
            BLOCK_K=self.block_k, num_warps=row_warps,
        )
        n1 = self.fc1_w.shape[0]
        h_q = torch.empty((m, n1), device=device, dtype=torch.float8_e4m3fn)
        hs = torch.empty((m, n1 // 128), device=device, dtype=torch.float32)
        _fp8_gemm_bias_gelu_blockscale_fp8_kernel[(triton.cdiv(m, 256) * triton.cdiv(n1, 128),)](
            a_q, self.fc1_w, self.fc1_b, h_q, sa, self.fc1_sb, hs,
            m, n1, dim,
            a_q.stride(0), a_q.stride(1),
            self.fc1_w.stride(0), self.fc1_w.stride(1),
            h_q.stride(0), h_q.stride(1),
            hs.stride(0), hs.stride(1),
            BLOCK_M=256, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=8,
        )
        x_ff = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _fp8_gemm_blockscale_bias_add_kernel[(triton.cdiv(m, 128) * triton.cdiv(dim, 64),)](
            h_q, self.fc2_w, hs, self.fc2_sb, self.fc2_b, x_mid, x_ff,
            True, m, 1, dim, n1,
            h_q.stride(0), h_q.stride(1),
            self.fc2_w.stride(0), self.fc2_w.stride(1),
            hs.stride(0), hs.stride(1),
            x_mid.stride(0), 0,
            x_ff.stride(0), x_ff.stride(1),
            False,
            BLOCK_M=128, BLOCK_N=64, BLOCK_K=128, GROUP_M=8, num_stages=4, num_warps=4,
        )
        return x_ff


@triton.jit
def _swiglu_bf16_kernel(
    vg_ptr,
    out_ptr,
    H: tl.constexpr,
    stride_vgm,
    stride_om,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    base = vg_ptr + row * stride_vgm
    val = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(base + H + cols, mask=mask, other=0.0).to(tl.float32)
    y = (val * gate * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_om + cols, y, mask=mask)


class TritonSpectralAttention(nn.Module):
    """Drop-in replacement for :class:`stem_fission.separator.SpectralAttention`.

    Uses Triton FlashBias (``stride_qb=0``) for the learned-bias cross-attention and a
    fused lossless ``bf16`` SwiGLU kernel for the FFN so the final layer before the
    complex STFT mask retains full ``bf16`` precision (avoiding 13-20 dB SNR loss).
    """

    def __init__(self, orig: sep_mod.SpectralAttention) -> None:
        super().__init__()
        self.heads = orig.heads
        self.queries = orig.queries
        self.bias = orig.bias
        self.norm = orig.norm
        self.key_value = orig.key_value
        self.out = orig.out
        self.feed_forward_norm = orig.feed_forward_norm
        self.feed_forward_in = orig.feed_forward_in
        self.feed_forward_out = orig.feed_forward_out

    def forward(self, x: Tensor) -> Tensor:
        batch, frames, _, _ = x.shape
        key_value = self.key_value(self.norm(x)).flatten(0, 1).unflatten(-1, (self.heads, 2, -1))
        k, v = key_value.permute(3, 0, 2, 1, 4)
        y = triton_flash_attention_bias(self.queries.unsqueeze(0), k, v, self.bias)
        y = self.out(y.transpose(1, 2).flatten(-2)).unflatten(0, (batch, frames))

        vg = self.feed_forward_in(self.feed_forward_norm(y))
        q_len, h2 = vg.shape[2], vg.shape[3]
        h_dim = h2 // 2
        m = batch * frames * q_len
        h = torch.empty((m, h_dim), device=x.device, dtype=vg.dtype)
        _swiglu_bf16_kernel[(m,)](
            vg.view(m, h2),
            h,
            h_dim,
            h2,
            h_dim,
            BLOCK_H=triton.next_power_of_2(h_dim),
            num_warps=4,
        )
        return y + self.feed_forward_out(h).view(batch, frames, q_len, -1)


@triton.jit
def _pack_e2m1x2(lo, hi):
    # Single Blackwell PTX instruction: packs two f32 values into one byte (e2m1x2: low=lo, high=hi).
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 tmp;
            cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1;
            mov.b32 $0, {tmp, 0, 0, 0};
        }
        """,
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _nvfp4_quant_weight_kernel(w_ptr, out_ptr, sc_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    w = tl.load(w_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    w16 = tl.reshape(w, (BLOCK_K // 16, 16))
    amax = tl.max(tl.abs(w16), axis=1)
    sc = tl.maximum(amax * (1.0 / 6.0), 1e-12).to(tl.float8e4nv)
    inv_sc = 1.0 / tl.maximum(sc.to(tl.float32), 1e-12)
    wn = w16 * inv_sc[:, None]
    lo, hi = tl.split(tl.reshape(wn, (BLOCK_K // 2, 2)))
    packed = _pack_e2m1x2(lo, hi)
    tl.store(
        out_ptr + row * (K // 2) + tl.arange(0, BLOCK_K // 2),
        packed,
        mask=tl.arange(0, BLOCK_K // 2) < (K // 2),
    )
    tl.store(
        sc_ptr + row * (K // 16) + tl.arange(0, BLOCK_K // 16),
        sc,
        mask=tl.arange(0, BLOCK_K // 16) < (K // 16),
    )


def _quantize_weight_nvfp4(weight: Tensor) -> tuple[Tensor, Tensor]:
    n_dim, k_dim = weight.shape
    w = weight.detach().contiguous()
    out = torch.empty((n_dim, k_dim // 2), device=w.device, dtype=torch.uint8)
    sc = torch.empty((n_dim, k_dim // 16), device=w.device, dtype=torch.float8_e4m3fn)
    _nvfp4_quant_weight_kernel[(n_dim,)](w, out, sc, k_dim, BLOCK_K=triton.next_power_of_2(k_dim), num_warps=4)
    return out, sc


@triton.jit
def _rmsnorm_nvfp4_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    K: tl.constexpr,
    stride_xm,
    stride_op,
    stride_os,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / K
    y = x * tl.rsqrt(var + eps) * w

    y16 = tl.reshape(y, (BLOCK_K // 16, 16))
    amax = tl.max(tl.abs(y16), axis=1)
    sc_e4m3 = tl.maximum(amax * (1.0 / 6.0), 1e-12).to(tl.float8e4nv)
    inv_sc = 1.0 / tl.maximum(sc_e4m3.to(tl.float32), 1e-12)
    yn = y16 * inv_sc[:, None]

    lo, hi = tl.split(tl.reshape(yn, (BLOCK_K // 2, 2)))
    packed = _pack_e2m1x2(lo, hi)

    tl.store(
        out_ptr + row * stride_op + tl.arange(0, BLOCK_K // 2),
        packed,
        mask=tl.arange(0, BLOCK_K // 2) < (K // 2),
    )
    tl.store(
        scale_ptr + row * stride_os + tl.arange(0, BLOCK_K // 16),
        sc_e4m3,
        mask=tl.arange(0, BLOCK_K // 16) < (K // 16),
    )


@triton.jit
def _nvfp4_fc1_gelu_kernel(
    a_ptr,
    b_ptr,
    sa_ptr,
    sb_ptr,
    bias_ptr,
    out_ptr,
    os_ptr,
    M,
    N,
    K_PACK,
    K_SC,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
    BLOCK_KS: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kp = tl.arange(0, BLOCK_KP)
    offs_ks = tl.arange(0, BLOCK_KS)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, K_PACK, BLOCK_KP):
        ksb = (kb // BLOCK_KP) * BLOCK_KS
        a = tl.load(a_ptr + offs_m[:, None] * K_PACK + (kb + offs_kp)[None, :], mask=mask_m[:, None], other=0)
        b = tl.load(b_ptr + offs_n[None, :] * K_PACK + (kb + offs_kp)[:, None], mask=mask_n[None, :], other=0)
        sa = tl.load(sa_ptr + offs_m[:, None] * K_SC + (ksb + offs_ks)[None, :], mask=mask_m[:, None], other=0.0)
        sb = tl.load(sb_ptr + offs_n[:, None] * K_SC + (ksb + offs_ks)[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc=acc)

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    y = acc + bias
    y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(0.7978845608028654 * (y + 0.044715 * y * y * y)))

    y16 = tl.reshape(y, (BLOCK_M, BLOCK_N // 16, 16))
    amax = tl.max(tl.abs(y16), axis=2)
    sc_e4m3 = tl.maximum(amax * (1.0 / 6.0), 1e-12).to(tl.float8e4nv)
    inv_sc = 1.0 / tl.maximum(sc_e4m3.to(tl.float32), 1e-12)
    yn = y16 * inv_sc[:, :, None]

    lo, hi = tl.split(tl.reshape(yn, (BLOCK_M, BLOCK_N // 2, 2)))
    packed = _pack_e2m1x2(lo, hi)

    offs_op = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    offs_os = pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)
    tl.store(out_ptr + offs_m[:, None] * (N // 2) + offs_op[None, :], packed, mask=mask_m[:, None])
    tl.store(os_ptr + offs_m[:, None] * (N // 16) + offs_os[None, :], sc_e4m3, mask=mask_m[:, None])


@triton.jit
def _nvfp4_fc2_bias_add_kernel(
    a_ptr,
    b_ptr,
    sa_ptr,
    sb_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    M,
    N,
    K_PACK,
    K_SC,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KP: tl.constexpr,
    BLOCK_KS: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kp = tl.arange(0, BLOCK_KP)
    offs_ks = tl.arange(0, BLOCK_KS)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, K_PACK, BLOCK_KP):
        ksb = (kb // BLOCK_KP) * BLOCK_KS
        a = tl.load(a_ptr + offs_m[:, None] * K_PACK + (kb + offs_kp)[None, :], mask=mask_m[:, None], other=0)
        b = tl.load(b_ptr + offs_n[None, :] * K_PACK + (kb + offs_kp)[:, None], mask=mask_n[None, :], other=0)
        sa = tl.load(sa_ptr + offs_m[:, None] * K_SC + (ksb + offs_ks)[None, :], mask=mask_m[:, None], other=0.0)
        sb = tl.load(sb_ptr + offs_n[:, None] * K_SC + (ksb + offs_ks)[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc=acc)

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    res = tl.load(
        res_ptr + offs_m[:, None] * N + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        (acc + bias + res).to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


class FusedHybridNVFP4TransformerBlock(FusedFP8TransformerBlock):
    """FP8 attention + fused Triton NVFP4 (1x16 e4m3 + E2M1) FFN replacement block.

    Keeps QKV/attention/output projection in FP8 for clean drum transients while running
    the dominant 4x-wide FFN in native Blackwell NVFP4 via ``tl.dot_scaled`` and PTX packing.
    """

    def __init__(
        self,
        block: sep_mod.TransformerBlock,
        rotary_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]],
    ) -> None:
        super().__init__(block, rotary_cache)
        fc1_p, fc1_s = _quantize_weight_nvfp4(block.feed_forward[1].weight)
        self.register_buffer("fc1_p", fc1_p)
        self.register_buffer("fc1_s", fc1_s)
        fc2_p, fc2_s = _quantize_weight_nvfp4(block.feed_forward[3].weight)
        self.register_buffer("fc2_p", fc2_p)
        self.register_buffer("fc2_s", fc2_s)
        # Free unused FP8 FFN weight buffers to save memory.
        del self.fc1_w, self.fc1_sb, self.fc2_w, self.fc2_sb

    def _run_ffn(self, x_mid: Tensor, m: int, dim: int, device: torch.device, row_warps: int) -> Tensor:
        a_p = torch.empty((m, dim // 2), device=device, dtype=torch.uint8)
        a_s = torch.empty((m, dim // 16), device=device, dtype=torch.float8_e4m3fn)
        _rmsnorm_nvfp4_kernel[(m,)](
            x_mid, self.ff_norm_w, a_p, a_s,
            dim, x_mid.stride(0), a_p.stride(0), a_s.stride(0), self.eps,
            BLOCK_K=self.block_k, num_warps=row_warps,
        )
        n1 = self.fc1_p.shape[0]
        h_p = torch.empty((m, n1 // 2), device=device, dtype=torch.uint8)
        h_s = torch.empty((m, n1 // 16), device=device, dtype=torch.float8_e4m3fn)
        _nvfp4_fc1_gelu_kernel[(triton.cdiv(m, 128) * triton.cdiv(n1, 128),)](
            a_p, self.fc1_p, a_s, self.fc1_s, self.fc1_b, h_p, h_s,
            m, n1, dim // 2, dim // 16,
            BLOCK_M=128, BLOCK_N=128, BLOCK_KP=64, BLOCK_KS=8, GROUP_M=8, num_stages=3, num_warps=4,
        )
        x_ff = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _nvfp4_fc2_bias_add_kernel[(triton.cdiv(m, 128) * triton.cdiv(dim, 128),)](
            h_p, self.fc2_p, h_s, self.fc2_s, self.fc2_b, x_mid, x_ff,
            m, dim, n1 // 2, n1 // 16,
            BLOCK_M=128, BLOCK_N=128, BLOCK_KP=64, BLOCK_KS=8, GROUP_M=8, num_stages=3, num_warps=8,
        )
        return x_ff


@triton.jit
def _layernorm_row_fp8_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    scale_ptr,
    K: tl.constexpr,
    stride_xm,
    stride_om,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / K
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / K
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = xc * tl.rsqrt(var + eps) * w + b
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(out_ptr + row * stride_om + cols, (y / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _fp8_gemm_qkv_bias_rope_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    sa_ptr,
    sb_ptr,
    cos_ptr,
    sin_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    M,
    L,
    K,
    H: tl.constexpr,
    HD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ob,
    stride_oh,
    stride_ol,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = 3 * H
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = pid_n * HD + offs_d
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_d = offs_d < HD

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_d[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=1.0)[:, None]
    sb = tl.load(sb_ptr + offs_n, mask=mask_d, other=1.0)[None, :]
    bias = tl.load(bias_ptr + offs_n, mask=mask_d, other=0.0)[None, :].to(tl.float32)
    y = acc * sa * sb + bias

    b_idx = offs_m // L
    l_idx = offs_m % L
    which = pid_n // H
    h_idx = pid_n % H
    base_out = b_idx[:, None] * stride_ob + h_idx * stride_oh + l_idx[:, None] * stride_ol

    if which < 2:
        half_bd: tl.constexpr = BLOCK_D // 2
        half_hd: tl.constexpr = HD // 2
        j = tl.arange(0, half_bd)
        mask_j = j < half_hd
        cos = tl.load(
            cos_ptr + l_idx[:, None] * half_hd + j[None, :],
            mask=mask_m[:, None] & mask_j[None, :],
            other=1.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + l_idx[:, None] * half_hd + j[None, :],
            mask=mask_m[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)
        y0, y1 = tl.split(tl.reshape(y, (BLOCK_M, half_bd, 2)))
        r0 = (y0 * cos - y1 * sin).to(tl.bfloat16)
        r1 = (y0 * sin + y1 * cos).to(tl.bfloat16)
        out_base = q_ptr if which == 0 else k_ptr
        tl.store(out_base + base_out + (2 * j)[None, :], r0, mask=mask_m[:, None] & mask_j[None, :])
        tl.store(out_base + base_out + (2 * j + 1)[None, :], r1, mask=mask_m[:, None] & mask_j[None, :])
    else:
        tl.store(v_ptr + base_out + offs_d[None, :], y.to(tl.bfloat16), mask=mask_m[:, None] & mask_d[None, :])


@triton.jit
def _bhld_to_row_fp8_kernel(
    att_ptr,
    out_ptr,
    scale_ptr,
    L,
    H: tl.constexpr,
    HD: tl.constexpr,
    K: tl.constexpr,
    stride_ab,
    stride_ah,
    stride_al,
    stride_om,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // L
    l = row % L
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    h_idx = cols // HD
    d_idx = cols % HD
    y = tl.load(att_ptr + b * stride_ab + h_idx * stride_ah + l * stride_al + d_idx, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(out_ptr + row * stride_om + cols, (y / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _fp8_gemm_swiglu_blockscale_fp8_kernel(
    a_ptr,
    wg_ptr,
    wv_ptr,
    bg_ptr,
    bv_ptr,
    sa_ptr,
    sbg_ptr,
    sbv_ptr,
    out_ptr,
    os_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_osm,
    stride_osn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    wg_ptrs = wg_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
    wv_ptrs = wv_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        wg = tl.load(wg_ptrs, mask=mask_n[None, :], other=0.0)
        wv = tl.load(wv_ptrs, mask=mask_n[None, :], other=0.0)
        acc_g = tl.dot(a, wg, acc_g)
        acc_v = tl.dot(a, wv, acc_v)
        a_ptrs += BLOCK_K * stride_ak
        wg_ptrs += BLOCK_K * stride_wk
        wv_ptrs += BLOCK_K * stride_wk

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=1.0)[:, None]
    sbg = tl.load(sbg_ptr + offs_n, mask=mask_n, other=1.0)[None, :]
    sbv = tl.load(sbv_ptr + offs_n, mask=mask_n, other=1.0)[None, :]
    bg = tl.load(bg_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    bv = tl.load(bv_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    g = acc_g * sa * sbg + bg
    v = acc_v * sa * sbv + bv
    y = g * tl.sigmoid(g) * v

    amax = tl.max(tl.abs(y), axis=1)
    os = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        (y / os[:, None]).to(tl.float8e4nv),
        mask=mask_m[:, None] & mask_n[None, :],
    )
    tl.store(os_ptr + offs_m * stride_osm + pid_n * stride_osn, os, mask=mask_m)


@triton.jit
def _fp8_gemm_bias_add_kernel(
    a_ptr,
    b_ptr,
    sa_ptr,
    sb_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_sam,
    stride_sak,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(K // BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        tile_acc = tl.dot(a, b)
        sa = tl.load(sa_ptr + offs_m * stride_sam + (kb // (128 // BLOCK_K)) * stride_sak, mask=mask_m, other=0.0)
        acc += tile_acc * sa[:, None]
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sb = tl.load(sb_ptr + offs_n, mask=mask_n, other=1.0)[None, :]
    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    res = tl.load(
        res_ptr + offs_m[:, None] * N + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        (acc * sb + bias + res).to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


class FusedFP8EncoderBlock(nn.Module):
    """FP8-quantized, kernel-fused replacement for :class:`stem_fission.encoder.EncoderBlock`.

    Handles both power-of-2 (``v1-Small``, ``head_dim=64``) and non-power-of-2
    (``v1-Large``, ``head_dim=80``) head dimensions with zero extra intermediate buffers.
    """

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.heads = block.heads
        self.dim = block.attention_norm.weight.shape[0]
        self.hd = self.dim // self.heads
        self.block_d = triton.next_power_of_2(self.hd)
        self.block_k = triton.next_power_of_2(self.dim)
        self.eps = block.attention_norm.eps
        self._cs_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}

        self.register_buffer("an_w", block.attention_norm.weight.detach().to(torch.bfloat16).contiguous())
        self.register_buffer("an_b", block.attention_norm.bias.detach().to(torch.bfloat16).contiguous())
        qkv_w, qkv_sb = _quantize_weight(block.qkv.weight)
        self.register_buffer("qkv_w", qkv_w)
        self.register_buffer("qkv_sb", qkv_sb)
        self.register_buffer("qkv_b", block.qkv.bias.detach().to(torch.bfloat16).contiguous())
        out_w, out_sb = _quantize_weight(block.attention_out.weight)
        self.register_buffer("out_w", out_w)
        self.register_buffer("out_sb", out_sb)
        self.register_buffer("out_b", block.attention_out.bias.detach().to(torch.bfloat16).contiguous())

        self.register_buffer("fn_w", block.feed_forward_norm.weight.detach().to(torch.bfloat16).contiguous())
        self.register_buffer("fn_b", block.feed_forward_norm.bias.detach().to(torch.bfloat16).contiguous())
        wg_src, wv_src = block.feed_forward_in.weight.detach().chunk(2, dim=0)
        bg_src, bv_src = block.feed_forward_in.bias.detach().chunk(2, dim=0)
        self.ff_dim = wg_src.shape[0]
        wg, wg_sb = _quantize_weight(wg_src)
        wv, wv_sb = _quantize_weight(wv_src)
        self.register_buffer("wg", wg)
        self.register_buffer("wg_sb", wg_sb)
        self.register_buffer("wv", wv)
        self.register_buffer("wv_sb", wv_sb)
        self.register_buffer("bg", bg_src.to(torch.bfloat16).contiguous())
        self.register_buffer("bv", bv_src.to(torch.bfloat16).contiguous())
        fc2_w, fc2_sb = _quantize_weight(block.feed_forward_out.weight)
        self.register_buffer("fc2_w", fc2_w)
        self.register_buffer("fc2_sb", fc2_sb)
        self.register_buffer("fc2_b", block.feed_forward_out.bias.detach().to(torch.bfloat16).contiguous())

    def forward(self, x: Tensor, rotary: Tensor) -> Tensor:
        key = (rotary.shape[0], rotary.device)
        if key not in self._cs_cache:
            cos, sin = rotary.unbind(-1)
            self._cs_cache[key] = (cos.contiguous(), sin.contiguous())
        cos, sin = self._cs_cache[key]

        b_dim, length, dim = x.shape
        m = b_dim * length
        device = x.device
        heads, hd = self.heads, self.hd

        a_q = torch.empty((m, dim), device=device, dtype=torch.float8_e4m3fn)
        sa = torch.empty((m,), device=device, dtype=torch.float32)
        _layernorm_row_fp8_kernel[(m,)](
            x.view(m, dim), self.an_w, self.an_b, a_q, sa,
            dim, dim, dim, self.eps, BLOCK_K=self.block_k, num_warps=4,
        )

        q = torch.empty((b_dim, heads, length, hd), device=device, dtype=torch.bfloat16)
        k = torch.empty((b_dim, heads, length, hd), device=device, dtype=torch.bfloat16)
        v = torch.empty((b_dim, heads, length, hd), device=device, dtype=torch.bfloat16)
        _fp8_gemm_qkv_bias_rope_kernel[(triton.cdiv(m, 128) * 3 * heads,)](
            a_q, self.qkv_w, self.qkv_b, sa, self.qkv_sb, cos, sin, q, k, v,
            m, length, dim, heads, hd, self.block_d,
            dim, 1, self.qkv_w.stride(0), self.qkv_w.stride(1),
            q.stride(0), q.stride(1), q.stride(2),
            BLOCK_M=128, BLOCK_K=128, GROUP_M=8, num_stages=3, num_warps=8,
        )

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            att = F.scaled_dot_product_attention(q, k, v)

        ag_q = torch.empty((m, dim), device=device, dtype=torch.float8_e4m3fn)
        ag_s = torch.empty((m,), device=device, dtype=torch.float32)
        _bhld_to_row_fp8_kernel[(m,)](
            att, ag_q, ag_s, length, heads, hd, dim,
            att.stride(0), att.stride(1), att.stride(2), dim,
            BLOCK_K=self.block_k, num_warps=4,
        )

        x_mid = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _fp8_gemm_bias_add_kernel[(triton.cdiv(m, 128) * triton.cdiv(dim, 256),)](
            ag_q, self.out_w, ag_s, self.out_sb, self.out_b, x.view(m, dim), x_mid,
            m, dim, dim, dim, 1, self.out_w.stride(0), self.out_w.stride(1),
            1, 0,
            BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=8,
        )

        aq = torch.empty((m, dim), device=device, dtype=torch.float8_e4m3fn)
        as_ = torch.empty((m,), device=device, dtype=torch.float32)
        _layernorm_row_fp8_kernel[(m,)](
            x_mid, self.fn_w, self.fn_b, aq, as_,
            dim, dim, dim, self.eps, BLOCK_K=self.block_k, num_warps=4,
        )
        n1 = self.ff_dim
        hq = torch.empty((m, n1), device=device, dtype=torch.float8_e4m3fn)
        hs = torch.empty((m, n1 // 128), device=device, dtype=torch.float32)
        _fp8_gemm_swiglu_blockscale_fp8_kernel[(triton.cdiv(m, 128) * triton.cdiv(n1, 128),)](
            aq, self.wg, self.wv, self.bg, self.bv, as_, self.wg_sb, self.wv_sb,
            hq, hs, m, n1, dim,
            dim, 1, self.wg.stride(0), self.wg.stride(1),
            n1, 1, hs.stride(0), hs.stride(1),
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=8,
        )
        x_out = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _fp8_gemm_bias_add_kernel[(triton.cdiv(m, 128) * triton.cdiv(dim, 256),)](
            hq, self.fc2_w, hs, self.fc2_sb, self.fc2_b, x_mid, x_out,
            m, dim, n1, n1, 1, self.fc2_w.stride(0), self.fc2_w.stride(1),
            hs.stride(0), hs.stride(1),
            BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_stages=3, num_warps=8,
        )
        return x_out.view(b_dim, length, dim)


def convert_encoder_to_fp8(encoder: nn.Module) -> nn.Module:
    """Replaces encoder blocks 1..depth-1 with fused Triton FP8 blocks.

    Block 0 stays in ``bfloat16`` because its input activations contain outliers that
    drop cumulative feature SNR from ~21-24 dB down to ~13 dB if quantized.
    """
    for i in range(1, len(encoder.blocks)):
        encoder.blocks[i] = FusedFP8EncoderBlock(encoder.blocks[i])
    return encoder


def _convert_spectral_convs_channels_last(separator: sep_mod.Separator) -> None:
    for conv in (
        separator.encoder.conv_in,
        separator.encoder.conv_out,
        separator.decoder.conv_in,
        separator.decoder.conv_out,
    ):
        conv.to(memory_format=torch.channels_last)


def convert_separator_to_fp8(separator: sep_mod.Separator) -> sep_mod.Separator:
    """Replaces axial transformer blocks and spectral attention of ``separator`` with fused Triton kernels."""
    rotary_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}
    for layer in separator.layers:
        layer.time = FusedFP8TransformerBlock(layer.time, rotary_cache)
        layer.band = FusedFP8TransformerBlock(layer.band, rotary_cache)
    separator.encoder.attention = TritonSpectralAttention(separator.encoder.attention)
    separator.decoder.attention = TritonSpectralAttention(separator.decoder.attention)
    _convert_spectral_convs_channels_last(separator)
    return separator


def convert_separator_to_nvfp4(separator: sep_mod.Separator) -> sep_mod.Separator:
    """Replaces axial blocks with hybrid FP8-attention + NVFP4-FFN blocks and Triton spectral attention."""
    rotary_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}
    for layer in separator.layers:
        layer.time = FusedHybridNVFP4TransformerBlock(layer.time, rotary_cache)
        layer.band = FusedHybridNVFP4TransformerBlock(layer.band, rotary_cache)
    separator.encoder.attention = TritonSpectralAttention(separator.encoder.attention)
    separator.decoder.attention = TritonSpectralAttention(separator.decoder.attention)
    _convert_spectral_convs_channels_last(separator)
    return separator
