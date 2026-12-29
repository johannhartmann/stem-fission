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

from stem_fission import separator as sep_mod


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
        sa = tl.load(sa_ptr + offs_m * stride_sam + kb * stride_sak, mask=mask_m, other=0.0)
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

    def forward(self, x: Tensor, _unused_rotary: Tensor) -> Tensor:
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

        # 3. FlashAttention.
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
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

        # 6. Fused FFN: RMSNorm->FP8 + fc1+bias+GELU->block-FP8 + fc2_block+bias+residual->bf16.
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
            True, m, length, dim, n1,
            h_q.stride(0), h_q.stride(1),
            self.fc2_w.stride(0), self.fc2_w.stride(1),
            hs.stride(0), hs.stride(1),
            x_mid.stride(0), 0,
            x_ff.stride(0), x_ff.stride(1),
            False,
            BLOCK_M=128, BLOCK_N=64, BLOCK_K=128, GROUP_M=8, num_stages=4, num_warps=4,
        )

        # 7. Final RMSNorm.
        out = torch.empty((m, dim), device=device, dtype=torch.bfloat16)
        _rmsnorm_row_bf16_kernel[(m,)](
            x_ff, self.final_norm_w, out,
            dim, x_ff.stride(0), out.stride(0), self.eps,
            BLOCK_K=self.block_k, num_warps=row_warps,
        )
        return out.view(b_all, length, dim)


def convert_separator_to_fp8(separator: sep_mod.Separator) -> sep_mod.Separator:
    """Replaces axial transformer blocks of ``separator`` with fused Triton FP8 blocks."""
    rotary_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}
    for layer in separator.layers:
        layer.time = FusedFP8TransformerBlock(layer.time, rotary_cache)
        layer.band = FusedFP8TransformerBlock(layer.band, rotary_cache)
    return separator
