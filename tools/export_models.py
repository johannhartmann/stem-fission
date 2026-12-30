#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""ONNX (FP16 / FP32, External Data) export, manifest v1, DSP gold vectors & parity verification.

Implements Phase 1 of CONCEPT.md (v3, MIT):
- Splits DSP (resampling, log-mel, STFT/iSTFT, complex mask) out of the neural graphs.
- Fuses AudioEncoder linear time interpolation (200 -> 800) + LayerNorm(1024) into the encoder
  subgraph using a static [200, 800] matrix along the time axis (avoiding 108 MB CPU roundtrips).
- Freezes real-valued 2D/1D RoPE (cos, sin) tables as constants.
- Keeps ALL RMSNorm / LayerNorm variance & rsqrt reductions in FP32 to prevent FP16 eps=1e-24
  underflow (NaN on silence) and sum(x^2) > 65504 overflow (Inf on loud activations).
- Passes v1-Large pass_embedding as an external [1, dim] tensor (no Gather ops).
- Always writes ONNX External Data format (*.onnx + *.onnx.data) to clear the 2 GB protobuf limit.
- Generates manifest.json v1 with SHA-256 hashes, LICENSE / LICENSE_PupuM2D copies, and
  optional C++ DSP gold test vectors (44.1 / 48 / 96 kHz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchaudio.functional import resample

from stem_fission import MODELS
from stem_fission.audio import load_audio
from stem_fission.encoder import (
    FEATURE_DIM,
    HOP_LENGTH as ENC_HOP,
    N_FFT as ENC_N_FFT,
    N_MELS,
    PATCHES_PER_STEP,
    SAMPLE_RATE as ENC_SR,
    STEP_LENGTH,
    MEL_MEAN,
    MEL_STD,
    AudioEncoder,
    EncoderBlock,
    log_mel_spectrogram,
)
from stem_fission.models import load_pretrained
from stem_fission.separator import (
    CHANNELS,
    HEAD_DIM,
    HOP_LENGTH as SEP_HOP,
    N_FFT as SEP_N_FFT,
    N_FREQS,
    SAMPLE_RATE as SEP_SR,
    Adapter,
    AxialLayer,
    Downsample,
    Separator,
    SpectralAttention,
    SpectralDecoder,
    SpectralEncoder,
    Upsample,
)

CHUNK_LEN = 8 * SEP_SR  # 352800
HOP_SAMPLES = 6 * SEP_SR  # 264600
FADE_SAMPLES = 2 * SEP_SR  # 88200
ENC_FRAMES = math.ceil(CHUNK_LEN / SEP_HOP)  # 800
ENC_MEL_FRAMES = 800
ENC_STEPS = ENC_MEL_FRAMES // 4  # 200
SEP_FRAMES = CHUNK_LEN // SEP_HOP + 1  # 801
REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _apply_rope_cs(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Real-valued RoPE using pre-frozen ``cos, sin`` of shape ``[length, head_dim // 2]``."""
    x0, x1 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


def _fp32_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm with mandatory FP32 reduction/rsqrt (prevents FP16 underflow & >65504 overflow)."""
    xf = x.float()
    var = xf.mul(xf).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


def _fp32_layer_norm(x: Tensor, weight: Tensor | None, bias: Tensor | None, eps: float = 1e-5) -> Tensor:
    """LayerNorm with mandatory FP32 reduction/rsqrt."""
    xf = x.float()
    w = None if weight is None else weight.float()
    b = None if bias is None else bias.float()
    return F.layer_norm(xf, (x.shape[-1],), w, b, eps).to(x.dtype)


def _build_interp_matrix(steps: int, frames: int) -> Tensor:
    """Exact linear interpolation matrix ``[steps, frames]`` matching ``AudioEncoder._interpolate``."""
    last_step = steps - 1
    seconds = torch.arange(frames, dtype=torch.float64) * (SEP_HOP / SEP_SR)
    position = (seconds * ENC_SR - (STEP_LENGTH - 1) / 2.0) / STEP_LENGTH
    position = position.clamp(0.0, float(last_step))
    left = position.long()
    right = (left + 1).clamp(max=last_step)
    w_right = (position - left.double()).float()
    w_left = 1.0 - w_right
    mat = torch.zeros((steps, frames), dtype=torch.float32)
    idx = torch.arange(frames)
    mat[left, idx] += w_left
    mat[right, idx] += w_right
    return mat


class ExportableEncoderBlock(nn.Module):
    def __init__(self, orig: EncoderBlock) -> None:
        super().__init__()
        self.heads = orig.heads
        self.attention_norm = orig.attention_norm
        self.qkv = orig.qkv
        self.attention_out = orig.attention_out
        self.feed_forward_norm = orig.feed_forward_norm
        self.feed_forward_in = orig.feed_forward_in
        self.feed_forward_out = orig.feed_forward_out

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        xn = _fp32_layer_norm(x, self.attention_norm.weight, self.attention_norm.bias, self.attention_norm.eps)
        qkv = self.qkv(xn).unflatten(-1, (3, self.heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope_cs(q, cos, sin)
        k = _apply_rope_cs(k, cos, sin)
        attended = F.scaled_dot_product_attention(q, k, v)
        x = x + self.attention_out(attended.transpose(1, 2).flatten(-2))

        xf = _fp32_layer_norm(x, self.feed_forward_norm.weight, self.feed_forward_norm.bias, self.feed_forward_norm.eps)
        gate, value = self.feed_forward_in(xf).chunk(2, dim=-1)
        return x + self.feed_forward_out(F.silu(gate) * value)


class ExportableEncoder(nn.Module):
    """Static 8 s ``AudioEncoder`` taking ``mel [1, 1, 800, 128]`` -> ``features [1, 800, L, 1024]``."""

    def __init__(self, orig: AudioEncoder) -> None:
        super().__init__()
        self.config = orig.config
        self.patch_embedding = orig.patch_embedding
        self.patch_norm = orig.patch_norm
        self.blocks = nn.ModuleList(ExportableEncoderBlock(b) for b in orig.blocks)
        self.norm = orig.norm
        rotary = orig._rotary(ENC_STEPS, orig.norm.weight.device)
        cos, sin = rotary.unbind(-1)
        self.register_buffer("rope_cos", cos.float().contiguous())
        self.register_buffer("rope_sin", sin.float().contiguous())
        self.register_buffer("interp_w", _build_interp_matrix(ENC_STEPS, ENC_FRAMES))

    def _pool(self, x: Tensor) -> Tensor:
        pooled = x.unflatten(-1, (128, -1)).mean(-1)
        return pooled.unflatten(1, (ENC_STEPS, PATCHES_PER_STEP)).flatten(-2)

    def forward(self, mel: Tensor) -> Tensor:
        # mel: [1, 1, 800, 128]
        x = self.patch_embedding(mel).permute(0, 2, 3, 1).flatten(1, 2)
        x = _fp32_layer_norm(x, self.patch_norm.weight, self.patch_norm.bias, self.patch_norm.eps)
        features = [self._pool(x)]
        for block in self.blocks[:-1]:
            x = block(x, self.rope_cos, self.rope_sin)
            features.append(self._pool(x))
        x = self.blocks[-1](x, self.rope_cos, self.rope_sin)
        x = _fp32_layer_norm(x, self.norm.weight, self.norm.bias, self.norm.eps)
        features.append(self._pool(x))
        stacked = torch.stack(features, dim=2)  # [1, 200, layers, 1024]
        # Interpolate along the small time axis: [1, layers, 1024, 200] @ [200, 800]
        interp = torch.matmul(stacked.permute(0, 2, 3, 1), self.interp_w.to(stacked.dtype))
        interp = interp.permute(0, 3, 1, 2)  # [1, 800, layers, 1024]
        return _fp32_layer_norm(interp, None, None, 1e-5)


class ExportableSpectralAttention(nn.Module):
    def __init__(self, orig: SpectralAttention) -> None:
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
        xn = _fp32_rms_norm(x, self.norm.weight, self.norm.eps)
        kv = self.key_value(xn).flatten(0, 1).unflatten(-1, (self.heads, 2, -1))
        k, v = kv.permute(3, 0, 2, 1, 4).unbind(0)
        q = self.queries.unsqueeze(0).expand(batch * frames, -1, -1, -1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias.unsqueeze(0))
        y = self.out(y.transpose(1, 2).flatten(-2)).unflatten(0, (batch, frames))
        yn = _fp32_rms_norm(y, self.feed_forward_norm.weight, self.feed_forward_norm.eps)
        value, gate = self.feed_forward_in(yn).chunk(2, dim=-1)
        return y + self.feed_forward_out(value * F.silu(gate))


class ExportableTransformerBlock(nn.Module):
    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        attn = orig.attention
        self.heads = attn.heads
        self.attn_norm = attn.norm
        self.qkv = attn.qkv
        self.gate = attn.gate
        self.out = attn.out
        self.value_gain = attn.value_gain
        self.bias = attn.bias
        self.conv = orig.conv
        self.ff_norm = orig.feed_forward[0]
        self.fc1 = orig.feed_forward[1]
        self.fc2 = orig.feed_forward[3]
        self.final_norm = orig.norm

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        xn = _fp32_rms_norm(x, self.attn_norm.weight, self.attn_norm.eps)
        q, k, v = self.qkv(xn).unflatten(-1, (3, self.heads, HEAD_DIM)).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope_cs(q, cos, sin)
        k = _apply_rope_cs(k, cos, sin)
        mask = None if self.bias is None else self.bias.unsqueeze(0)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if self.value_gain is not None:
            att = att + self.value_gain * v
        gated = att.transpose(1, 2) * torch.sigmoid(self.gate(xn)).unsqueeze(-1)
        x = x + self.out(gated.flatten(-2))

        if self.conv is not None:
            c = self.conv
            xc = _fp32_rms_norm(x, c.norm_in.weight, c.norm_in.eps)
            xc = F.glu(c.proj_in(xc), dim=-1)
            xc = c.conv(xc.transpose(1, 2)).transpose(1, 2)
            xc = _fp32_rms_norm(xc, c.norm_out.weight, c.norm_out.eps)
            x = x + c.proj_out(F.silu(xc))

        xf = _fp32_rms_norm(x, self.ff_norm.weight, self.ff_norm.eps)
        x = x + self.fc2(F.gelu(self.fc1(xf)))
        return _fp32_rms_norm(x, self.final_norm.weight, self.final_norm.eps)


class ExportableSeparator(nn.Module):
    """Static 8 s ``Separator._transform`` with frozen RoPE, FP32 norms, and external ``pass_emb``."""

    def __init__(self, orig: Separator) -> None:
        super().__init__()
        self.config = orig.config
        self.is_iterative = orig.pass_embedding is not None
        self.encoder = nn.Module()
        self.encoder.conv_in = orig.encoder.conv_in
        self.encoder.norm_in = orig.encoder.norm_in
        self.encoder.attention = ExportableSpectralAttention(orig.encoder.attention)
        self.encoder.conv_out = orig.encoder.conv_out
        self.encoder.norm_out = orig.encoder.norm_out
        self.decoder = nn.Module()
        self.decoder.conv_in = orig.decoder.conv_in
        self.decoder.attention = ExportableSpectralAttention(orig.decoder.attention)
        self.decoder.conv_out = orig.decoder.conv_out
        self.adapters = orig.adapters
        self.downsample = orig.downsample
        self.upsample = orig.upsample
        self.time_blocks = nn.ModuleList(ExportableTransformerBlock(l.time) for l in orig.layers)
        self.band_blocks = nn.ModuleList(ExportableTransformerBlock(l.band) for l in orig.layers)

        # Precompute exact RoPE (cos, sin) for every fixed sequence length in the separator.
        device = orig.encoder.conv_in.weight.device
        freqs = 10000 ** (-torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM)
        lengths = {orig.config.bands}
        cur = SEP_FRAMES
        lengths.add(cur)
        cur_stride = 1
        for nxt in orig.config.strides:
            if nxt > cur_stride:
                cur = (cur + 2 * 2 - 5) // 2 + 1  # Conv1d k=5, s=2, p=2
            elif nxt < cur_stride:
                cur = cur * 2 - 1 if cur * 2 > SEP_FRAMES else cur * 2
            cur_stride = nxt
            lengths.add(cur)
        # Ensure exact down/up lengths by running a quick dry shape walk
        self._time_lengths: list[int] = []
        s_len = SEP_FRAMES
        skip_lens: list[int] = []
        cs = 1
        for nxt in orig.config.strides:
            if nxt > cs:
                skip_lens.append(s_len)
                s_len = (s_len + 2 * 2 - 5) // 2 + 1
            elif nxt < cs:
                s_len = skip_lens.pop()
            cs = nxt
            self._time_lengths.append(s_len)
            lengths.add(s_len)
        for ln in sorted(lengths):
            angles = torch.outer(torch.arange(ln, device=device, dtype=torch.float32), freqs)
            self.register_buffer(f"rope_cos_{ln}", angles.cos().contiguous())
            self.register_buffer(f"rope_sin_{ln}", angles.sin().contiguous())

    def _run_spec_enc(self, spec_in: Tensor) -> Tensor:
        h = self.encoder.conv_in(spec_in).permute(0, 2, 3, 1)
        h = _fp32_rms_norm(h, self.encoder.norm_in.weight, self.encoder.norm_in.eps)
        h = self.encoder.attention(h).permute(0, 3, 1, 2)
        h = self.encoder.conv_out(h).permute(0, 2, 3, 1)
        return _fp32_rms_norm(h, self.encoder.norm_out.weight, self.encoder.norm_out.eps)

    def _run_spec_dec(self, x: Tensor) -> Tensor:
        h = self.decoder.conv_in(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h = self.decoder.attention(h).permute(0, 3, 1, 2)
        return self.decoder.conv_out(h)

    def _run_down(self, ds: Downsample, x: Tensor) -> Tensor:
        batch, _, bands, _ = x.shape
        h = ds.conv(x.permute(0, 2, 3, 1).flatten(0, 1)).transpose(1, 2)
        h = F.silu(_fp32_rms_norm(ds.proj(h), ds.norm.weight, ds.norm.eps))
        return h.unflatten(0, (batch, bands)).transpose(1, 2)

    def _add_res(self, x: Tensor, res: Tensor) -> Tensor:
        pad = x.shape[1] - res.shape[1]
        return x + (res if pad == 0 else F.pad(res, (0, 0, 0, 0, 0, pad)))

    def forward(self, spec_in: Tensor, features: Tensor, pass_emb: Tensor | None = None) -> Tensor:
        strides = (1, *self.config.strides)
        residuals = [adapter(features[:, ::stride]) for adapter, stride in zip(self.adapters, strides)]
        x = self._run_spec_enc(spec_in)
        if self.is_iterative:
            assert pass_emb is not None
            x = x + pass_emb
        x = self._add_res(x, residuals[0])

        band_cos = getattr(self, f"rope_cos_{self.config.bands}")
        band_sin = getattr(self, f"rope_sin_{self.config.bands}")
        skips: list[Tensor] = []
        stride = 1
        for i, (tb, bb, next_stride, res) in enumerate(
            zip(self.time_blocks, self.band_blocks, self.config.strides, residuals[1:])
        ):
            if next_stride > stride:
                skips.append(x)
                x = self._run_down(self.downsample[len(skips) - 1], x)
            elif next_stride < stride:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
            stride = next_stride
            ln = self._time_lengths[i]
            t_cos = getattr(self, f"rope_cos_{ln}")
            t_sin = getattr(self, f"rope_sin_{ln}")
            batch, frames, bands, _ = x.shape
            x = tb(x.transpose(1, 2).flatten(0, 1), t_cos, t_sin).unflatten(0, (batch, bands)).transpose(1, 2)
            x = bb(x.flatten(0, 1), band_cos, band_sin).unflatten(0, (batch, frames))
            x = self._add_res(x, res)
        return self._run_spec_dec(x)


def _export_module_to_onnx(
    module: nn.Module,
    args: tuple[Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    out_onnx: Path,
    precision: str,
    opset: int = 18,
) -> None:
    out_data = out_onnx.name + ".data"
    for p in (out_onnx, out_onnx.parent / out_data):
        if p.exists():
            p.unlink()

    print(f"  Exporting {out_onnx.name} (opset={opset}, precision={precision})...")
    t0 = time.perf_counter()
    if precision == "fp16":
        # Native mixed FP16/FP32 export: Linear/Conv/MatMul in FP16, while _fp32_rms_norm /
        # _fp32_layer_norm explicitly keep variance/rsqrt/eps reductions in FP32.
        # Avoids onnxconverter_common bugs and 1e-7 constant truncation.
        export_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mod = module.to(device=export_device, dtype=torch.float16).eval()
        exp_args = tuple(a.to(device=export_device, dtype=torch.float16) for a in args)
    else:
        mod = module.float().eval()
        exp_args = tuple(a.float() for a in args)

    tmp_onnx = out_onnx.with_suffix(".raw.onnx")
    if tmp_onnx.exists():
        tmp_onnx.unlink()
    with torch.inference_mode():
        torch.onnx.export(
            mod,
            exp_args,
            str(tmp_onnx),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    # Re-save cleanly with single external-data file to clear the 2 GB protobuf limit.
    onnx_model = onnx.load(str(tmp_onnx), load_external_data=True)
    onnx.save_model(
        onnx_model,
        str(out_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=out_data,
        size_threshold=1024,
    )
    tmp_onnx.unlink(missing_ok=True)
    # Move module back to CPU float32 if caller reuses it for verification.
    module.to(device=torch.device("cpu"), dtype=torch.float32)
    onnx.checker.check_model(str(out_onnx))
    sz_mb = (out_onnx.stat().st_size + (out_onnx.parent / out_data).stat().st_size) / (1024**2)
    print(f"    -> saved {out_onnx.name} + {out_data} ({sz_mb:.1f} MB) in {time.perf_counter()-t0:.1f}s")


def _write_manifest_and_licenses(
    out_dir: Path,
    pack_id: str,
    pack_role: str,
    model_name: str,
    precision: str,
    stems: list[str],
    requires_encoder: str | None = None,
    pass_embeddings_file: str | None = None,
    pass_embeddings_shape: list[int] | None = None,
) -> None:
    spec = MODELS[model_name]
    is_iter = spec.separator.refinement_passes > 0
    inputs = 2 if is_iter else 1
    outputs = spec.separator.stems + (1 if is_iter else 0)
    io_dtype = "float16" if precision == "fp16" else "float32"

    for lic in ("LICENSE", "LICENSE_PupuM2D"):
        src = REPO_ROOT / lic
        if src.is_file():
            shutil.copy2(src, out_dir / lic)

    files = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            files.append({"path": p.name, "bytes": p.stat().st_size, "sha256": _sha256_file(p)})

    manifest = {
        "schema_version": 1,
        "pack_id": pack_id,
        "pack_role": pack_role,
        "requires_encoder_pack_id": requires_encoder,
        "model_variant": model_name,
        "backend_format": f"onnx-{precision}",
        "precision": precision,
        "tensor_layout": "NCHW",
        "min_os": {"windows": "10.0.19045", "macos": "13.0"},
        "min_runtime": {"onnxruntime": "1.22.0", "ep": "directml"},
        "audio": {
            "sample_rate": SEP_SR,
            "encoder_sample_rate": ENC_SR,
            "chunk_len_samples": CHUNK_LEN,
            "hop_samples": HOP_SAMPLES,
            "fade_samples": FADE_SAMPLES,
            "loudest_channel": spec.encoder.loudest_channel,
            "enc_n_fft": ENC_N_FFT,
            "enc_hop": ENC_HOP,
            "n_mels": N_MELS,
            "mel_mean": MEL_MEAN,
            "mel_std": MEL_STD,
            "sep_n_fft": SEP_N_FFT,
            "sep_hop": SEP_HOP,
            "window": "hann",
        },
        "files": files,
    }
    if pack_role in ("encoder", "combined"):
        manifest["input_dtypes"] = {"mel": io_dtype}
        manifest["output_dtypes"] = {"features": io_dtype}
        manifest["model_encoder"] = {"output_layers": spec.separator.feature_layers, "feature_dim": FEATURE_DIM}
    if pack_role in ("separator", "combined"):
        in_dt = {"spec_in": io_dtype, "features": io_dtype}
        if is_iter:
            in_dt["pass_emb"] = io_dtype
        manifest.setdefault("input_dtypes", {}).update(in_dt)
        manifest.setdefault("output_dtypes", {})["masks"] = io_dtype
        manifest["model"] = {
            "is_iterative": is_iter,
            "inputs": inputs,
            "outputs": outputs,
            "refinement_passes": spec.separator.refinement_passes,
            "default_passes": 1,
            "stems": stems,
            "stem_channel_index": {s: i for i, s in enumerate(stems)},
            "pass_embeddings_file": pass_embeddings_file,
            "pass_embeddings_shape": pass_embeddings_shape,
            "pass_embeddings_dtype": "float32" if pass_embeddings_file else None,
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  Wrote {out_dir / 'manifest.json'} ({len(files)} files hashed)")


def _export_dsp_gold_vectors(out_dir: Path, test_song: Path) -> None:
    """Exports real-music DSP gold vectors (44.1 / 48 / 96 kHz) for C++ GoogleTest parity checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav, sr = load_audio(test_song)
    assert sr == SEP_SR
    seg = wav[:, 40 * sr : 40 * sr + CHUNK_LEN].float()

    def save_bin(name: str, t: Tensor) -> dict:
        arr = t.detach().cpu().contiguous().numpy().astype(np.float32)
        p = out_dir / f"{name}.f32"
        arr.tofile(p)
        return {"path": p.name, "shape": list(arr.shape), "bytes": p.stat().st_size, "sha256": _sha256_file(p)}

    meta = {"source_song": test_song.parent.name, "sample_rate": sr, "vectors": {}}
    meta["vectors"]["input_44k1"] = save_bin("input_44k1", seg)
    mono = seg.mean(0, keepdim=True)
    # AudioEncoder.forward uses torchaudio defaults (sinc_interp_hann, width=6, rolloff=0.99)!
    mono_24k = resample(mono, SEP_SR, ENC_SR)
    meta["vectors"]["mono_24k"] = save_bin("mono_24k", mono_24k)
    mel = log_mel_spectrogram(F.pad(mono_24k, (0, max(0, STEP_LENGTH - mono_24k.shape[-1]))))
    meta["vectors"]["log_mel"] = save_bin("log_mel", mel)

    for host_sr in (48000, 96000):
        up = resample(seg[:, : host_sr // host_sr * sr], SEP_SR, host_sr, lowpass_filter_width=64, rolloff=0.95, resampling_method="sinc_interp_kaiser", beta=14.77)
        down = resample(up, host_sr, SEP_SR, lowpass_filter_width=64, rolloff=0.95, resampling_method="sinc_interp_kaiser", beta=14.77)
        meta["vectors"][f"host_{host_sr}_in"] = save_bin(f"host_{host_sr}_in", up)
        meta["vectors"][f"host_{host_sr}_to_44k1"] = save_bin(f"host_{host_sr}_to_44k1", down)

    win = torch.hann_window(SEP_N_FFT)
    spec = torch.stft(seg, SEP_N_FFT, SEP_HOP, window=win, return_complex=True).transpose(1, 2)
    spec_ri = torch.view_as_real(spec).movedim(-1, 0).flatten(0, 1)  # [4, 801, 1025]: [re_L, re_R, im_L, im_R]
    meta["vectors"]["sep_spec_in"] = save_bin("sep_spec_in", spec_ri)
    recon = torch.istft(spec.transpose(1, 2), SEP_N_FFT, SEP_HOP, window=win, length=CHUNK_LEN)
    meta["vectors"]["sep_istft_identity"] = save_bin("sep_istft_identity", recon)

    (out_dir / "gold_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  Exported {len(meta['vectors'])} DSP gold vectors -> {out_dir}")


def _snr_db(ref: Tensor | np.ndarray, est: Tensor | np.ndarray) -> float:
    r = ref.detach().cpu().float().numpy() if isinstance(ref, Tensor) else np.asarray(ref, dtype=np.float32)
    e = est.detach().cpu().float().numpy() if isinstance(est, Tensor) else np.asarray(est, dtype=np.float32)
    num = float(np.sum(r * r))
    den = float(np.sum((r - e) ** 2)) + 1e-12
    return 10.0 * math.log10(num / den)


def _csdr(ref: np.ndarray, est: np.ndarray, sr: int = SEP_SR) -> float | None:
    vals = []
    for s in range(0, ref.shape[0] - sr + 1, sr):
        r, e = ref[s : s + sr], est[s : s + sr]
        rp = float(np.sum(r * r))
        if rp >= 1e-4:
            vals.append(10.0 * math.log10(rp / (float(np.sum((r - e) ** 2)) + 1e-10)))
    return float(np.median(vals)) if vals else None


def verify_pack(
    pack_dir: Path,
    model_name: str,
    weights_dir: str,
    musdb_test: Path,
    n_songs: int = 3,
    encoder_dir: Path | None = None,
) -> None:
    enc_dir = encoder_dir or pack_dir
    manifest = json.loads((pack_dir / "manifest.json").read_text())
    prec = manifest["precision"]
    np_dt = np.float16 if prec == "fp16" else np.float32
    spec = MODELS[model_name]
    enc_pt = load_pretrained(AudioEncoder, spec.encoder, spec.encoder_weights, device=torch.device("cpu"), dtype=torch.float32, weights_dir=weights_dir)
    stems_in_pack = manifest["model"]["stems"]
    stem_key = tuple(stems_in_pack)
    sep_pt = load_pretrained(Separator, spec.separator, spec.separator_weights[stem_key], device=torch.device("cpu"), dtype=torch.float32, weights_dir=weights_dir)
    enc_exp = ExportableEncoder(enc_pt).eval()
    sep_exp = ExportableSeparator(sep_pt).eval()

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    enc_sess = ort.InferenceSession(str(enc_dir / "encoder.onnx"), sess_opts, providers=["CPUExecutionProvider"])
    sep_sess = ort.InferenceSession(str(pack_dir / "separator.onnx"), sess_opts, providers=["CPUExecutionProvider"])

    print(f"\n=== Verifying {pack_dir} ({prec}, enc={enc_dir.name}) via ONNX Runtime CPU ===")
    # 1. Edge cases: pure silence (tests FP32 RMSNorm eps=1e-24!) & high-amplitude (tests sum(x^2)>65504 overflow!)
    for tag, val in (("silence", 0.0), ("high_amp", 10.0)):
        mel_e = np.full((1, 1, ENC_MEL_FRAMES, N_MELS), val, dtype=np_dt)
        feats_e = enc_sess.run(None, {"mel": mel_e})[0]
        assert np.isfinite(feats_e).all(), f"Non-finite encoder output on {tag}!"
        spec_e = np.full((1, 2 * CHANNELS * sep_pt.inputs, SEP_FRAMES, N_FREQS), val, dtype=np_dt)
        feed = {"spec_in": spec_e, "features": feats_e}
        if sep_exp.is_iterative:
            feed["pass_emb"] = np.zeros((1, spec.separator.dim), dtype=np_dt)
        masks_e = sep_sess.run(None, feed)[0]
        assert np.isfinite(masks_e).all(), f"Non-finite separator output on {tag}!"
        print(f"  [OK] Edge case {tag:8s}: 0 NaN/Inf")

    # 2. Real MUSDB18-HQ/test parity + cSDR
    songs = sorted(p for p in musdb_test.iterdir() if p.is_dir())[:n_songs]
    enc_snrs, enc_coss, mask_snrs = [], [], []
    pt_cs, ox_cs = [], []
    win = torch.hann_window(SEP_N_FFT)
    for sd in songs:
        mix, sr = load_audio(sd / "mixture.wav")
        off = min(40 * sr, max(0, mix.shape[1] - CHUNK_LEN))
        seg = mix[:, off : off + CHUNK_LEN].unsqueeze(0)
        with torch.inference_mode():
            # PyTorch reference (AudioEncoder.forward uses torchaudio default sinc_interp_hann!)
            mono = enc_pt._downmix(seg)
            mono_24 = resample(mono, SEP_SR, ENC_SR)
            mel = log_mel_spectrogram(F.pad(mono_24, (0, max(0, STEP_LENGTH - mono_24.shape[-1]))))
            f_ref = enc_pt(seg)
            f_exp = enc_exp(mel.unsqueeze(1))
            assert _snr_db(f_ref, f_exp) > 55.0, f"ExportableEncoder mismatch: {_snr_db(f_ref, f_exp):.2f} dB"

            f_ox = enc_sess.run(None, {"mel": mel.unsqueeze(1).numpy().astype(np_dt)})[0]
            enc_snrs.append(_snr_db(f_ref, f_ox))
            cos = float(F.cosine_similarity(f_ref.flatten(), torch.from_numpy(f_ox.astype(np.float32)).flatten(), dim=0))
            enc_coss.append(cos)

            # Separator 1-pass check
            m_u = seg.unsqueeze(1)
            est_in = (m_u / sep_pt.outputs).expand(-1, sep_pt.outputs, -1, -1) if sep_exp.is_iterative else m_u
            sp = torch.stft(est_in.flatten(0, 2), SEP_N_FFT, SEP_HOP, window=win, return_complex=True).transpose(1, 2).unflatten(0, (1, sep_pt.inputs, CHANNELS))
            spec_in = torch.view_as_real(sp).movedim(-1, 3).flatten(1, 3)
            pass_emb = sep_pt.pass_embedding[0:1] if sep_exp.is_iterative else None
            m_ref = sep_pt._transform(spec_in, [a(f_ref[:, ::s]) for a, s in zip(sep_pt.adapters, (1, *sep_pt.config.strides))], None if pass_emb is None else pass_emb[0])
            m_exp = sep_exp(spec_in, f_ref, pass_emb)
            assert _snr_db(m_ref, m_exp) > 55.0, f"ExportableSeparator mismatch: {_snr_db(m_ref, m_exp):.2f} dB"

            feed = {"spec_in": spec_in.numpy().astype(np_dt), "features": f_ox}
            if sep_exp.is_iterative:
                feed["pass_emb"] = pass_emb.numpy().astype(np_dt)
            m_ox = sep_sess.run(None, feed)[0]
            mask_snrs.append(_snr_db(m_ref, m_ox))

            # Compare target stem cSDR (dereverb has no dry ground-truth stem in MUSDB18-HQ)
            target_stem = "vocals" if "vocals" in manifest["model"]["stem_channel_index"] else manifest["model"]["stems"][0]
            if model_name == "dereverb-v1-Large":
                continue
            gt_v, _ = load_audio(sd / f"{target_stem}.wav")
            gt_v = gt_v[:, off : off + CHUNK_LEN].numpy().T
            v_idx = manifest["model"]["stem_channel_index"][target_stem]

            def reconstruct(masks_arr):
                mt = torch.from_numpy(masks_arr.astype(np.float32)) if isinstance(masks_arr, np.ndarray) else masks_arr.float()
                re, im = mt.unflatten(1, (2, sep_pt.outputs, sep_pt.inputs, CHANNELS)).unbind(1)
                ospec = (torch.complex(re, im) * sp.unsqueeze(1)).sum(2).flatten(0, 2).transpose(1, 2)
                w = torch.istft(ospec, SEP_N_FFT, SEP_HOP, window=win, length=CHUNK_LEN).unflatten(0, (1, sep_pt.outputs, CHANNELS))
                return w[0, v_idx].numpy().T

            c_pt = _csdr(gt_v, reconstruct(m_ref))
            c_ox = _csdr(gt_v, reconstruct(m_ox))
            if c_pt is not None and c_ox is not None:
                pt_cs.append(c_pt)
                ox_cs.append(c_ox)

    print(f"  Encoder  vs PyTorch: SNR={np.mean(enc_snrs):.2f} dB | cos={np.mean(enc_coss):.6f}")
    print(f"  Masks    vs PyTorch: SNR={np.mean(mask_snrs):.2f} dB")
    if pt_cs and ox_cs:
        lbl = "vocals" if "vocals" in manifest["model"]["stem_channel_index"] else manifest["model"]["stems"][0]
        print(f"  {lbl:8s} med-cSDR  : PyTorch={np.median(pt_cs):.2f} dB | ONNX={np.median(ox_cs):.2f} dB | delta={np.median(ox_cs)-np.median(pt_cs):+.3f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export stem-fission models to ONNX (External Data) + manifest v1.")
    parser.add_argument("--model", choices=MODELS, default="v1-Small")
    parser.add_argument("--stem", choices=("vocals", "drums", "bass"), default="vocals", help="for v1-Large only")
    parser.add_argument("--role", choices=("combined", "encoder", "separator"), default="combined")
    parser.add_argument("--requires-encoder", default=None, help="pack_id of shared encoder pack when --role separator")
    parser.add_argument("--encoder-dir", type=Path, default=None, help="directory of shared encoder pack for --verify")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--weights-dir", default="/data/stem-fission")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-songs", type=int, default=3)
    parser.add_argument("--musdb-test", type=Path, default=Path("/data/musdb18hq/test"))
    parser.add_argument("--export-gold", type=Path, help="optional directory for C++ DSP gold test vectors")
    args = parser.parse_args()

    if args.verify_only:
        verify_pack(args.output_dir, args.model, args.weights_dir, args.musdb_test, n_songs=args.verify_songs, encoder_dir=args.encoder_dir)
        return

    spec = MODELS[args.model]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem_key = (args.stem,) if args.model == "v1-Large" else next(iter(spec.separator_weights))
    pe_file, pe_shape = None, None

    if args.role in ("combined", "encoder"):
        enc_pt = load_pretrained(AudioEncoder, spec.encoder, spec.encoder_weights, device=torch.device("cpu"), dtype=torch.float32, weights_dir=args.weights_dir)
        enc_exp = ExportableEncoder(enc_pt).eval()
        dummy_mel = torch.randn(1, 1, ENC_MEL_FRAMES, N_MELS, dtype=torch.float32)
        _export_module_to_onnx(
            enc_exp, (dummy_mel,), ["mel"], ["features"], args.output_dir / "encoder.onnx", args.precision
        )
        del enc_pt, enc_exp

    if args.role in ("combined", "separator"):
        sep_pt = load_pretrained(Separator, spec.separator, spec.separator_weights[stem_key], device=torch.device("cpu"), dtype=torch.float32, weights_dir=args.weights_dir)
        sep_exp = ExportableSeparator(sep_pt).eval()
        dummy_spec = torch.randn(1, 2 * CHANNELS * sep_pt.inputs, SEP_FRAMES, N_FREQS, dtype=torch.float32)
        dummy_feats = torch.randn(1, ENC_FRAMES, spec.separator.feature_layers, FEATURE_DIM, dtype=torch.float32)
        if sep_exp.is_iterative:
            dummy_pe = sep_pt.pass_embedding[0:1].detach().float()
            _export_module_to_onnx(
                sep_exp, (dummy_spec, dummy_feats, dummy_pe), ["spec_in", "features", "pass_emb"], ["masks"],
                args.output_dir / "separator.onnx", args.precision,
            )
            pe_arr = sep_pt.pass_embedding.detach().cpu().float().numpy()
            pe_file = "pass_embeddings.bin"
            pe_arr.tofile(args.output_dir / pe_file)
            pe_shape = list(pe_arr.shape)
        else:
            _export_module_to_onnx(
                sep_exp, (dummy_spec, dummy_feats), ["spec_in", "features"], ["masks"],
                args.output_dir / "separator.onnx", args.precision,
            )
        del sep_pt, sep_exp

    if args.role == "encoder":
        pack_id = f"{args.model.lower()}-encoder-onnx-{args.precision}-v1.0.0"
        manifest_stems: list[str] = []
    elif args.role == "separator":
        pack_id = f"{args.model.lower()}-sep-{args.stem}-onnx-{args.precision}-v1.0.0"
        manifest_stems = list(stem_key)
    else:
        pack_id = f"{args.model.lower()}-onnx-{args.precision}-v1.0.0"
        manifest_stems = list(stem_key)

    _write_manifest_and_licenses(
        args.output_dir, pack_id, args.role, args.model, args.precision, manifest_stems,
        requires_encoder=args.requires_encoder,
        pass_embeddings_file=pe_file, pass_embeddings_shape=pe_shape,
    )

    if args.export_gold:
        songs = sorted(p for p in args.musdb_test.iterdir() if p.is_dir())
        _export_dsp_gold_vectors(args.export_gold, songs[0] / "mixture.wav")

    if args.verify and args.role != "encoder":
        verify_pack(args.output_dir, args.model, args.weights_dir, args.musdb_test, n_songs=args.verify_songs, encoder_dir=args.encoder_dir)


if __name__ == "__main__":
    main()
