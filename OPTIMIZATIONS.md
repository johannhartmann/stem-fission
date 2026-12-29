# Inference Optimizations (`perf/triton-fp8`)

This fork adds lossless runtime optimizations plus opt-in fused Triton FP8 inference kernels (`--precision fp8`) and `torch.compile` support (`--compile`), tuned and verified on an **NVIDIA RTX Spark N1X** (Blackwell, `sm_121`, 48 SMs, 120 GB unified memory, `torch 2.16.0+cu132`, `triton 3.9.0`).

Measured hardware roofline on this GPU:
- DRAM copy bandwidth: **219.7 GB/s**
- BF16 `4096³` GEMM: **66.6 TFLOPS**
- FP8 `4096³` GEMM: **134.5 TFLOPS** (`2.02×`)

## Usage

```bash
# Fused Triton FP8 kernels (recommended on Hopper/Blackwell GPUs with float8_e4m3fn)
stem-fission song.wav --model v1-Large --precision fp8 --weights-dir /data/stem-fission

# Small model (~13.6x realtime on N1X)
stem-fission song.wav --model v1-Small --precision fp8 --weights-dir /data/stem-fission

# Lossless bf16 with torch.compile
stem-fission song.wav --model v1-Large --precision bf16 --compile --weights-dir /data/stem-fission
```

Python API:

```python
from stem_fission import StemSeparator

separator = StemSeparator.from_pretrained(
    "v1-Large",
    precision="fp8",  # or "bf16"
    compile=False,    # optional torch.compile on separator._transform
    weights_dir="/data/stem-fission",
)
```

## Benchmarks (24 s stereo song, 44.1 kHz, local weights)

| Model (`quality`) | `bf16` | `fp8` (Triton) | Speedup | SNR vs. `bf16` |
|---|---|---|---|---|
| `v1-Large` (`medium`) | 41.94 s (0.57× RT) | **14.96 s (1.60× RT)** | **2.80×** | `drums`: 37.2 dB, `bass`: **57.7 dB**, `other`: 44.8 dB |
| `v1-Small` (`medium`) | 2.90 s (8.28× RT) | **1.77 s (13.58× RT)** | **1.64×** | `drums`: 34.6 dB, `other`: 43.8 dB |
| `v1-Small` (`highest`) | 6.14 s (3.91× RT) | **3.91 s (6.14× RT)** | **1.57×** | `drums`: 36.6 dB, `other`: 47.6 dB |
| `dereverb-v1-Large` (`medium`) | 8.19 s (2.93× RT) | **4.05 s (5.92× RT)** | **2.02×** | `vocals`: **68.3 dB** |

Cold-start weight loading (`--weights-dir`): `mmap=True` without redundant SHA-256 verification reduces load time from **18.25 s → 0.45–0.50 s** (`v1-Large`, cached) and **9.23 s → 3.25 s** (cold) / **0.22 s** (cached, `v1-Small`).

Unit tests: **25/25 passing** (~5.1 s, down from 17.1 s before caching/real RoPE).

## What Changed

### Lossless optimizations (always enabled)
- **`stem_fission/rotary.py`:** Replaced complex-valued RoPE (`torch.polar`, `view_as_complex`, `view_as_real`) with real-valued `(cos, sin)` tables, eliminating TorchInductor complex-op graph breaks and enabling clean `torch.compile`.
- **`stem_fission/encoder.py` & `stem_fission/separator.py`:** Cached `hann_window`, `melscale_fbanks`, and rotary embedding tables per device/shape.
- **`stem_fission/separator.py`:** Unsqueeze the 3D learned attention bias `(H, Q, K)` to 4D `(1, H, Q, K)` so PyTorch dispatches `CUDNN_ATTENTION` instead of falling back to slower `EFFICIENT_ATTENTION` (`dereverb-v1-Large` band attention: **6.93 ms → 4.17 ms**; `SpectralDec`: **20.26 ms → 11.97 ms**; `SpectralEnc`: **19.66 ms → 16.18 ms**).
- **`stem_fission/models.py`:** Local files in `weights_dir` load directly via `torch.load(..., map_location="cpu", weights_only=True, mmap=True)` without re-hashing gigabytes of checkpoints on every invocation (`check_hash=False` by default for local files; hub downloads still verify hashes).
- **`stem_fission/pipeline.py`:**
  - Keep chunk overlap accumulation tensors (`total`, `weight`) on GPU during `_separate_song()` instead of syncing every chunk to CPU.
  - Batch the `AudioEncoder` across up to 4 full-length 8 s chunks on CUDA (**~1.41× faster encoder** on both `v1-Small` and `v1-Large`) while keeping the `Separator` at `batch=1` to avoid L2 cache thrashing.

### Fused Triton FP8 kernels (`--precision fp8`, `stem_fission/fast_fp8.py`)
- **`_rmsnorm_gate_fp8_kernel` (`num_warps=1`):** Fuses `RMSNorm`, the sigmoid attention gate projection, and dynamic per-row FP8 quantization into one pass (**1.26 ms** vs. 2.48 ms at `num_warps=4`).
- **`_fp8_gemm_qkv_rope_kernel`:** Fuses the QKV FP8 GEMM, RoPE rotation, and split/transpose directly into `[B, H, L, HD]` (eliminates the 630 MB intermediate QKV tensor and ~102 ms standalone RoPE kernel per pass).
- **`_gated_row_fp8_from_bhld_kernel`:** Reads SDPA output directly from `[B, H, L, HD]`, applies the sigmoid gate, and performs dynamic per-row FP8 quantization.
- **`_fp8_gemm_bias_gelu_blockscale_fp8_kernel`:** Fuses `fc1` + bias + exact GELU + dynamic `1×128` block-wise FP8 scaling in registers so the 4×-wide intermediate (840 MB in `bf16`) never touches DRAM (**5.48 ms** vs. 14.66 ms `bf16`).
- **`_fp8_gemm_blockscale_bias_add_kernel`:** Block-scaled `fc2` and `out_proj` FP8 GEMMs with fused bias and strided residual addition (avoids `.contiguous()` copies across axial transposes).
- **Backend-tuned axial SDPA:** Uses `FLASH_ATTENTION` for long time sequences (`L > 256`: **5.90 ms** vs. 6.34 ms default) and `CUDNN_ATTENTION` for band sequences (`L <= 256`: **3.53 ms** vs. 3.77 ms default, and 4D-bias `dereverb` band attention: **3.79 ms** vs. 6.93 ms).
- **`TritonSpectralAttention`:**
  - Uses `_flash_attn_bias_fwd_kernel` (`stride_qb=0`, no query broadcast copy) for the learned-bias cross-attention (**1.97×–2.22× faster** attention kernel; whole module: `SpectralEnc` **43.64 → 29.87 ms**, `SpectralDec` **60.52 → 52.74 ms**).
  - Uses a **lossless `bf16` fused SwiGLU kernel** (`_swiglu_bf16_kernel`) for the spectral FFN rather than FP8.

## Key Empirical Findings (What We Measured & Kept / Rejected)

| Idea | Result | Decision |
|---|---|---|
| Per-tensor FP8 scaling (W8A8) | `drums` SNR dropped to 31.1 dB (slower than rowwise) | Rejected |
| Per-row / `1×128` block FP8 in axial blocks | **2.0–2.8× speedup**, `bass` **57.7 dB**, `vocals` **68.3 dB** SNR | **Kept** |
| FP8 SwiGLU in `SpectralDecoder` | Faster (~28 ms vs. 42 ms), but lost **13–20 dB SNR** (`bass` 57.1→43.7 dB, `dereverb` 68.1→47.7 dB) | Rejected (kept lossless `bf16` SwiGLU) |
| Chunk-batching `Separator` (`B=2, 4`) | `v1-Large`: `B=1` 777 ms/chunk vs. `B=2` 813 ms/chunk (L2 thrashing) | Rejected for separator |
| Chunk-batching `AudioEncoder` (`B=4`) | **1.41–1.42× faster encoder** on both `v1-Small` and `v1-Large`, lossless | **Kept** |
| `torch.compile` on `bf16` separator | ~1.2–1.5× faster after compile (with real RoPE), warm-up cost per shape | Kept as opt-in `--compile` |
