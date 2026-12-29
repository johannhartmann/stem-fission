# Inference Optimizations (`perf/triton-fp8`)

This fork adds lossless runtime optimizations plus opt-in fused Triton FP8 (`--precision fp8`) and hybrid FP8-attention + NVFP4-FFN (`--precision nvfp4`) inference kernels and `torch.compile` support (`--compile`), tuned and verified on an **NVIDIA RTX Spark N1X** (Blackwell, `sm_121`, 48 SMs, 120 GB unified memory, `torch 2.16.0+cu132`, `triton 3.9.0`).

Measured hardware roofline on this GPU:
- DRAM copy bandwidth: **219.7 GB/s**
- BF16 `4096³` GEMM: **66.6 TFLOPS**
- FP8 `4096³` GEMM: **134.5 TFLOPS** (`2.02×`)
- NVFP4 `4096³` GEMM (`F.scaled_mm`, `BlockWise1x16` + `SWIZZLE_32_4_4`): **336.3 TFLOPS** (`5.05×` vs. BF16, `2.50×` vs. FP8)

## Usage

```bash
# Fused Triton FP8 kernels (best quality/speed balance)
stem-fission song.wav --model v1-Large --precision fp8 --weights-dir /data/stem-fission

# Fast chunking (8 s chunks, 2 s crossfade, no padding-only chunks): 4.2x faster than highest, +0.05 dB cSDR!
stem-fission song.wav --model v1-Large --precision fp8 --fade 2.0 --no-edge-pad --weights-dir /data/stem-fission

# Fast vocals-only (2 passes loses only ~0.06 dB on vocals)
stem-fission song.wav --model v1-Large --stems vocals --precision fp8 --passes 2 --fade 2.0 --no-edge-pad --weights-dir /data/stem-fission

# Hybrid FP8 attention + native Blackwell NVFP4 FFN (fastest on dereverb & v1-Small highest)
stem-fission vocals.wav --model dereverb-v1-Large --precision nvfp4 --weights-dir /data/stem-fission

# Small model (~16.6x realtime with --fade 2.0 --no-edge-pad on N1X)
stem-fission song.wav --model v1-Small --precision fp8 --fade 2.0 --no-edge-pad --weights-dir /data/stem-fission

# Lossless bf16 with torch.compile
stem-fission song.wav --model v1-Large --precision bf16 --compile --weights-dir /data/stem-fission
```

Python API:

```python
from stem_fission import StemSeparator

separator = StemSeparator.from_pretrained(
    "v1-Large",
    precision="fp8",  # "bf16", "fp8", or "nvfp4"
    compile=False,    # optional torch.compile on separator._transform
    weights_dir="/data/stem-fission",
)
```

## Benchmarks (24 s stereo song, 44.1 kHz, local weights)

| Model (`quality`) | `bf16` | `fp8` (Triton) | `nvfp4` (hybrid) | `fp8` SNR vs. `bf16` | `nvfp4` SNR vs. `bf16` |
|---|---|---|---|---|---|
| `v1-Large` (`medium`) | 41.94 s (0.57× RT) | **14.96 s (1.60× RT)** | ~12–15 s\* | `drums` 37.2, `bass` **57.7**, `other` 44.8 dB | `drums` 26.9, `bass` **48.5**, `other` 34.7 dB |
| `v1-Small` (`medium`) | 2.91 s (8.25× RT) | 1.74 s (13.77× RT) | **1.72 s (13.92× RT)** | `drums` 34.6, `other` 43.8 dB | `drums` 22.7, `other` 37.1 dB |
| `v1-Small` (`highest`) | 6.89 s (3.48× RT) | 4.39 s (5.47× RT) | **3.87 s (6.20× RT)** | `drums` 36.6, `other` 47.6 dB | `drums` 25.3, `other` 40.7 dB |
| `dereverb-v1-Large` (`medium`) | 8.69 s (2.76× RT) | 4.05 s (5.92× RT) | **3.78 s (6.35× RT)** | `vocals` **68.3 dB** | `vocals` **65.0 dB** |

*\* On a single 8 s chunk (`v1-Large` `bass`, 1-pass), hybrid `nvfp4` runs in **567.7 ms** vs. **648.7 ms** for `fp8` (cool GPU), and **620–645 ms** vs. **656–676 ms** under sustained ~80 °C / 32–35 W thermal/power throttling. Standalone FFN microbenchmark: `bf16` **28.20 ms** → `fp8` **11.71 ms** (`2.41×`) → `nvfp4` **8.01 ms** (`3.52×` vs. `bf16`, `1.46×` vs. `fp8`).*

Cold-start weight loading (`--weights-dir`): `mmap=True` without redundant SHA-256 verification reduces load time from **18.25 s → 0.45–0.50 s** (`v1-Large`, cached) and **9.23 s → 3.25 s** (cold) / **0.22 s** (cached, `v1-Small`).

Unit tests: **26/26 passing** (~7.3 s, down from 17.1 s before caching/real RoPE).

### Real-Music Evaluation (`MUSDB18-7s` preview, studio stems)

Evaluated against ground-truth stems from the 7-second `MUSDB18` test preview (`musdb`, 44.1 kHz stereo). Absolute cSDR is lower than the full-length uncompressed `MUSDB18-HQ` paper figure (14.97 dB) because the preview uses AAC-compressed 6.8 s excerpts and `high` uses 2× overlap; the relative deltas between precisions are directly comparable.

**`v1-Large` (`high`, 3 passes, 10 test tracks = 68 s audio):**

| Precision | Time | Speedup | med-cSDR Avg | `vocals` | `drums` | `bass` | `other` | whole-SDR Avg | SNR vs. `bf16` |
|---|---|---|---|---|---|---|---|---|---|
| `bf16` | 416.11 s (0.16× RT) | 1.00× | 11.90 dB | 15.35 | 13.87 | 8.96 | 9.44 | 11.51 dB | — |
| **`fp8`** | **198.42 s (0.34× RT)** | **2.10×** | **11.91 dB (+0.01)** | 15.28 | 13.83 | 8.98 | 9.55 | **11.50 dB (−0.01)** | 29.5–36.8 dB |
| `nvfp4` | **177.94 s (0.38× RT)** | **2.34×** | 11.74 dB (−0.16) | 15.17 | 13.50 | 8.64 | 9.66 | 11.32 dB (−0.19) | 20.0–27.7 dB |

**`v1-Small` (`medium`, all 50 test tracks = 340 s audio):**

| Precision | Time | Speedup | med-cSDR Avg | `vocals` | `drums` | `bass` | `other` | whole-SDR Avg | SNR vs. `bf16` |
|---|---|---|---|---|---|---|---|---|---|
| `bf16` | 79.45 s (4.28× RT) | 1.00× | 11.29 dB | 12.67 | 12.58 | 10.97 | 8.94 | 10.92 dB | — |
| **`fp8`** | **59.43 s (5.72× RT)** | **1.34×** | **11.26 dB (−0.03)** | **12.67** | 12.54 | 10.93 | 8.91 | **10.89 dB (−0.03)** | 30.9–35.8 dB |
| `nvfp4` | 125.18 s (2.72× RT) | 0.63× | 11.06 dB (−0.23) | 12.55 | 12.37 | 10.66 | 8.65 | 10.72 dB (−0.20) | 22.3–26.3 dB |

Recommendation: use **`--precision fp8`** as the default across all models (`+0.01 / −0.03 dB` delta vs. `bf16`). Use **`--precision nvfp4`** only for `v1-Large` (1.12× faster than `fp8` for −0.16 dB med-cSDR) and `dereverb-v1-Large`; avoid `nvfp4` on `v1-Small`, where sustained runs are slower than `fp8`.

### Beyond Quantization: Chunking, Passes & Warm-Start Experiments (`MUSDB18-7s`)

Tested on a 34 s concatenated real `MUSDB18` song (5 test tracks, `fp8`):

| Strategy | Time | RTF | Speedup vs. `highest` | med-cSDR | whole-SDR |
|---|---|---|---|---|---|
| `v1-Small` `pipeline highest` (`8 s, ov=4`) | 11.86 s | 2.87× | 1.00× | 10.90 dB | 8.55 dB |
| `v1-Small` `pipeline high` (`8 s, ov=2`) | 2.99 s | 11.39× | 3.97× | 10.66 dB | 8.44 dB |
| **`v1-Small` `--fade 2.0 --no-edge-pad`** (`hop=6 s`) | **2.05 s** | **16.62×** | **5.79×** | **10.82 dB** | **8.64 dB** |
| `v1-Large` `pipeline highest` (`8 s, ov=4`) | 193.43 s | 0.18× | 1.00× | 12.56 dB | 10.40 dB |
| `v1-Large` `pipeline high` (`8 s, ov=2`) | 98.33 s | 0.35× | 1.97× | 12.48 dB | 10.25 dB |
| **`v1-Large` 3-pass `--fade 2.0 --no-edge-pad`** | **45.90 s** | **0.74×** | **4.21×** | **12.61 dB** (+0.05) | 10.26 dB |
| `v1-Large` 2-pass `--fade 2.0 --no-edge-pad` | 41.95 s | 0.81× | 4.61× | 12.22 dB (`vocals` 16.30 vs 16.36) | 10.10 dB |

What did **not** help (measured and rejected):
- **Longer chunks (`12 / 16 / 24 / 34 s`):** Both models were trained on 8 s windows; beyond 12 s cSDR degraded steeply (`v1-Large`: `12.59 → 11.36 → 10.96 dB`; `34 s` failed with `CUFFT_INTERNAL_ERROR`; `v1-Small`: `10.81 → 9.69 → 9.01 dB`).
- **`v1-Small` warm-start into `v1-Large`:** `v1-Large`'s `pass_embedding` expects its own intermediate error distribution. `Warm 1-pass (1)` (`3.65 s`, `11.04 dB`) and `Warm 2-pass (1,2)` (`6.45 s`, `11.49 dB`) were worse than `Blind 2-pass (0,1)` (`4.22 s`, `11.74 dB`).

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

### Hybrid FP8-attention + NVFP4-FFN (`--precision nvfp4`, `stem_fission/fast_fp8.py`)
- Keeps `QKV`/attention/`out_proj` and `SpectralAttention` unchanged (FP8 / `bf16`) to preserve drum transients, and runs the 4×-wide FFN in native Blackwell **NVFP4** (`1×16` `float8_e4m3fn` block scales + packed `E2M1` via `triton.language.dot_scaled("e2m1", ...)` and single-instruction PTX packing `cvt.rn.satfinite.e2m1x2.f32`).
- **`_rmsnorm_nvfp4_kernel`:** `RMSNorm` + pack straight to NVFP4 (**1.04 ms** vs. 1.30 ms FP8).
- **`_nvfp4_fc1_gelu_kernel`:** `fc1` + bias + tanh-GELU + `1×16` NVFP4 pack directly in registers (**3.94 ms** vs. 5.48 ms FP8, 14.66 ms `bf16`).
- **`_nvfp4_fc2_bias_add_kernel`:** NVFP4 `fc2` + bias + residual add (**3.03 ms** vs. 4.96 ms FP8, 7.90 ms `bf16`).
- Total standalone FFN: **28.20 ms (`bf16`) → 11.71 ms (`fp8`) → 8.01 ms (`nvfp4`, 3.52× vs. `bf16`, 1.46× vs. `fp8`)**.

## Key Empirical Findings (What We Measured & Kept / Rejected)

| Idea | Result | Decision |
|---|---|---|
| Per-tensor FP8 scaling (W8A8) | `drums` SNR dropped to 31.1 dB (slower than rowwise) | Rejected |
| Per-row / `1×128` block FP8 in axial blocks | **2.0–2.8× speedup**, `bass` **57.7 dB**, `vocals` **68.3 dB** SNR | **Kept** (`--precision fp8`) |
| `all_axial` NVFP4 (`qkv`, `out`, `fc1`, `fc2`) | `drums` 3-pass SNR dropped to **13.7 dB** (too noisy) | Rejected |
| Hybrid `FP8`-attn + `NVFP4`-FFN (`--precision nvfp4`) | **3.52× FFN speedup**, `dereverb` **3.78 s / 65.0 dB**, `v1-Large` **568 ms/pass** cool (`bass` 48.5 dB, `drums` 26.9 dB) | **Kept** (`--precision nvfp4`) |
| MXFP4 (`1×32 e8m0`) via `F.scaled_mm` | Unsupported on `sm_121` (B200/B300 only in CUDA) | N/A |
| FP8 SwiGLU in `SpectralDecoder` | Faster (~28 ms vs. 42 ms), but lost **13–20 dB SNR** (`bass` 57.1→43.7 dB, `dereverb` 68.1→47.7 dB) | Rejected (kept lossless `bf16` SwiGLU) |
| Chunk-batching `Separator` (`B=2, 4`) | `v1-Large`: `B=1` 777 ms/chunk vs. `B=2` 813 ms/chunk (L2 thrashing) | Rejected for separator |
| Chunk-batching `AudioEncoder` (`B=4`) | **1.41–1.42× faster encoder** on both `v1-Small` and `v1-Large`, lossless | **Kept** |
| `torch.compile` on `bf16` separator | ~1.2–1.5× faster after compile (with real RoPE), warm-up cost per shape | Kept as opt-in `--compile` |

## Distillation & U-Net Pyramid Experiments (`exp/distill-pyramid`)

This branch adds an optional `--student-ckpt STEM=PATH` loader (auto-inferring `refinement_passes` and symmetric U-Net `strides` from the checkpoint's `state_dict` keys, with `_effective_passes()` capping single-pass students to 1 pass even alongside 3-pass teachers) and evaluates single-pass + U-Net pyramid distillation of `v1-Large` (`vocals`) against the 3-pass teacher.

### Usage

```bash
stem-fission song.wav \
  --model v1-Large \
  --stems vocals \
  --student-ckpt vocals=/data/musdb18hq/distill_vocals/student_single_pyr4_best.pt \
  --precision fp8 \
  --fade 2.0 --no-edge-pad \
  --weights-dir /data/stem-fission
```

Python API: `StemSeparator.from_pretrained(..., student_ckpts={"vocals": path})`.

### Training Setup (Unified-Memory Safe)
- Hardware constraint: shared 120 GB unified memory; training uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, a hard `16.0 GB` CUDA cap (`torch.cuda.set_per_process_memory_fraction`), zero-copy disk-seek WAV slicing, `bf16` activations with `float32` master weights + AdamW, gradient accumulation (`ga=4`), and split gradient checkpointing (`layer.time`, 2-chunk `layer.band`, 200-frame `SpectralAttention`).
- Observed peak memory: **`peak_r = 14.37 GB` / `rss = 17.32 GB`** (`single_pyr4`) and **`peak_r = 14.34 GB` / `rss = 17.11 GB`** (`single_flat`).
- Loss: `0.5 * MR-STFT(pred, gt) + 0.5 * MR-STFT(pred, teacher_3pass)`.
- First attempt at `single_pyr4` with `lr=1e-4` and `batch=1` diverged (`11.49 → 10.55 dB` at step 150) and was stopped; switching to `ga=4`, `lr=2e-5`, and `±2 dB` gain augmentation converged monotonically.

### Results (`MUSDB18-HQ` `vocals`, 24 held-out active 8 s test windows, `fp8`)

| Model | Strides | Eval (`fp8`, incl. encoder/I/O) | Speedup vs. 3-pass | `med-cSDR` | `whole-SDR` |
|---|---|---:|---:|---:|---:|
| Teacher `v1-Large` 3-pass | `(1,1,1,1,1,1,1,1)` | 2200.2 ms/chunk | 1.00× | **15.16 dB** | **15.04 dB** |
| `single_flat` 1-pass (init / best) | `(1,1,1,1,1,1,1,1)` | 1126.4 ms/chunk | 1.95× | 14.55 dB | 14.50 dB |
| `single_pyr4` 1-pass (preview POC, 15 tracks) | `(1,2,4,4,4,4,2,1)` | 468.0 ms/chunk (sep only) | 4.31× | 9.65 dB (from 6.36) | 8.96 dB |
| `single_pyr4` 1-pass (HQ, `opt 100`, `ga=4`) | `(1,2,4,4,4,4,2,1)` | **644.4 ms/chunk** | **3.51×** | **11.63 dB** | **11.20 dB** |

Progression during HQ fine-tuning:
- `single_pyr4` (`bf16` eval, warm-started from `MUSDB18-7s` preview): `init 11.49 / 10.86` → `opt 40: 11.55 / 11.11` → `opt 80: 11.59 / 11.20` → **`opt 100: 11.66 / 11.22 dB`** (still improving, `fp8`: `11.63 / 11.20 dB`, −0.03 dB delta).
- `single_flat` (`bf16` eval, from `v1-Large` pass 0): `init 14.61 / 14.53` → `opt 20: 14.46 / 14.47` → `opt 40: 14.54 / 14.55 dB` (`loss 0.495 → 0.285`).

### End-to-End Full-Song CLI Verification (`AM Contra - Heart Peripheral`, 210.1 s)

Run with `stem-fission --model v1-Large --stems vocals --precision fp8 --fade 2.0 --no-edge-pad` (wall-clock includes model load, batched `AudioEncoder`, and WAV I/O):

| Run | Wall time | RTF | Speedup vs. 3-pass | `med-cSDR` | `whole-SDR` |
|---|---:|---:|---:|---:|---:|
| Teacher `v1-Large` 3-pass | 84.02 s | 2.50× RT | 1.00× | **16.05 dB** | **16.84 dB** |
| **`student_flat` (1-pass)** | **43.41 s** | **4.84× RT** | **1.94×** | **15.59 dB (−0.46)** | **16.39 dB (−0.45)** |
| `student_pyr4` (1-pass) | 35.17 s | 5.97× RT | 2.39× | 12.43 dB (−3.62) | 13.46 dB (−3.38) |

Takeaway: for `vocals` with `v1-Large`, **1-pass flat** (`--passes 1` or `--student-ckpt` flat) already delivers **1.94×** end-to-end speedup (**4.84× RT**) for only **−0.46 dB** vs. 3-pass. On full songs, the pyramid separator (`single_pyr4`) is only **1.23×** faster end-to-end than `single_flat` (35.17 s vs. 43.41 s) because the shared `AudioEncoder`, `SpectralEncoder`/`SpectralDecoder`, and I/O become the dominant cost once the axial transformer shrinks below ~500 ms/chunk. Closing `single_pyr4`'s remaining ~3.2 dB gap would require multi-epoch HQ training well beyond 100 optimizer steps.

Unit tests: **29/29 passing** (CPU-only, ~13.1 s).
