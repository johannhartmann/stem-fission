# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Separation of whole songs."""

from collections.abc import Iterable
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor

from stem_fission.encoder import AudioEncoder
from stem_fission.models import MODELS, load_pretrained, load_separator_checkpoint
from stem_fission.separator import CHANNELS, SAMPLE_RATE, Separator

CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks that cover each sample.
QUALITY = {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)}


class StemSeparator:
    """Separates songs of any length into stems.

    A song is cut into overlapping 8-second chunks that are separated one at a time
    and cross-faded back together.

    Attributes:
        stems: Names of the stems returned by :meth:`separate`.
        passes: Refinement passes per chunk. Only v1-Large refines its estimates.
        overlap: Number of chunks that cover each sample.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        separators: dict[tuple[str, ...], Separator],
        stems: Iterable[str],
        *,
        residual: str | None = None,
        extend_edges: bool = True,
        passes: int = 1,
        overlap: int = 2,
        fade_seconds: float | None = None,
    ) -> None:
        self.encoder = encoder
        self.separators = separators
        self.stems = tuple(stems)
        self.residual = residual
        self.extend_edges = extend_edges
        self.passes = passes
        self.overlap = overlap
        self.fade_seconds = fade_seconds

    @classmethod
    def from_pretrained(
        cls,
        model: str = "v1-Large",
        *,
        stems: Iterable[str] | None = None,
        quality: str | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        weights_dir: str | Path | None = None,
        precision: str | None = None,
        compile: bool = False,
        passes: int | None = None,
        fade_seconds: float | None = None,
        extend_edges: bool | None = None,
        student_ckpts: dict[str, str | Path] | None = None,
    ) -> "StemSeparator":
        """Loads a released model, downloading its weights on first use.

        Args:
            model: One of ``MODELS``: "v1-Large", "v1-Small" or "dereverb-v1-Large".
            stems: Stems to separate, by default all that the model supports.
            quality: "medium", "high" or "highest", from fastest to best. Defaults to "medium"
                for v1-Small and to "highest" for the other models.
            device: Defaults to CUDA when it is available and to the CPU otherwise.
            dtype: Defaults to bfloat16 on CUDA and to float32 otherwise.
            weights_dir: Directory that holds the weights or that they are downloaded to,
                by default PyTorch's hub directory.
            precision: Optional shortcut: "bf16" (default on CUDA), "fp8" (fused Triton
                FP8 separator blocks), or "nvfp4" (hybrid FP8 attention + NVFP4 FFN).
            compile: If True, compiles each separator's ``_transform`` with ``torch.compile``.
            passes: Optional override for the number of iterative refinement passes (e.g. 2).
            fade_seconds: Optional crossfade width in seconds for 8 s chunks (e.g. 2.0 sets
                hop=6 s, eliminating redundant 50-75% overlap with comparable cSDR).
            extend_edges: Optional override for reflection edge padding (False avoids extra
                padding-only chunks at song boundaries).
            student_ckpts: Optional mapping from single stem name (e.g. ``"vocals"``) to a
                local distilled/pyramid separator checkpoint path. Its ``strides`` and
                ``refinement_passes`` are inferred automatically from the checkpoint.
        """
        spec = MODELS[model]
        default_passes, overlap = QUALITY[spec.default_quality if quality is None else quality]
        if passes is not None:
            if passes < 1:
                raise ValueError(f"passes must be >= 1, got {passes}")
            default_passes = passes
        if fade_seconds is not None and not (0.0 <= fade_seconds < CHUNK_LENGTH / SAMPLE_RATE):
            raise ValueError(
                f"fade_seconds must be in [0, {CHUNK_LENGTH / SAMPLE_RATE}), got {fade_seconds}"
            )
        stems = spec.stems if stems is None else tuple(stems)
        if not stems:
            raise ValueError("stems must name at least one stem")
        if unknown := set(stems) - set(spec.stems):
            raise ValueError(f"{model} separates {', '.join(spec.stems)}, not {', '.join(sorted(unknown))}")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if precision in ("fp8", "nvfp4"):
            if device.type != "cuda":
                raise ValueError(f"precision={precision!r} requires a CUDA device")
            dtype = dtype or torch.bfloat16
        elif precision == "bf16":
            dtype = dtype or torch.bfloat16
        elif precision is not None:
            raise ValueError(f"unsupported precision {precision!r}, expected 'bf16', 'fp8' or 'nvfp4'")
        else:
            dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)

        student_ckpts = dict(student_ckpts) if student_ckpts else {}
        if bad := set(student_ckpts) - {names[0] for names in spec.separator_weights if len(names) == 1}:
            raise ValueError(
                f"student_ckpts only supports single-stem separators of {model}, not {', '.join(sorted(bad))}"
            )
        load = partial(load_pretrained, device=device, dtype=dtype, weights_dir=weights_dir)
        encoder = load(AudioEncoder, spec.encoder, spec.encoder_weights)
        separators = {}
        for names, weights in spec.separator_weights.items():
            if spec.residual in stems or not set(names).isdisjoint(stems):
                if len(names) == 1 and names[0] in student_ckpts:
                    separators[names] = load_separator_checkpoint(
                        spec.separator, student_ckpts[names[0]], device=device, dtype=dtype
                    )
                else:
                    separators[names] = load(Separator, spec.separator, weights)
        if passes is None and separators and student_ckpts:
            max_sep_passes = max(
                (getattr(getattr(sep, "config", None), "refinement_passes", 0) or 1)
                for sep in separators.values()
            )
            default_passes = min(default_passes, max_sep_passes)
        if precision == "fp8":
            from stem_fission.fast_fp8 import convert_separator_to_fp8

            for separator in separators.values():
                convert_separator_to_fp8(separator)
        elif precision == "nvfp4":
            from stem_fission.fast_fp8 import convert_separator_to_nvfp4

            for separator in separators.values():
                convert_separator_to_nvfp4(separator)
        if compile:
            for separator in separators.values():
                separator._transform = torch.compile(separator._transform, mode="default")
        return cls(
            encoder,
            separators,
            stems,
            residual=spec.residual,
            extend_edges=spec.extend_edges if extend_edges is None else extend_edges,
            passes=default_passes,
            overlap=overlap,
            fade_seconds=fade_seconds,
        )

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @torch.inference_mode()
    def separate(self, waveform: Tensor, sample_rate: int) -> dict[str, Tensor]:
        """Separates ``waveform`` [channels, samples] into stereo stems of the same length and sample rate.

        Mono input is treated as stereo with two equal channels.
        """
        if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or waveform.shape[1] == 0:
            raise ValueError(f"expected a mono or stereo waveform [channels, samples], got {list(waveform.shape)}")
        waveform = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
        estimates = self._separate_song(self._resample(waveform, sample_rate, SAMPLE_RATE))
        stems = {}
        for stem, estimate in estimates.items():
            estimate = self._resample(estimate, SAMPLE_RATE, sample_rate)
            stems[stem] = F.pad(estimate, (0, waveform.shape[1] - estimate.shape[1]))  # pads or trims
        if self.residual in self.stems:
            stems[self.residual] = waveform - sum(stems.values())
        return {stem: stems[stem] for stem in self.stems}

    def _resample(self, waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
        if source_rate == target_rate:
            return waveform
        return torchaudio.functional.resample(
            waveform.to(self.device),
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        ).cpu()

    def _separate_song(self, mixture: Tensor) -> dict[str, Tensor]:
        """Separates ``mixture`` [channels, samples] at ``SAMPLE_RATE`` into stems of the same shape."""
        samples = mixture.shape[-1]
        if self.fade_seconds is not None:
            fade = int(self.fade_seconds * SAMPLE_RATE)
            hop = max(1, CHUNK_LENGTH - fade)
        else:
            fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
            hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.extend_edges and samples > 2 * margin else 0
        if self.extend_edges:
            starts = [*range(0, padding + samples, hop)]  # chunks that start after the song hold only padding
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop)]
            if not starts or starts[-1] != last:
                starts.append(last)
        mixture = F.pad(mixture, (padding, padding), mode="reflect").to(self.device)

        names = [stem for stems in self.separators for stem in stems]
        total = torch.zeros(len(names), *mixture.shape, device=self.device)
        weight = torch.zeros(mixture.shape[-1], device=self.device)

        # Batch the audio encoder across full-length chunks (lossless, ~1.4x faster encoder);
        # keep separators at batch=1 for optimal L2 locality.
        full_indices = [i for i, start in enumerate(starts) if start + CHUNK_LENGTH <= mixture.shape[-1]]
        enc_batch = 4 if self.device.type == "cuda" else 1
        precomputed: dict[int, Tensor] = {}
        if len(full_indices) > 1 and enc_batch > 1:
            for off in range(0, len(full_indices), enc_batch):
                group = full_indices[off : off + enc_batch]
                batch_chunks = torch.stack([mixture[:, starts[i] : starts[i] + CHUNK_LENGTH] for i in group])
                batch_feats = self.encoder(batch_chunks)
                if batch_feats is not None:
                    for j, idx in enumerate(group):
                        precomputed[idx] = batch_feats[j : j + 1]

        for idx, start in enumerate(starts):
            end = min(start + CHUNK_LENGTH, mixture.shape[-1])
            window = self._window(end - start, first=start == 0, last=end == mixture.shape[-1], fade=fade)
            estimates = window * self._separate_chunk(mixture[:, start:end], features=precomputed.get(idx))
            total[..., start:end] += estimates
            weight[start:end] += window
        separated = (total / weight)[..., padding : padding + samples].cpu()
        return dict(zip(names, separated))

    def _window(self, length: int, first: bool, last: bool, fade: int | None = None) -> Tensor:
        """Weights of a chunk, which fades in and out except at the ends of the song."""
        if fade is None:
            fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
        window = torch.ones(length, device=self.device)
        if fade > 0 and not first:
            window[:fade] = torch.linspace(0, 1, fade, device=self.device)[:length]
        if fade > 0 and not last:
            window[length - fade :] = torch.linspace(1, 0, fade, device=self.device)
        return window

    def _separate_chunk(self, chunk: Tensor, features: Tensor | None = None) -> Tensor:
        """Separates ``chunk`` [channels, samples] into [stems, channels, samples]."""
        samples = chunk.shape[-1]
        chunk = chunk.unsqueeze(0)
        if features is None:
            features = self.encoder(chunk)
        mode = "reflect" if self.extend_edges and samples > CHUNK_LENGTH // 2 else "constant"
        chunk = F.pad(chunk, (0, CHUNK_LENGTH - samples), mode=mode)
        estimates = [
            separator(chunk, features, self._effective_passes(separator))
            for separator in self.separators.values()
        ]
        return torch.cat(estimates, dim=1)[0, ..., :samples]

    def _effective_passes(self, separator: Separator) -> int:
        cfg = getattr(separator, "config", None)
        if cfg is None or cfg.refinement_passes <= 0:
            return self.passes
        return min(self.passes, cfg.refinement_passes)
