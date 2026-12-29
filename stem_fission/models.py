# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The released models and their weights."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from urllib.error import HTTPError

import torch
from torch import nn

from stem_fission.encoder import EncoderConfig
from stem_fission.separator import SeparatorConfig

WEIGHTS_URL = "https://huggingface.co/facebook/stem-fission/resolve/main"

Module = TypeVar("Module", bound=nn.Module)


@dataclass(frozen=True)
class Model:
    """A released model.

    Attributes:
        stems: Names of the stems, in the order they are returned.
        encoder: Configuration of the audio encoder.
        encoder_weights: Checkpoint of the audio encoder.
        separator: Configuration shared by the model's separators.
        separator_weights: Checkpoint of each separator, keyed by its output stems in order.
        residual: Stem computed as the input minus every separated stem, if any.
        extend_edges: Whether songs are extended by reflection beyond both ends.
        default_quality: Quality setting used unless another one is chosen.
    """

    stems: tuple[str, ...]
    encoder: EncoderConfig
    encoder_weights: str
    separator: SeparatorConfig
    separator_weights: dict[tuple[str, ...], str]
    residual: str | None = None
    extend_edges: bool = True
    default_quality: str = "highest"


MODELS = {
    "v1-Large": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1280, depth=32),
        encoder_weights="stem-fission-v1-Large-encoder-8045edcd.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            refinement_passes=3,
        ),
        separator_weights={
            ("vocals",): "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            ("drums",): "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ("bass",): "stem-fission-v1-Large-bass-ebeedc44.pt",
        },
        residual="other",
    ),
    "v1-Small": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1024, depth=24),
        encoder_weights="stem-fission-v1-Small-encoder-da2aaa09.pt",
        separator=SeparatorConfig(
            stems=4,
            dim=384,
            heads=6,
            bands=128,
            spectral_dim=128,
            spectral_heads=4,
            feature_layers=25,
            strides=(1, 2, 4, 8, 8, 4, 2, 1),
            conv_kernel=9,
            value_gain=True,
        ),
        separator_weights={
            ("drums", "bass", "other", "vocals"): "stem-fission-v1-Small-separator-967e9642.pt",
        },
        default_quality="medium",
    ),
    "dereverb-v1-Large": Model(
        stems=("vocals", "reverb"),
        encoder=EncoderConfig(dim=1280, depth=32, loudest_channel=True),
        encoder_weights="stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            value_gain=True,
            band_bias=True,
        ),
        separator_weights={("vocals",): "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"},
        residual="reverb",
        extend_edges=False,
    ),
}


def infer_separator_config(base: SeparatorConfig, state: dict[str, torch.Tensor]) -> SeparatorConfig:
    """Infers ``refinement_passes`` and symmetric U-Net ``strides`` from a separator checkpoint."""
    from dataclasses import replace

    passes = int(state["pass_embedding"].shape[0]) if "pass_embedding" in state else 0
    adapter_indices = {int(k.split(".")[1]) for k in state if k.startswith("adapters.")}
    n_layers = (max(adapter_indices) if adapter_indices else len(base.strides))
    ds_indices = {int(k.split(".")[1]) for k in state if k.startswith("downsample.")}
    levels = len(ds_indices)
    strides = tuple(2 ** min(i, n_layers - 1 - i, levels) for i in range(n_layers))
    return replace(base, strides=strides, refinement_passes=passes)


def load_separator_checkpoint(
    base: SeparatorConfig,
    path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Loads a local (possibly distilled/pyramid) separator checkpoint, inferring its config."""
    from stem_fission.separator import Separator

    ckpt_path = Path(path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    config = infer_separator_config(base, state)
    with torch.device("meta"):
        model = Separator(config)
    model.load_state_dict({name: tensor.to(device, dtype) for name, tensor in state.items()}, assign=True)
    return model.eval().requires_grad_(False)


def load_pretrained(
    module: type[Module],
    config: EncoderConfig | SeparatorConfig,
    weights: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    weights_dir: str | Path | None = None,
    check_hash: bool = False,
) -> Module:
    """Builds ``module(config)`` with released weights, downloading them if they are not in ``weights_dir``."""
    local_path = None if weights_dir is None else Path(weights_dir) / weights
    if local_path is not None and local_path.is_file() and not check_hash:
        state = torch.load(local_path, map_location="cpu", weights_only=True, mmap=True)
    else:
        try:
            state = torch.hub.load_state_dict_from_url(
                f"{WEIGHTS_URL}/{weights}",
                model_dir=None if weights_dir is None else str(weights_dir),
                map_location="cpu",
                check_hash=True,
                weights_only=True,
            )
        except HTTPError as error:
            if error.code in (401, 403):
                error.add_note(
                    f"Access denied for {weights}. Automatic downloads are anonymous. "
                    "If you have access, download the weights with the hf CLI and point "
                    "--weights-dir (weights_dir in Python) to the directory containing them."
                )
            raise
    with torch.device("meta"):
        model = module(config)
    model.load_state_dict({name: tensor.to(device, dtype) for name, tensor in state.items()}, assign=True)
    return model.eval().requires_grad_(False)
