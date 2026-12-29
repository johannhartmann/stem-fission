# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rotary position embeddings shared by the encoder and the separator."""

import torch
from torch import Tensor


def rotary_embedding(angles: Tensor) -> Tensor:
    """Returns stacked ``(cos, sin)`` rotation tables of shape ``[length, head_dim / 2, 2]``."""
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def apply_rotary(x: Tensor, rotary: Tensor) -> Tensor:
    """Rotates each pair of adjacent channels of ``x`` [..., length, head_dim]."""
    x0, x1 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rotary.unbind(-1)
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)
