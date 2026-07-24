"""Reusable neural-network components for TALON."""

from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class ProjectionHead(nn.Module):
    """Project a sequence of features with two pointwise convolutions."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
        )

    def forward(self, features: Tensor) -> Tensor:
        features = features.permute(0, 2, 1)
        features = self.head(features)
        return features.permute(0, 2, 1)


def _create_causal_attention_mask(
    input_shape: Tuple[int, int],
    attention_mask: Tensor,
    device: torch.device,
) -> Tensor:
    batch_size, sequence_length = input_shape
    sequence_ids = torch.arange(sequence_length, device=device)
    causal_mask = (
        sequence_ids[None, None, :].repeat(batch_size, sequence_length, 1)
        <= sequence_ids[None, :, None]
    )
    causal_mask = causal_mask.to(attention_mask.dtype)

    if causal_mask.shape[2] < attention_mask.shape[1]:
        prefix_length = attention_mask.shape[1] - causal_mask.shape[2]
        prefix_mask = torch.ones(
            (batch_size, sequence_length, prefix_length),
            device=device,
            dtype=causal_mask.dtype,
        )
        causal_mask = torch.cat((prefix_mask, causal_mask), dim=-1)

    return causal_mask[:, None, :, :] * attention_mask[:, None, None, :]


def get_extended_attention_mask(
    attention_mask: Tensor,
    input_shape: Tuple[int, int],
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    is_decoder: bool = False,
) -> Tensor:
    """Convert a token mask into the additive mask expected by attention layers."""

    target_device = attention_mask.device if device is None else device
    target_dtype = torch.float32 if dtype is None else dtype

    if attention_mask.dim() == 3:
        extended_mask = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        if is_decoder:
            extended_mask = _create_causal_attention_mask(
                input_shape, attention_mask, target_device
            )
        else:
            extended_mask = attention_mask[:, None, None, :]
    else:
        raise ValueError(
            "attention_mask must have rank 2 or 3; "
            f"received shape {tuple(attention_mask.shape)}"
        )

    extended_mask = extended_mask.to(device=target_device, dtype=target_dtype)
    return (1.0 - extended_mask) * torch.finfo(target_dtype).min
