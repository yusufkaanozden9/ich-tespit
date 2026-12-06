"""Batch augmentation on the GPU (channel-count agnostic)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gpu_augment(x: torch.Tensor, rot_deg: float = 15.0, scale: tuple[float, float] = (0.9, 1.1),
                shift: float = 0.06, hflip_p: float = 0.5, contrast: float = 0.1) -> torch.Tensor:
    """x: (B, C, H, W) float in [0, 1]. Same random transform for all channels of a sample,
    so neighbouring slices / windows stay aligned."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(rot_deg)
    sc = torch.empty(B, device=dev).uniform_(*scale)
    flip = torch.where(torch.rand(B, device=dev) < hflip_p, -1.0, 1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * shift * 2
    ty = (torch.rand(B, device=dev) * 2 - 1) * shift * 2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if contrast > 0:
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * contrast
        x = (x * c).clamp(0, 1)
    return x
