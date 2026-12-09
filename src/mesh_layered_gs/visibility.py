from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


GateMode = Literal["none", "hard", "soft"]


@dataclass(frozen=True)
class VisibilityConfig:
    mode: GateMode = "soft"
    base_margin_m: float = 0.04
    uncertainty_margin_m: float = 0.20
    temperature_m: float = 0.025

    def __post_init__(self) -> None:
        if self.mode not in ("none", "hard", "soft"):
            raise ValueError("visibility.mode must be none, hard, or soft")
        if self.base_margin_m < 0 or self.uncertainty_margin_m < 0:
            raise ValueError("visibility margins must be non-negative")
        if self.temperature_m <= 0:
            raise ValueError("visibility.temperature_m must be positive")


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


def visibility_gate(
    gaussian_depth,
    mesh_depth,
    confidence,
    config: VisibilityConfig,
    *,
    valid_mesh=None,
):
    """Compute a per-Gaussian visibility factor.

    ``mesh_depth`` may contain NaN or inf for pixels without a Mesh hit.
    Such pixels produce a gate of one: an absent Mesh surface carries no
    occlusion evidence.
    """
    gaussian_depth = np.asarray(gaussian_depth, dtype=np.float64)
    mesh_depth = np.asarray(mesh_depth, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    arrays = np.broadcast_arrays(gaussian_depth, mesh_depth, confidence)
    gaussian_depth, mesh_depth, confidence = arrays

    if valid_mesh is None:
        valid_mesh = np.isfinite(mesh_depth) & (mesh_depth > 0)
    valid_mesh = np.asarray(valid_mesh, dtype=bool) & np.isfinite(mesh_depth)
    confidence = np.clip(confidence, 0.0, 1.0)

    if config.mode == "none":
        return np.ones_like(gaussian_depth, dtype=np.float32)

    margin = config.base_margin_m
    if config.mode == "soft":
        margin = margin + (1.0 - confidence) * config.uncertainty_margin_m
        point_depth = mesh_depth + margin - gaussian_depth
        gate = _sigmoid(point_depth / config.temperature_m)
    else:
        gate = (mesh_depth + margin >= gaussian_depth).astype(np.float64)

    gate = np.where(valid_mesh & (confidence > 0), gate, 1.0)
    return gate.astype(np.float32)


def mesh_gate_torch(
    means_world,
    viewmat,
    intrinsics,
    mesh_depth,
    confidence,
    config: VisibilityConfig,
    *,
    far_depth_m: float,
):
    """Project Gaussian centers to screen and sample a cached Mesh buffer.

    The Mesh depth and confidence tensors are fixed inputs. Gradients flow to
    Gaussian centers through the projection, sampled depth, and smooth gate.
    """
    import torch
    import torch.nn.functional as functional

    if config.mode == "none":
        return torch.ones(means_world.shape[0], device=means_world.device)

    if mesh_depth.ndim == 2:
        mesh_depth = mesh_depth.unsqueeze(0).unsqueeze(0)
    if confidence.ndim == 2:
        confidence = confidence.unsqueeze(0).unsqueeze(0)
    if mesh_depth.ndim != 4 or confidence.ndim != 4:
        raise ValueError("mesh buffers must have shape HxW or 1x1xHxW")

    height = mesh_depth.shape[-2]
    width = mesh_depth.shape[-1]
    viewmat = viewmat.to(device=means_world.device, dtype=means_world.dtype)
    intrinsics = intrinsics.to(device=means_world.device, dtype=means_world.dtype)
    mesh_depth = mesh_depth.to(device=means_world.device, dtype=means_world.dtype)
    confidence = confidence.to(
        device=means_world.device, dtype=means_world.dtype
    )

    points_camera = means_world @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = points_camera[:, 2]
    safe_z = torch.where(
        torch.abs(z) > 1e-6, z, torch.full_like(z, float("inf"))
    )
    u = intrinsics[0, 0] * points_camera[:, 0] / safe_z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points_camera[:, 1] / safe_z + intrinsics[1, 2]
    projected = (
        (z > 1e-6)
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )

    valid_mesh = (
        torch.isfinite(mesh_depth)
        & (mesh_depth > 0)
        & (mesh_depth < far_depth_m)
    )
    depth_safe = torch.where(
        valid_mesh, mesh_depth, torch.full_like(mesh_depth, far_depth_m)
    )
    confidence_safe = torch.where(
        valid_mesh, confidence.clamp(0, 1), torch.zeros_like(confidence)
    )
    grid_x = 2.0 * u / max(width - 1, 1) - 1.0
    grid_y = 2.0 * v / max(height - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(1, -1, 1, 2)
    sampled_depth = functional.grid_sample(
        depth_safe, grid, mode="bilinear", padding_mode="border", align_corners=True
    ).reshape(-1)
    sampled_confidence = functional.grid_sample(
        confidence_safe,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).reshape(-1)

    margin = config.base_margin_m + (
        1.0 - sampled_confidence
    ) * config.uncertainty_margin_m
    if config.mode == "soft":
        gate = torch.sigmoid(
            (sampled_depth + margin - z) / config.temperature_m
        )
    else:
        gate = (sampled_depth + margin >= z).to(z.dtype)
    gate = torch.where(projected, gate, torch.ones_like(gate))
    return gate

