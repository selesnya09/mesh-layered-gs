from __future__ import annotations

import numpy as np


def psnr(prediction: np.ndarray, target: np.ndarray, max_value: float = 1.0) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mse = float(np.mean(np.square(prediction - target)))
    if mse <= 1e-12:
        return float("inf")
    return float(20.0 * np.log10(max_value) - 10.0 * np.log10(mse))


def torch_ssim(prediction, target, window_size: int = 11):
    import torch
    import torch.nn.functional as functional

    if prediction.ndim == 3:
        prediction = prediction.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    padding = window_size // 2
    mu_prediction = functional.avg_pool2d(
        prediction, window_size, stride=1, padding=padding
    )
    mu_target = functional.avg_pool2d(
        target, window_size, stride=1, padding=padding
    )
    prediction_variance = (
        functional.avg_pool2d(
            prediction * prediction, window_size, stride=1, padding=padding
        )
        - mu_prediction.square()
    )
    target_variance = (
        functional.avg_pool2d(
            target * target, window_size, stride=1, padding=padding
        )
        - mu_target.square()
    )
    covariance = (
        functional.avg_pool2d(
            prediction * target, window_size, stride=1, padding=padding
        )
        - mu_prediction * mu_target
    )
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mu_prediction * mu_target + c1) * (
        2 * covariance + c2
    )
    denominator = (mu_prediction.square() + mu_target.square() + c1) * (
        prediction_variance + target_variance + c2
    )
    return (numerator / denominator.clamp_min(1e-12)).mean()


def needle_ratio(
    scales,
    opacities,
    *,
    anisotropy_threshold: float = 8.0,
):
    """Fraction of rendered opacity carried by highly anisotropic Gaussians."""
    import torch

    positive_scales = scales.clamp_min(1e-8)
    anisotropy = positive_scales.max(dim=-1).values / positive_scales.min(
        dim=-1
    ).values
    weights = opacities.clamp_min(0)
    denominator = weights.sum().clamp_min(1e-12)
    numerator = (weights * (anisotropy > anisotropy_threshold)).sum()
    return numerator / denominator


def behind_mesh_opacity_fraction(
    gaussian_depth: np.ndarray,
    mesh_depth: np.ndarray,
    confidence: np.ndarray,
    opacity: np.ndarray,
    *,
    tolerance_m: float = 0.04,
) -> float:
    valid = (
        np.isfinite(mesh_depth)
        & (mesh_depth > 0)
        & (confidence > 0)
        & np.isfinite(gaussian_depth)
    )
    behind = valid & (gaussian_depth > mesh_depth + tolerance_m)
    total = float(np.sum(opacity[valid]))
    if total <= 1e-12:
        return 0.0
    return float(np.sum(opacity[behind]) / total)

