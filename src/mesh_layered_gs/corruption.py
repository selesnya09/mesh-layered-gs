from __future__ import annotations

from pathlib import Path

import numpy as np


def corrupt_mesh_buffer(
    depth: np.ndarray,
    confidence: np.ndarray,
    *,
    mode: str,
    magnitude_m: float,
    hole_ratio: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply controlled Mesh-depth corruptions for ablation experiments."""
    rng = np.random.default_rng(seed)
    depth = np.asarray(depth, dtype=np.float32).copy()
    confidence = np.asarray(confidence, dtype=np.float32).copy()
    valid = np.isfinite(depth) & (depth > 0)
    if mode == "none":
        return depth, confidence
    if mode == "noise":
        noise = rng.normal(0.0, magnitude_m, depth.shape).astype(np.float32)
        depth[valid] += noise[valid]
    elif mode == "bias":
        depth[valid] += magnitude_m
    elif mode == "holes":
        drops = valid & (rng.random(depth.shape) < hole_ratio)
        depth[drops] = np.inf
        confidence[drops] = 0.0
    else:
        raise ValueError("mode must be none, noise, bias, or holes")
    if hole_ratio > 0 and mode != "holes":
        drops = valid & (rng.random(depth.shape) < hole_ratio)
        depth[drops] = np.inf
        confidence[drops] = 0.0
    return depth, confidence


def corrupt_cache_directory(
    input_directory: str | Path,
    output_directory: str | Path,
    *,
    mode: str,
    magnitude_m: float,
    hole_ratio: float = 0.0,
    seed: int = 0,
) -> int:
    input_directory = Path(input_directory)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in sorted(input_directory.glob("*.npz")):
        data = np.load(path)
        depth, confidence = corrupt_mesh_buffer(
            data["depth"],
            data["confidence"],
            mode=mode,
            magnitude_m=magnitude_m,
            hole_ratio=hole_ratio,
            seed=seed + written,
        )
        np.savez_compressed(
            output_directory / path.name,
            depth=depth,
            confidence=confidence,
        )
        written += 1
    return written

