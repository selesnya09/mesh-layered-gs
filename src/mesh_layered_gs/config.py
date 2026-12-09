from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, scale: float) -> "CameraIntrinsics":
        if scale <= 0:
            raise ValueError("image scale must be positive")
        return CameraIntrinsics(
            width=round(self.width * scale),
            height=round(self.height * scale),
            fx=self.fx * scale,
            fy=self.fy * scale,
            cx=self.cx * scale,
            cy=self.cy * scale,
        )

    def matrix(self):
        import numpy as np

        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SceneConfig:
    manifest: Path
    image_scale: float


@dataclass(frozen=True)
class MeshConfig:
    path: Path
    depth_cache: Path
    far_depth_m: float
    confidence_edge_scale_m: float


@dataclass(frozen=True)
class GaussianConfig:
    num_points: int
    tangent_scale_multiplier: float
    normal_to_tangent_ratio: float
    initial_opacity: float
    residual_fraction: float
    residual_band_m: float


@dataclass(frozen=True)
class TrainingConfig:
    iterations: int
    learning_rate_means: float
    learning_rate_scales: float
    learning_rate_quats: float
    learning_rate_opacities: float
    learning_rate_colors: float
    ssim_weight: float
    seed: int
    device: str
    log_interval: int


@dataclass(frozen=True)
class ExperimentConfig:
    scene: SceneConfig
    mesh: MeshConfig
    gaussians: GaussianConfig
    visibility: Any
    training: TrainingConfig
    run_dir: Path
    root: Path

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.root / path).resolve()


def _require(mapping: dict[str, Any], key: str) -> Any:
    try:
        return mapping[key]
    except KeyError as exc:
        raise ValueError(f"missing config key: {key}") from exc


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    import yaml

    from .visibility import VisibilityConfig

    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("experiment config must contain a mapping")

    scene = _require(data, "scene")
    mesh = _require(data, "mesh")
    gaussians = _require(data, "gaussians")
    visibility = _require(data, "visibility")
    training = _require(data, "training")
    output = _require(data, "output")
    root = config_path.parent.parent

    return ExperimentConfig(
        root=root,
        scene=SceneConfig(
            manifest=Path(_require(scene, "manifest")),
            image_scale=float(scene.get("image_scale", 1.0)),
        ),
        mesh=MeshConfig(
            path=Path(_require(mesh, "path")),
            depth_cache=Path(_require(mesh, "depth_cache")),
            far_depth_m=float(mesh.get("far_depth_m", 30.0)),
            confidence_edge_scale_m=float(
                mesh.get("confidence_edge_scale_m", 0.04)
            ),
        ),
        gaussians=GaussianConfig(
            num_points=int(_require(gaussians, "num_points")),
            tangent_scale_multiplier=float(
                gaussians.get("tangent_scale_multiplier", 1.25)
            ),
            normal_to_tangent_ratio=float(
                gaussians.get("normal_to_tangent_ratio", 0.18)
            ),
            initial_opacity=float(gaussians.get("initial_opacity", 0.65)),
            residual_fraction=float(gaussians.get("residual_fraction", 0.0)),
            residual_band_m=float(gaussians.get("residual_band_m", 0.08)),
        ),
        visibility=VisibilityConfig(
            mode=str(_require(visibility, "mode")),
            base_margin_m=float(visibility.get("base_margin_m", 0.04)),
            uncertainty_margin_m=float(
                visibility.get("uncertainty_margin_m", 0.20)
            ),
            temperature_m=float(visibility.get("temperature_m", 0.025)),
        ),
        training=TrainingConfig(
            iterations=int(_require(training, "iterations")),
            learning_rate_means=float(
                training.get("learning_rate_means", 1.6e-4)
            ),
            learning_rate_scales=float(
                training.get("learning_rate_scales", 5e-3)
            ),
            learning_rate_quats=float(training.get("learning_rate_quats", 1e-3)),
            learning_rate_opacities=float(
                training.get("learning_rate_opacities", 2.5e-2)
            ),
            learning_rate_colors=float(
                training.get("learning_rate_colors", 2.5e-3)
            ),
            ssim_weight=float(training.get("ssim_weight", 0.2)),
            seed=int(training.get("seed", 0)),
            device=str(training.get("device", "cuda")),
            log_interval=int(training.get("log_interval", 50)),
        ),
        run_dir=Path(_require(output, "run_dir")),
    )

