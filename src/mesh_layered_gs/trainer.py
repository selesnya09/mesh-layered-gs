from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .config import CameraIntrinsics, ExperimentConfig
from .geometry import c2w_to_viewmat
from .mesh_depth import load_mesh_depth, render_mesh_depth, save_mesh_depth
from .mesh_init import load_initialization, sample_mesh_surface, save_initialization
from .metrics import needle_ratio, psnr, torch_ssim
from .scene import Frame, SceneManifest, load_scene_manifest
from .visibility import mesh_gate_torch


@dataclass
class GaussianParameters:
    means: object
    quats: object
    log_scales: object
    opacity_logits: object
    color_logits: object
    layer_ids: object

    def named(self):
        return {
            "means": self.means,
            "quats": self.quats,
            "log_scales": self.log_scales,
            "opacity_logits": self.opacity_logits,
            "color_logits": self.color_logits,
        }


def _torch_and_gsplat():
    try:
        import torch
        from gsplat import rasterization
    except ImportError as exc:
        raise RuntimeError(
            "Training requires PyTorch and gsplat. Install the CUDA PyTorch wheel "
            "for the host driver, then run `pip install gsplat`."
        ) from exc
    return torch, rasterization


def _safe_frame_name(frame_id: str) -> str:
    return frame_id.replace("/", "_").replace("\\", "_")


def _scaled_camera(
    manifest: SceneManifest, scale: float
) -> tuple[CameraIntrinsics, np.ndarray]:
    camera = manifest.intrinsics.scaled(scale)
    return camera, camera.matrix()


def _mesh_depth_path(directory: Path, frame_id: str) -> Path:
    return directory / f"{_safe_frame_name(frame_id)}.npz"


def prepare_mesh_depth_cache(
    config: ExperimentConfig,
    *,
    overwrite: bool = False,
    frame_ids: Iterable[str] | None = None,
) -> int:
    manifest = load_scene_manifest(config.resolve_path(config.scene.manifest))
    camera, intrinsics = _scaled_camera(manifest, config.scene.image_scale)
    ids = list(frame_ids) if frame_ids is not None else list(manifest.frames)
    cache = config.resolve_path(config.mesh.depth_cache)
    mesh_path = config.resolve_path(config.mesh.path)
    written = 0
    for index, frame_id in enumerate(ids, start=1):
        output = _mesh_depth_path(cache, frame_id)
        if output.is_file() and not overwrite:
            continue
        frame = manifest.get(frame_id)
        depth, confidence = render_mesh_depth(
            mesh_path=mesh_path,
            c2w=frame.c2w,
            intrinsics=intrinsics,
            width=camera.width,
            height=camera.height,
            far_depth_m=config.mesh.far_depth_m,
        )
        save_mesh_depth(output, depth, confidence)
        written += 1
        print(f"[mesh-depth] {index}/{len(ids)} {frame_id} -> {output}")
    return written


def initialize_gaussians(
    config: ExperimentConfig, *, overwrite: bool = False
) -> Path:
    path = config.run_dir / "initialization.npz"
    if path.is_file() and not overwrite:
        return path
    data = sample_mesh_surface(
        config.resolve_path(config.mesh.path),
        config.gaussians.num_points,
        tangent_scale_multiplier=config.gaussians.tangent_scale_multiplier,
        normal_to_tangent_ratio=config.gaussians.normal_to_tangent_ratio,
        initial_opacity=config.gaussians.initial_opacity,
        residual_fraction=config.gaussians.residual_fraction,
        residual_band_m=config.gaussians.residual_band_m,
        seed=config.training.seed,
    )
    save_initialization(path, data)
    return path


def load_rgb_frame(
    frame: Frame, camera: CameraIntrinsics, device
):
    import torch

    image = Image.open(frame.image).convert("RGB")
    image = image.resize((camera.width, camera.height), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).to(device)


class GaussianTrainer:
    def __init__(
        self,
        config: ExperimentConfig,
        manifest: SceneManifest,
        initialization: dict[str, np.ndarray],
    ) -> None:
        torch, rasterization = _torch_and_gsplat()
        self.torch = torch
        self.rasterization = rasterization
        self.config = config
        self.manifest = manifest
        self.camera, self.intrinsics = _scaled_camera(
            manifest, config.scene.image_scale
        )
        if config.training.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available to PyTorch")
        self.device = torch.device(config.training.device)

        def tensor(values):
            return torch.nn.Parameter(
                torch.from_numpy(np.asarray(values, dtype=np.float32)).to(
                    self.device
                )
            )

        colors = np.clip(initialization["colors"], 1e-4, 1.0 - 1e-4)
        self.model = GaussianParameters(
            means=tensor(initialization["means"]),
            quats=tensor(initialization["quats"]),
            log_scales=tensor(initialization["scales"]),
            opacity_logits=tensor(initialization["opacity_logits"]),
            color_logits=tensor(np.log(colors / (1.0 - colors))),
            layer_ids=torch.from_numpy(initialization["layer_ids"]).to(self.device),
        )
        training = config.training
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [self.model.means],
                    "lr": training.learning_rate_means,
                },
                {
                    "params": [self.model.quats],
                    "lr": training.learning_rate_quats,
                },
                {
                    "params": [self.model.log_scales],
                    "lr": training.learning_rate_scales,
                },
                {
                    "params": [self.model.opacity_logits],
                    "lr": training.learning_rate_opacities,
                },
                {
                    "params": [self.model.color_logits],
                    "lr": training.learning_rate_colors,
                },
            ],
            eps=1e-15,
        )
        self.depth_cache = config.resolve_path(config.mesh.depth_cache)
        self._depth_memory: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _mesh_buffers(self, frame: Frame, *, allow_compute: bool):
        if frame.frame_id not in self._depth_memory:
            path = _mesh_depth_path(self.depth_cache, frame.frame_id)
            if not path.is_file():
                if not allow_compute:
                    raise FileNotFoundError(
                        f"missing Mesh depth cache {path}; run mlgs-mesh-depth"
                    )
                depth, confidence = render_mesh_depth(
                    self.config.resolve_path(self.config.mesh.path),
                    frame.c2w,
                    self.intrinsics,
                    self.camera.width,
                    self.camera.height,
                    self.config.mesh.far_depth_m,
                )
                save_mesh_depth(path, depth, confidence)
            self._depth_memory[frame.frame_id] = load_mesh_depth(path)
        depth, confidence = self._depth_memory[frame.frame_id]
        if depth.shape != (self.camera.height, self.camera.width):
            raise ValueError(
                f"Mesh cache resolution {depth.shape} does not match scaled camera "
                f"{(self.camera.height, self.camera.width)}"
            )
        return depth, confidence

    def render_frame(self, frame: Frame):
        torch = self.torch
        viewmat = torch.from_numpy(c2w_to_viewmat(frame.c2w).astype(np.float32)).to(
            self.device
        )
        intrinsics = torch.from_numpy(self.intrinsics.astype(np.float32)).to(
            self.device
        )
        base_opacity = torch.sigmoid(self.model.opacity_logits)
        gate = torch.ones_like(base_opacity)
        if self.config.visibility.mode != "none":
            depth, confidence = self._mesh_buffers(frame, allow_compute=False)
            gate = mesh_gate_torch(
                self.model.means,
                viewmat,
                intrinsics,
                torch.from_numpy(depth),
                torch.from_numpy(confidence),
                self.config.visibility,
                far_depth_m=self.config.mesh.far_depth_m,
            )
        opacity = base_opacity * gate
        quats = torch.nn.functional.normalize(self.model.quats, dim=-1)
        scales = torch.exp(self.model.log_scales)
        colors = torch.sigmoid(self.model.color_logits)
        outputs = self.rasterization(
            means=self.model.means,
            quats=quats,
            scales=scales,
            opacities=opacity,
            colors=colors,
            viewmats=viewmat[None],
            Ks=intrinsics[None],
            width=self.camera.width,
            height=self.camera.height,
            render_mode="RGB",
            sh_degree=None,
        )
        if not isinstance(outputs, (tuple, list)):
            raise RuntimeError("unexpected gsplat rasterization return type")
        rendered = outputs[0]

        if rendered.ndim == 4:
          rendered = rendered[0]

        if rendered.ndim != 3:
          raise RuntimeError(f"unexpected rendered shape: {rendered.shape}")

        # 新版 gsplat 通常返回 HWC；旧版可能返回 CHW
        if rendered.shape[-1] == 3:
          pass
        elif rendered.shape[0] == 3:
          rendered = rendered.permute(1, 2, 0)
        else:
          raise RuntimeError(f"cannot infer rendered layout: {rendered.shape}")

        rendered = rendered.clamp(0, 1)
        return rendered, {
            "base_opacity": base_opacity,
            "gate": gate,
            "opacity": opacity,
            "scales": scales,
        }

    def train(self) -> dict[str, float]:
        torch = self.torch
        training = self.config.training
        train_frames = [self.manifest.get(frame_id) for frame_id in self.manifest.train_ids]
        if not train_frames:
            raise ValueError("training split is empty")
        history = []
        start = time.time()
        for iteration in range(1, training.iterations + 1):
            frame = random.choice(train_frames)
            target = load_rgb_frame(frame, self.camera, self.device)
            predicted, _ = self.render_frame(frame)
            predicted_nchw = predicted.permute(2, 0, 1)[None]
            target_nchw = target[None]
            l1 = torch.abs(predicted_nchw - target_nchw).mean()
            ssim = torch_ssim(predicted_nchw, target_nchw)
            ssim_loss = 1.0 - ssim
            loss = (1.0 - training.ssim_weight) * l1 + training.ssim_weight * ssim_loss
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if iteration % training.log_interval == 0 or iteration == 1:
                elapsed = time.time() - start
                record = {
                    "iteration": iteration,
                    "loss": float(loss.detach()),
                    "l1": float(l1.detach()),
                    "ssim": float(ssim.detach()),
                    "seconds": elapsed,
                }
                history.append(record)
                print(
                    f"[train] {iteration}/{training.iterations} "
                    f"loss={record['loss']:.5f} l1={record['l1']:.5f} "
                    f"ssim={record['ssim']:.4f} elapsed={elapsed:.1f}s"
                )
            if iteration % 1000 == 0:
                self.save_checkpoint(self.config.run_dir / "checkpoint.pt")
        self.save_checkpoint(self.config.run_dir / "model.pt")
        evaluation = self.evaluate()
        result = {
            "mean_psnr": evaluation["mean_psnr"],
            "mean_ssim": evaluation["mean_ssim"],
            "needle_ratio": evaluation["needle_ratio"],
            "train_seconds": time.time() - start,
            "visibility_mode": self.config.visibility.mode,
        }
        with (self.config.run_dir / "metrics.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump({"summary": result, "test": evaluation, "history": history}, handle, indent=2)
        return result

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {name: value.detach().cpu() for name, value in self.model.named().items()}
        data["layer_ids"] = self.model.layer_ids.detach().cpu()
        self.torch.save(data, path)

    def evaluate(self) -> dict:
        at_eval = self.torch.no_grad()
        test_records = []
        render_directory = self.config.run_dir / "test_renders"
        render_directory.mkdir(parents=True, exist_ok=True)
        with at_eval:
            for frame_id in self.manifest.test_ids:
                frame = self.manifest.get(frame_id)
                predicted, state = self.render_frame(frame)
                target = load_rgb_frame(frame, self.camera, self.device)
                predicted_np = predicted.detach().cpu().numpy()
                target_np = target.permute(1, 2, 0).detach().cpu().numpy()
                ssim = float(
                    torch_ssim(
                        predicted.permute(2, 0, 1)[None],
                        target[None],
                    ).detach()
                )
                record = {
                    "frame_id": frame_id,
                    "psnr": psnr(predicted_np, target_np),
                    "ssim": ssim,
                    "gate_mean": float(state["gate"].mean().detach()),
                    "gate_suppressed_fraction": float(
                        (state["gate"] < 0.5).float().mean().detach()
                    ),
                }
                test_records.append(record)
                image = Image.fromarray(
                    (predicted_np * 255.0).clip(0, 255).astype(np.uint8)
                )
                image.save(render_directory / f"{_safe_frame_name(frame_id)}.png")
        needle = float(
            needle_ratio(
                self.torch.exp(self.model.log_scales).detach(),
                self.torch.sigmoid(self.model.opacity_logits).detach(),
            )
        )
        return {
            "mean_psnr": float(np.mean([item["psnr"] for item in test_records])),
            "mean_ssim": float(np.mean([item["ssim"] for item in test_records])),
            "needle_ratio": needle,
            "frames": test_records,
        }


def train_experiment(config: ExperimentConfig) -> dict[str, float]:
    torch, _ = _torch_and_gsplat()
    random.seed(config.training.seed)
    np.random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)
        torch.backends.cudnn.benchmark = True
    run_dir = config.resolve_path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_scene_manifest(config.resolve_path(config.scene.manifest))
    initialization_path = initialize_gaussians(config)
    initialization = load_initialization(initialization_path)
    trainer = GaussianTrainer(config, manifest, initialization)
    return trainer.train()

