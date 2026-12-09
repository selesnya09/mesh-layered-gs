from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import CameraIntrinsics


@dataclass(frozen=True)
class Frame:
    frame_id: str
    image: Path
    c2w: np.ndarray
    lidar_points: Path | None = None


@dataclass(frozen=True)
class SceneManifest:
    root: Path
    name: str
    intrinsics: CameraIntrinsics
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    frames: dict[str, Frame]

    def get(self, frame_id: str) -> Frame:
        try:
            return self.frames[frame_id]
        except KeyError as exc:
            raise KeyError(f"unknown frame id: {frame_id}") from exc

    def validate(self) -> None:
        all_ids = set(self.train_ids) | set(self.test_ids)
        if not all_ids:
            raise ValueError("manifest has no train or test frames")
        if not self.train_ids:
            raise ValueError("manifest training split is empty")
        if not self.test_ids:
            raise ValueError("manifest test split is empty")
        if set(self.train_ids) & set(self.test_ids):
            raise ValueError("train and test splits must not overlap")
        missing = all_ids - set(self.frames)
        if missing:
            raise ValueError(f"split references unknown frames: {sorted(missing)}")
        for frame_id in all_ids:
            frame = self.frames[frame_id]
            if not frame.image.is_file():
                raise FileNotFoundError(frame.image)
            if frame.c2w.shape != (4, 4):
                raise ValueError(f"{frame_id}: c2w must have shape (4, 4)")


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _frame_from_mapping(root: Path, item: dict[str, Any]) -> Frame:
    c2w = np.asarray(item["c2w"], dtype=np.float64)
    return Frame(
        frame_id=str(item["id"]),
        image=_resolve(root, item["image"]),
        c2w=c2w,
        lidar_points=(
            _resolve(root, item["lidar_points"]) if "lidar_points" in item else None
        ),
    )


def load_scene_manifest(path: str | Path) -> SceneManifest:
    manifest_path = Path(path).resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    root = manifest_path.parent
    camera = data["camera"]
    intrinsics = CameraIntrinsics(
        width=int(camera["width"]),
        height=int(camera["height"]),
        fx=float(camera["fx"]),
        fy=float(camera["fy"]),
        cx=float(camera["cx"]),
        cy=float(camera["cy"]),
    )
    frames = [_frame_from_mapping(root, item) for item in data["frames"]]
    frame_map = {frame.frame_id: frame for frame in frames}
    if len(frame_map) != len(frames):
        raise ValueError("frame ids must be unique")
    splits = data["splits"]
    result = SceneManifest(
        root=root,
        name=str(data.get("name", manifest_path.stem)),
        intrinsics=intrinsics,
        train_ids=tuple(str(value) for value in splits["train"]),
        test_ids=tuple(str(value) for value in splits["test"]),
        frames=frame_map,
    )
    result.validate()
    return result


def write_scene_manifest(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)

