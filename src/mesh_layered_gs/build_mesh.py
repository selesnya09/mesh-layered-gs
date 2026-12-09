from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .scene import SceneManifest, load_scene_manifest


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for the local Mesh fallback. "
            "Install with `pip install open3d`."
        ) from exc
    return o3d


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    path = Path(path)
    o3d = _open3d()
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        if "points" in data:
            points = data["points"]
        elif all(key in data for key in ("x", "y", "z")):
            points = np.stack([data["x"], data["y"], data["z"]], axis=-1)
        else:
            raise ValueError(f"{path}: NPZ needs 'points' or x/y/z arrays")
        if "colors" in data:
            colors = data["colors"]
        elif "rgb" in data:
            colors = data["rgb"]
        else:
            colors = None
    elif path.suffix.lower() == ".ply":
        cloud = o3d.io.read_point_cloud(str(path))
        if cloud.is_empty():
            raise ValueError(f"empty point cloud: {path}")
        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors) if cloud.has_colors() else None
    else:
        raise ValueError(f"unsupported point cloud format: {path}")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if colors is not None:
        colors = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
        if len(colors) != len(points):
            raise ValueError(f"{path}: point and color counts differ")
        if colors.max(initial=0.0) > 1.5:
            colors /= 255.0
        colors = colors.clip(0.0, 1.0)
    return points, colors


def collect_manifest_points(
    manifest: SceneManifest, split: str
) -> tuple[np.ndarray, np.ndarray | None]:
    if split == "train":
        ids = manifest.train_ids
    elif split == "test":
        ids = manifest.test_ids
    elif split == "all":
        ids = tuple(manifest.frames)
    else:
        raise ValueError("split must be train, test, or all")
    point_sets = []
    color_sets = []
    for frame_id in ids:
        frame = manifest.get(frame_id)
        if frame.lidar_points is None:
            continue
        points, colors = load_points(frame.lidar_points)
        point_sets.append(points)
        if colors is not None:
            color_sets.append(colors)
    if not point_sets:
        raise ValueError(
            "manifest has no lidar_points; pass --pointcloud explicitly or export them"
        )
    points = np.concatenate(point_sets, axis=0)
    colors = np.concatenate(color_sets, axis=0) if len(color_sets) == len(point_sets) else None
    return points, colors


def rebuild_mesh(
    points: np.ndarray,
    colors: np.ndarray | None,
    output: str | Path,
    *,
    voxel_size_m: float = 0.04,
    outlier_neighbors: int = 20,
    outlier_std_ratio: float = 2.5,
    poisson_depth: int = 9,
    density_quantile: float = 0.02,
) -> Path:
    o3d = _open3d()
    if len(points) < 100:
        raise ValueError("not enough points for Mesh reconstruction")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    if colors is None:
        cloud.colors = o3d.utility.Vector3dVector(
            np.full_like(points, 0.5, dtype=np.float64)
        )
    else:
        cloud.colors = o3d.utility.Vector3dVector(colors)
    if voxel_size_m > 0:
        cloud = cloud.voxel_down_sample(voxel_size_m)
    cloud, _ = cloud.remove_statistical_outlier(
        nb_neighbors=outlier_neighbors, std_ratio=outlier_std_ratio
    )
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size_m * 4, max_nn=40)
    )
    cloud.orient_normals_consistent_tangent_plane(30)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=poisson_depth, linear_fit=True
    )
    if 0 < density_quantile < 1:
        densities = np.asarray(densities)
        cutoff = float(np.quantile(densities, density_quantile))
        mesh.remove_vertices_by_mask(densities < cutoff)
    mesh.compute_vertex_normals()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output), mesh, write_vertex_colors=True)
    return output


def build_from_inputs(
    *,
    output: str | Path,
    manifest: str | Path | None = None,
    split: str = "train",
    pointclouds: Iterable[str | Path] = (),
    **kwargs,
) -> Path:
    points_list = []
    color_list = []
    if manifest is not None:
        points, colors = collect_manifest_points(
            load_scene_manifest(manifest), split
        )
        points_list.append(points)
        if colors is not None:
            color_list.append(colors)
    for path in pointclouds:
        points, colors = load_points(path)
        points_list.append(points)
        if colors is not None:
            color_list.append(colors)
    if not points_list:
        raise ValueError("provide --manifest and/or at least one --pointcloud")
    all_points = np.concatenate(points_list, axis=0)
    all_colors = (
        np.concatenate(color_list, axis=0)
        if len(color_list) == len(points_list)
        else None
    )
    return rebuild_mesh(all_points, all_colors, output, **kwargs)

