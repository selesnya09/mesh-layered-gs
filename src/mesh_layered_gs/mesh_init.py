from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .geometry import normalize, quaternion_wxyz_from_z_axis


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for Mesh sampling. Install with `pip install open3d`."
        ) from exc
    return o3d


def _estimate_tangent_scale(points: np.ndarray) -> float:
    o3d = _open3d()
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    tree = o3d.geometry.KDTreeFlann(cloud)
    distances = []
    for index, point in enumerate(points):
        _, _, squared = tree.search_knn_vector_3d(point, 2)
        if len(squared) > 1:
            distances.append(float(np.sqrt(squared[1])))
    if not distances:
        return 0.03
    return float(np.median(distances))


def sample_mesh_surface(
    mesh_path: str | Path,
    num_points: int,
    *,
    tangent_scale_multiplier: float = 1.25,
    normal_to_tangent_ratio: float = 0.18,
    initial_opacity: float = 0.65,
    residual_fraction: float = 0.0,
    residual_band_m: float = 0.08,
    seed: int = 0,
) -> dict[str, Any]:
    if num_points < 1:
        raise ValueError("num_points must be positive")
    if not 0.0 <= residual_fraction < 1.0:
        raise ValueError("residual_fraction must be in [0, 1)")
    if normal_to_tangent_ratio <= 0:
        raise ValueError("normal_to_tangent_ratio must be positive")
    o3d = _open3d()
    rng = np.random.default_rng(seed)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"Mesh is empty or could not be loaded: {mesh_path}")
    mesh.compute_vertex_normals()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    has_colors = mesh.has_vertex_colors()
    vertex_colors = (
        np.asarray(mesh.vertex_colors, dtype=np.float64)
        if has_colors
        else np.full((len(vertices), 3), 0.5)
    )

    sampled = mesh.sample_points_uniformly(number_of_points=int(num_points))
    points = np.asarray(sampled.points, dtype=np.float64)
    vertex_cloud = o3d.geometry.PointCloud()
    vertex_cloud.points = o3d.utility.Vector3dVector(vertices)
    vertex_tree = o3d.geometry.KDTreeFlann(vertex_cloud)
    nearest_indices = []
    for point in points:
        _, index, _ = vertex_tree.search_knn_vector_3d(point, 1)
        if not index:
            raise RuntimeError("failed to find nearest Mesh vertex")
        nearest_indices.append(index[0])
    nearest_indices = np.asarray(nearest_indices, dtype=np.int64)
    normals = vertex_normals[nearest_indices]
    colors = vertex_colors[nearest_indices]
    good_normals = np.linalg.norm(normals, axis=1) > 1e-8
    normals[~good_normals] = (0.0, 0.0, 1.0)
    normals = normalize(normals)

    tangent_scale = _estimate_tangent_scale(points)
    tangent_scale *= tangent_scale_multiplier
    surface_count = int(round(num_points * (1.0 - residual_fraction)))
    layer_ids = np.zeros(num_points, dtype=np.int64)
    if residual_fraction > 0:
        layer_ids[surface_count:] = 1
        offsets = rng.uniform(-residual_band_m, residual_band_m, num_points)
        offsets[:surface_count] = 0.0
        points = points + normals * offsets[:, None]

    scales = np.tile(
        np.array(
            [tangent_scale, tangent_scale, tangent_scale * normal_to_tangent_ratio],
            dtype=np.float32,
        ),
        (num_points, 1),
    )
    scales[layer_ids == 1] *= np.array([0.75, 0.75, 2.5], dtype=np.float32)
    opacity_logits = np.full(
        num_points,
        np.log(initial_opacity / max(1.0 - initial_opacity, 1e-8)),
        dtype=np.float32,
    )
    return {
        "means": points.astype(np.float32),
        "normals": normals.astype(np.float32),
        "quats": quaternion_wxyz_from_z_axis(normals),
        "scales": np.log(np.maximum(scales, 1e-6)).astype(np.float32),
        "opacity_logits": opacity_logits,
        "colors": colors.astype(np.float32),
        "layer_ids": layer_ids,
        "tangent_scale_m": np.float32(tangent_scale),
    }


def save_initialization(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_initialization(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(Path(path))
    return {key: data[key] for key in data.files}

