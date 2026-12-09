from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import make_world_rays


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for Mesh depth. Install with `pip install open3d`."
        ) from exc
    return o3d


def render_mesh_depth(
    mesh_path: str | Path,
    c2w: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    far_depth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Render first-hit camera-z depth and a basic geometry-confidence map."""
    o3d = _open3d()
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"Mesh is empty or could not be loaded: {mesh_path}")
    mesh.compute_triangle_normals()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    origins, directions = make_world_rays(c2w, intrinsics, width, height)
    rays = np.concatenate([origins, directions], axis=1)
    ray_tensor = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
    result = scene.cast_rays(ray_tensor)
    t_hit = result["t_hit"].numpy().reshape(height, width)
    valid = np.isfinite(t_hit) & (t_hit > 0) & (t_hit < far_depth_m)
    depth = np.where(valid, t_hit, np.inf).astype(np.float32)
    confidence = estimate_depth_confidence(depth, valid)
    return depth, confidence


def estimate_depth_confidence(
    depth: np.ndarray, valid: np.ndarray, edge_scale_m: float = 0.04
) -> np.ndarray:
    """Estimate confidence from local depth support and depth continuity.

    This is deliberately independent of color. The output is a conservative
    fallback; a TSDF/VDBFusion weight map or per-vertex confidence map can
    replace it without changing the gate.
    """
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(depth)
    if edge_scale_m <= 0:
        raise ValueError("edge_scale_m must be positive")

    differences = []
    support = np.zeros_like(depth, dtype=np.float64)
    for axis, shift in ((1, 1), (1, -1), (0, 1), (0, -1)):
        neighbor = np.roll(depth, shift, axis=axis)
        neighbor_valid = np.roll(valid, shift, axis=axis)
        if axis == 1:
            if shift > 0:
                neighbor_valid[:, 0] = False
            else:
                neighbor_valid[:, -1] = False
        else:
            if shift > 0:
                neighbor_valid[0, :] = False
            else:
                neighbor_valid[-1, :] = False
        both = valid & neighbor_valid
        support += both
        difference = np.where(both, np.abs(depth - neighbor), 0.0)
        differences.append(difference)

    edge = np.maximum.reduce(differences) if differences else np.zeros_like(depth)
    local_support = support / 4.0
    continuity = np.exp(-np.square(edge / edge_scale_m))
    confidence = np.where(valid, continuity * local_support, 0.0)
    return confidence.clip(0.0, 1.0).astype(np.float32)


def save_mesh_depth(
    path: str | Path, depth: np.ndarray, confidence: np.ndarray
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, depth=depth, confidence=confidence)


def load_mesh_depth(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(path))
    depth = np.asarray(data["depth"], dtype=np.float32)
    confidence = np.asarray(data["confidence"], dtype=np.float32)
    if depth.shape != confidence.shape:
        raise ValueError("Mesh depth and confidence shapes differ")
    return depth, confidence

