from __future__ import annotations

import numpy as np


def normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    array = np.asarray(vector)
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norm, eps)


def c2w_to_viewmat(c2w: np.ndarray) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"c2w must have shape (4, 4), got {c2w.shape}")
    return np.linalg.inv(c2w)


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"matrix must have shape (4, 4), got {matrix.shape}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def world_to_camera(points_world: np.ndarray, viewmat: np.ndarray) -> np.ndarray:
    return transform_points(viewmat, points_world)


def project_camera_points(points_camera: np.ndarray, intrinsics: np.ndarray):
    points_camera = np.asarray(points_camera, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if points_camera.ndim != 2 or points_camera.shape[1] != 3:
        raise ValueError("points_camera must have shape (N, 3)")
    z = points_camera[:, 2]
    safe_z = np.where(np.abs(z) > 1e-12, z, np.inf)
    u = intrinsics[0, 0] * points_camera[:, 0] / safe_z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points_camera[:, 1] / safe_z + intrinsics[1, 2]
    return u, v, z


def pixel_ray_directions(
    intrinsics: np.ndarray, width: int, height: int
) -> np.ndarray:
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    xs = (np.arange(width, dtype=np.float64) + 0.5 - intrinsics[0, 2])
    ys = (np.arange(height, dtype=np.float64) + 0.5 - intrinsics[1, 2])
    xs = xs / intrinsics[0, 0]
    ys = ys / intrinsics[1, 1]
    xx, yy = np.meshgrid(xs, ys)
    # The z component is exactly one, so ray parameter t equals camera z depth.
    return np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)


def make_world_rays(
    c2w: np.ndarray, intrinsics: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    c2w = np.asarray(c2w, dtype=np.float64)
    directions_camera = pixel_ray_directions(intrinsics, width, height)
    directions_world = directions_camera @ c2w[:3, :3].T
    origins_world = np.broadcast_to(c2w[:3, 3], directions_world.shape)
    return origins_world.astype(np.float32), directions_world.astype(np.float32)


def quaternion_wxyz_from_z_axis(normals: np.ndarray) -> np.ndarray:
    """Return rotations that map local +z to each supplied unit normal."""
    normals = normalize(np.asarray(normals, dtype=np.float64))
    quaternions = np.empty((len(normals), 4), dtype=np.float32)
    for index, normal in enumerate(normals):
        dot = float(np.clip(normal[2], -1.0, 1.0))
        if dot < -0.999999:
            quaternions[index] = (0.0, 1.0, 0.0, 0.0)
            continue
        cross = np.array([-normal[1], normal[0], 0.0])
        quaternion = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
        norm = np.linalg.norm(quaternion)
        quaternions[index] = quaternion / max(norm, 1e-12)
    return quaternions

