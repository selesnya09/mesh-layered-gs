from __future__ import annotations

import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PoseSample:
    timestamp_ns: int
    c2w: np.ndarray


@dataclass(frozen=True)
class CloudSample:
    timestamp_ns: int
    points: np.ndarray
    colors: np.ndarray | None


@dataclass(frozen=True)
class ImageSample:
    timestamp_ns: int
    image: np.ndarray


def quaternion_xyzw_to_matrix(
    x: float, y: float, z: float, w: float
) -> np.ndarray:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_message_to_c2w(message) -> np.ndarray:
    pose = message.pose.pose if hasattr(message.pose, "pose") else message.pose
    position = pose.position
    orientation = pose.orientation
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = quaternion_xyzw_to_matrix(
        orientation.x,
        orientation.y,
        orientation.z,
        orientation.w,
    )
    c2w[:3, 3] = (position.x, position.y, position.z)
    return c2w


def header_timestamp_ns(message) -> int:
    stamp = message.header.stamp
    seconds = int(getattr(stamp, "sec", getattr(stamp, "secs", 0)))
    nanoseconds = int(
        getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0))
    )
    return seconds * 1_000_000_000 + nanoseconds


def message_timestamp_ns(message, bag_timestamp_ns: int) -> int:
    header_timestamp = header_timestamp_ns(message)
    return header_timestamp if header_timestamp > 0 else int(bag_timestamp_ns)


def decode_image(message) -> np.ndarray:
    if message.__class__.__name__ == "CompressedImage":
        image = Image.open(BytesIO(bytes(message.data))).convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    height = int(message.height)
    width = int(message.width)
    encoding = str(message.encoding).lower()
    row_step = int(message.step)
    data = np.frombuffer(message.data, dtype=np.uint8)
    rows = data.reshape(height, row_step)
    channels = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "mono8": 1,
        "8uc1": 1,
    }.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported image encoding: {message.encoding}")
    pixels = rows[:, : width * channels].reshape(height, width, channels)
    if channels == 1:
        return np.repeat(pixels, 3, axis=2)
    if encoding.startswith("bgr"):
        pixels = pixels[:, :, [2, 1, 0]]
    elif encoding.startswith("bgra"):
        pixels = pixels[:, :, [2, 1, 0]]
    else:
        pixels = pixels[:, :, :3]
    return np.ascontiguousarray(pixels, dtype=np.uint8)


_POINT_TYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def decode_pointcloud2(message) -> tuple[np.ndarray, np.ndarray | None]:
    fields = list(message.fields)
    field_names = {field.name for field in fields}
    if not {"x", "y", "z"}.issubset(field_names):
        raise ValueError("PointCloud2 does not contain x/y/z fields")
    formats = []
    offsets = []
    names = []
    for field in fields:
        if field.datatype not in _POINT_TYPES:
            raise ValueError(f"unsupported PointCloud2 datatype: {field.datatype}")
        names.append(field.name)
        formats.append(_POINT_TYPES[field.datatype])
        offsets.append(int(field.offset))
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": int(message.point_step),
        }
    )
    raw = np.frombuffer(message.data, dtype=np.uint8)
    width = int(message.width)
    height = int(message.height)
    point_step = int(message.point_step)
    row_step = int(message.row_step)
    if row_step == width * point_step:
        records = np.frombuffer(raw, dtype=dtype, count=width * height)
    else:
        records = np.ndarray(
            shape=(height, width),
            dtype=dtype,
            buffer=raw,
            strides=(row_step, point_step),
        ).reshape(-1)
    points = np.stack(
        [records["x"], records["y"], records["z"]], axis=-1
    ).astype(np.float64)
    colors = None
    color_name = "rgb" if "rgb" in field_names else "rgba" if "rgba" in field_names else None
    if color_name is not None:
        packed = np.asarray(records[color_name])
        if packed.dtype.kind == "f":
            packed = packed.astype(np.float32).view(np.uint32)
        else:
            packed = packed.astype(np.uint32)
        red = ((packed >> 16) & 255).astype(np.float32) / 255.0
        green = ((packed >> 8) & 255).astype(np.float32) / 255.0
        blue = (packed & 255).astype(np.float32) / 255.0
        colors = np.stack([red, green, blue], axis=-1)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if colors is not None:
        colors = colors[valid]
    return points, colors


def _nearest_index(sorted_times: np.ndarray, timestamp: int) -> int:
    index = int(np.searchsorted(sorted_times, timestamp))
    candidates = [value for value in (index - 1, index) if 0 <= value < len(sorted_times)]
    if not candidates:
        return -1
    return min(candidates, key=lambda value: abs(int(sorted_times[value]) - timestamp))


def _collect_topic(reader, topic: str):
    connections = [connection for connection in reader.connections if connection.topic == topic]
    if not connections:
        raise ValueError(f"topic not found: {topic}")
    return list(reader.messages(connections=connections))


def export_bag(
    bag: str | Path,
    output: str | Path,
    *,
    image_topic: str,
    pose_topic: str,
    cloud_topic: str | None,
    camera: dict[str, float],
    pose_to_camera: np.ndarray | None = None,
    max_delta_ns: int = 30_000_000,
    cloud_every: int = 1,
    test_ratio: float = 0.2,
    guard_frames: int = 10,
    allow_missing_cloud: bool = False,
) -> Path:
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise RuntimeError("install optional bag dependencies: pip install rosbags") from exc

    pose_to_camera = (
        np.eye(4, dtype=np.float64)
        if pose_to_camera is None
        else np.asarray(pose_to_camera, dtype=np.float64)
    )
    if pose_to_camera.shape != (4, 4):
        raise ValueError("pose_to_camera must have shape (4, 4)")
    output = Path(output).resolve()
    images_dir = output / "images"
    clouds_dir = output / "lidar"
    images_dir.mkdir(parents=True, exist_ok=True)
    clouds_dir.mkdir(parents=True, exist_ok=True)

    poses = []
    images = []
    clouds = []
    with AnyReader([Path(bag)]) as reader:
        for connection, timestamp, rawdata in _collect_topic(reader, pose_topic):
            message = reader.deserialize(rawdata, connection.msgtype)
            c2w = pose_message_to_c2w(message) @ pose_to_camera
            poses.append(PoseSample(message_timestamp_ns(message, timestamp), c2w))
        for connection, timestamp, rawdata in _collect_topic(reader, image_topic):
            message = reader.deserialize(rawdata, connection.msgtype)
            images.append(
                ImageSample(
                    message_timestamp_ns(message, timestamp),
                    decode_image(message),
                )
            )
        if cloud_topic is not None:
            try:
                cloud_messages = _collect_topic(reader, cloud_topic)
            except ValueError:
                if allow_missing_cloud:
                    cloud_messages = []
                else:
                    raise
            for connection, timestamp, rawdata in cloud_messages:
                message = reader.deserialize(rawdata, connection.msgtype)
                points, colors = decode_pointcloud2(message)
                clouds.append(
                    CloudSample(
                        message_timestamp_ns(message, timestamp),
                        points,
                        colors,
                    )
                )

    poses.sort(key=lambda item: item.timestamp_ns)
    images.sort(key=lambda item: item.timestamp_ns)
    clouds.sort(key=lambda item: item.timestamp_ns)
    pose_times = np.asarray([item.timestamp_ns for item in poses], dtype=np.int64)
    cloud_times = np.asarray([item.timestamp_ns for item in clouds], dtype=np.int64)
    if len(poses) == 0 or len(images) == 0:
        raise ValueError("no poses or images were decoded")

    frames = []
    for index, image_sample in enumerate(images):
        pose_index = _nearest_index(pose_times, image_sample.timestamp_ns)
        if pose_index < 0 or abs(int(pose_times[pose_index]) - image_sample.timestamp_ns) > max_delta_ns:
            continue
        frame_id = f"{index:06d}"
        image_path = images_dir / f"{frame_id}.png"
        Image.fromarray(image_sample.image).save(image_path)
        lidar_relative = None
        if len(clouds) and index % cloud_every == 0:
            cloud_index = _nearest_index(cloud_times, image_sample.timestamp_ns)
            if (
                cloud_index >= 0
                and abs(int(cloud_times[cloud_index]) - image_sample.timestamp_ns)
                <= max_delta_ns
            ):
                cloud = clouds[cloud_index]
                lidar_path = clouds_dir / f"{frame_id}.npz"
                arrays = {"points": cloud.points.astype(np.float32)}
                if cloud.colors is not None:
                    arrays["colors"] = cloud.colors.astype(np.float32)
                np.savez_compressed(lidar_path, **arrays)
                lidar_relative = str(lidar_path.relative_to(output))
        frames.append(
            {
                "id": frame_id,
                "image": str(image_path.relative_to(output)),
                "c2w": poses[pose_index].c2w.tolist(),
                **({"lidar_points": lidar_relative} if lidar_relative else {}),
            }
        )

    count = len(frames)
    if count == 0:
        raise ValueError("no synchronized image/pose pairs were found")
    split_at = max(1, int(math.floor(count * (1.0 - test_ratio))))
    test_start = min(count, split_at + max(guard_frames, 0))
    train_ids = [frame["id"] for frame in frames[:split_at]]
    test_ids = [frame["id"] for frame in frames[test_start:]]
    if not test_ids:
        raise ValueError(
            "test split is empty; reduce guard_frames or test_ratio for this sequence"
        )
    first_image = images[0].image
    height, width = first_image.shape[:2]
    manifest = {
        "name": output.name,
        "camera": {
            "width": width,
            "height": height,
            "fx": float(camera["fx"]),
            "fy": float(camera["fy"]),
            "cx": float(camera["cx"]),
            "cy": float(camera["cy"]),
        },
        "splits": {"train": train_ids, "test": test_ids},
        "frames": frames,
    }
    manifest_path = output / "scene.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return manifest_path

