from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mesh_layered_gs.fastlivo_export import export_bag


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export synchronized FAST-LIVO2 ROS bag images, poses, and registered "
            "point clouds into a portable scene manifest."
        )
    )
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-topic", required=True)
    parser.add_argument("--pose-topic", required=True)
    parser.add_argument("--cloud-topic")
    parser.add_argument(
        "--camera-json",
        required=True,
        type=Path,
        help="JSON containing fx, fy, cx, cy",
    )
    parser.add_argument(
        "--pose-to-camera-json",
        type=Path,
        help="Optional 4x4 pose-frame to OpenCV-camera transform",
    )
    parser.add_argument("--max-delta-ms", type=float, default=30.0)
    parser.add_argument("--cloud-every", type=int, default=1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--guard-frames", type=int, default=10)
    parser.add_argument("--allow-missing-cloud", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    with args.camera_json.open("r", encoding="utf-8") as handle:
        camera = json.load(handle)
    pose_to_camera = None
    if args.pose_to_camera_json is not None:
        pose_to_camera = np.loadtxt(args.pose_to_camera_json)
    manifest = export_bag(
        bag=args.bag,
        output=args.output,
        image_topic=args.image_topic,
        pose_topic=args.pose_topic,
        cloud_topic=args.cloud_topic,
        camera=camera,
        pose_to_camera=pose_to_camera,
        max_delta_ns=int(args.max_delta_ms * 1_000_000),
        cloud_every=max(1, args.cloud_every),
        test_ratio=args.test_ratio,
        guard_frames=args.guard_frames,
        allow_missing_cloud=args.allow_missing_cloud,
    )
    print(f"Wrote scene manifest: {manifest}")


if __name__ == "__main__":
    main()

