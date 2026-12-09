from __future__ import annotations

import argparse
from pathlib import Path

from mesh_layered_gs.build_mesh import build_from_inputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a local display Mesh with Open3D Poisson reconstruction. "
            "Use VDBFusion/TSDF for the formal geometric branch."
        )
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--split", choices=("train", "test", "all"), default="train"
    )
    parser.add_argument("--pointcloud", action="append", type=Path, default=[])
    parser.add_argument("--voxel-size", type=float, default=0.04)
    parser.add_argument("--outlier-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.5)
    parser.add_argument("--poisson-depth", type=int, default=9)
    parser.add_argument("--density-quantile", type=float, default=0.02)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = build_from_inputs(
        output=args.output,
        manifest=args.manifest,
        split=args.split,
        pointclouds=args.pointcloud,
        voxel_size_m=args.voxel_size,
        outlier_neighbors=args.outlier_neighbors,
        outlier_std_ratio=args.outlier_std_ratio,
        poisson_depth=args.poisson_depth,
        density_quantile=args.density_quantile,
    )
    print(f"Wrote Mesh: {output}")


if __name__ == "__main__":
    main()

