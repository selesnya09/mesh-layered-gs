from __future__ import annotations

import argparse
from pathlib import Path

from mesh_layered_gs.config import load_experiment_config
from mesh_layered_gs.trainer import prepare_mesh_depth_cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render and cache Mesh first-hit depth/confidence for all frames."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_experiment_config(args.config)
    written = prepare_mesh_depth_cache(config, overwrite=args.overwrite)
    print(f"Wrote {written} Mesh depth maps.")


if __name__ == "__main__":
    main()

