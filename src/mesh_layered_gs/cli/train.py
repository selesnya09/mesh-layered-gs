from __future__ import annotations

import argparse
from pathlib import Path

from mesh_layered_gs.config import load_experiment_config
from mesh_layered_gs.trainer import train_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a fixed-budget Mesh-conditioned Gaussian model."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_experiment_config(args.config)
    result = train_experiment(config)
    print(result)


if __name__ == "__main__":
    main()

