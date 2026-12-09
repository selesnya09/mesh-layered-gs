from __future__ import annotations

import argparse
from pathlib import Path

from mesh_layered_gs.corruption import corrupt_cache_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a controlled corrupted Mesh-depth cache."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("noise", "bias", "holes"))
    parser.add_argument("--magnitude-m", type=float, default=0.03)
    parser.add_argument("--hole-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    count = corrupt_cache_directory(
        args.input,
        args.output,
        mode=args.mode,
        magnitude_m=args.magnitude_m,
        hole_ratio=args.hole_ratio,
        seed=args.seed,
    )
    print(f"Wrote {count} corrupted Mesh-depth maps.")


if __name__ == "__main__":
    main()

