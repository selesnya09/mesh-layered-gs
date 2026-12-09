from __future__ import annotations

import argparse
import importlib.util
import platform
import sys
from pathlib import Path


def _module_state(name: str) -> str:
    return "ok" if importlib.util.find_spec(name) is not None else "missing"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check prototype dependencies.")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    for name in ("numpy", "PIL", "yaml", "open3d", "torch", "gsplat", "rosbags"):
        print(f"{name}: {_module_state(name)}")
    if importlib.util.find_spec("torch") is not None:
        import torch

        print(f"torch: {torch.__version__}, CUDA build: {torch.version.cuda}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB"
            )
    if args.config is not None:
        from mesh_layered_gs.config import load_experiment_config

        config = load_experiment_config(args.config)
        print(f"Config root: {config.root}")
        print(f"Manifest: {config.resolve_path(config.scene.manifest)}")
        print(f"Mesh: {config.resolve_path(config.mesh.path)}")
        print(f"Visibility mode: {config.visibility.mode}")


if __name__ == "__main__":
    main()

