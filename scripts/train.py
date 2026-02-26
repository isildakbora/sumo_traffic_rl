#!/usr/bin/env python3
"""CLI entrypoint for training a PPO agent on SUMO traffic signal control.

Usage:
    # New training run
    python scripts/train.py --config configs/default.yaml

    # Resume from last checkpoint
    python scripts/train.py --resume outputs/ppo_traffic/20260215_234457/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src/ to path so traffic_rl is importable without pip install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from traffic_rl.config import load_config
from traffic_rl.train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a PPO agent for SUMO traffic signal control."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file. Required for new runs.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Path to an existing run directory to resume training from "
            "the latest checkpoint (e.g., outputs/ppo_grid/20260217_123456/). "
            "Config is loaded from the run directory automatically."
        ),
    )
    args = parser.parse_args()

    if args.resume:
        resume_dir = Path(args.resume)
        if not resume_dir.is_dir():
            print(f"ERROR: Resume directory does not exist: {resume_dir}")
            sys.exit(1)
        config_path = resume_dir / "config_resolved.yaml"
        if not config_path.exists():
            print(f"ERROR: No config found at {config_path}")
            sys.exit(1)
        cfg = load_config(config_path)
        run_dir = train(cfg, resume_dir=resume_dir)
    else:
        if args.config is None:
            print("ERROR: --config is required when not resuming.")
            parser.print_help()
            sys.exit(1)
        cfg = load_config(args.config)
        run_dir = train(cfg)

    print(f"\nDone. Run directory: {run_dir}")


if __name__ == "__main__":
    main()
