"""Utility functions: seeding, paths, printing."""

from __future__ import annotations

import os
import random
import re
import socket
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from traffic_rl.config import Config


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_run_dir(cfg: Config) -> Path:
    """Create a timestamped run directory under the output folder.

    Structure: outputs/<experiment_name>/<timestamp>/

    Returns:
        Path to the created run directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.experiment.output_dir) / cfg.experiment.name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    return run_dir


def find_latest_checkpoint(run_dir: Path) -> tuple[Path, int]:
    """Find the most recent checkpoint in a run directory.

    Args:
        run_dir: Path to an existing training run directory.

    Returns:
        Tuple of (path to the latest checkpoint .zip, number of timesteps).

    Raises:
        FileNotFoundError: If no checkpoints are found.
    """
    ckpt_dir = run_dir / "checkpoints"
    pattern = re.compile(r"rl_model_(\d+)_steps\.zip")
    candidates: list[tuple[int, Path]] = []

    for f in ckpt_dir.glob("rl_model_*_steps.zip"):
        m = pattern.match(f.name)
        if m:
            candidates.append((int(m.group(1)), f))

    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints found in {ckpt_dir}. Cannot resume."
        )

    candidates.sort()
    best_steps, best_path = candidates[-1]
    return best_path, best_steps


def resolve_device(device: str) -> str:
    """Resolve 'auto' device to 'cuda' or 'cpu'."""
    if device == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device


def print_run_summary(cfg: Config, run_dir: Path) -> None:
    """Print a human-readable summary of the experiment configuration."""
    sep = "=" * 60
    print(sep)
    print(f"  Experiment : {cfg.experiment.name}")
    print(f"  Run dir    : {run_dir}")
    print(f"  Seed       : {cfg.experiment.seed}")
    print(f"  Device     : {resolve_device(cfg.experiment.device)}")
    print(sep)
    print(f"  SUMO net   : {cfg.sumo.net_file}")
    print(f"  SUMO route : {cfg.sumo.route_file}")
    print(f"  Sim seconds: {cfg.sumo.num_seconds}")
    print(f"  GUI        : {cfg.sumo.use_gui}")
    print(sep)
    print(f"  Env mode   : {cfg.env.mode}")
    print(f"  Reward     : {cfg.env.reward_type}")
    print(sep)
    print(f"  LR         : {cfg.ppo.learning_rate}")
    print(f"  Total steps: {cfg.training.total_timesteps}")
    print(f"  Num envs   : {cfg.training.num_envs}")
    print(f"  Eval freq  : {cfg.training.eval_freq}")
    print(sep)


def check_sumo_home() -> str:
    """Return SUMO_HOME or exit with a helpful message."""
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise EnvironmentError(
            "SUMO_HOME is not set. Install SUMO and export SUMO_HOME."
        )
    return sumo_home


def can_bind_local_socket() -> bool:
    """Return whether this process can bind a local TCP socket.

    TraCI launches SUMO and communicates through a localhost TCP port.
    In restricted/sandboxed environments, socket bind can be blocked.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def check_traci_runtime() -> None:
    """Validate runtime prerequisites for SUMO TraCI environments."""
    check_sumo_home()
    if not can_bind_local_socket():
        raise EnvironmentError(
            "TraCI requires binding a localhost TCP port, but this runtime "
            "cannot open local sockets. Run outside the restricted sandbox or "
            "enable local socket access."
        )
