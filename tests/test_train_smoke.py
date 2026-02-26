"""Smoke test for the training pipeline.

Runs a very short training with small_debug.yaml to verify the full
pipeline works end-to-end. Requires a working TraCI runtime.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tests.sumo_runtime import TRACI_AVAILABLE, TRACI_SKIP_REASON

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_training_smoke(tmp_path: Path) -> None:
    """A short training run should complete without errors."""
    from traffic_rl.config import load_config
    from traffic_rl.train import train

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)

    # Override output dir to tmp
    cfg.experiment.output_dir = str(tmp_path)
    # Minimal timesteps
    cfg.training.total_timesteps = 256
    cfg.ppo.n_steps = 128
    cfg.ppo.batch_size = 64
    cfg.training.eval_freq = 128
    cfg.training.save_freq = 128
    cfg.training.n_eval_episodes = 1

    run_dir = train(cfg)

    assert run_dir.exists()
    assert (run_dir / "config_resolved.yaml").exists()
    assert (run_dir / "final_model.zip").exists()
    assert (run_dir / "checkpoints").is_dir()
