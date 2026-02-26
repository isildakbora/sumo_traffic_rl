"""Tests for the animation module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tests.sumo_runtime import TRACI_AVAILABLE, TRACI_SKIP_REASON

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ------------------------------------------------------------------
# Unit tests (no SUMO required)
# ------------------------------------------------------------------

def test_vehicle_snapshot_dataclass() -> None:
    """VehicleSnapshot should store fields correctly."""
    from traffic_rl.animate import VehicleSnapshot

    v = VehicleSnapshot(x=1.0, y=2.0, speed=5.0, angle=90.0)
    assert v.x == 1.0
    assert v.speed == 5.0


def test_step_data_defaults() -> None:
    """StepData should initialize with safe defaults."""
    from traffic_rl.animate import StepData

    sd = StepData()
    assert sd.vehicles == []
    assert sd.total_stopped == 0
    # Enhanced fields
    assert sd.avg_speed == 0.0
    assert sd.arrived_count == 0
    assert sd.departed_count == 0
    assert sd.avg_time_loss == 0.0
    assert sd.avg_accumulated_wait == 0.0
    assert sd.max_queue_length == 0
    assert sd.total_co2 == 0.0
    assert sd.total_fuel == 0.0
    assert sd.vehicle_count == 0
    assert sd.sim_time == 0.0
    assert sd.tls_states == {}


# ------------------------------------------------------------------
# Integration tests (require TraCI runtime)
# ------------------------------------------------------------------

@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_collect_episode_fixed_time() -> None:
    """collect_episode with FixedTimeController should return step data."""
    from traffic_rl.animate import collect_episode
    from traffic_rl.baselines import FixedTimeController
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 100

    ctrl = FixedTimeController(n_actions=4, steps_per_phase=5)
    steps = collect_episode(cfg, controller=ctrl, max_steps=10)

    assert len(steps) == 10
    assert all(isinstance(s.total_stopped, int) for s in steps)


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_collect_episode_max_pressure() -> None:
    """collect_episode with MaxPressureController should work."""
    from traffic_rl.animate import collect_episode
    from traffic_rl.baselines import MaxPressureController
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 100

    ctrl = MaxPressureController()
    steps = collect_episode(cfg, controller=ctrl, max_steps=10)

    assert len(steps) == 10


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_render_single_animation(tmp_path: Path) -> None:
    """Rendering a short single-panel animation should produce a file."""
    from traffic_rl.animate import collect_episode, render_single_animation
    from traffic_rl.baselines import FixedTimeController
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 60

    ctrl = FixedTimeController(n_actions=4, steps_per_phase=5)
    steps = collect_episode(cfg, controller=ctrl, max_steps=5)

    gif_path = tmp_path / "test.gif"
    result = render_single_animation(
        net_file=cfg.sumo.net_file,
        episode_data=steps,
        output_path=gif_path,
        fps=5,
        dpi=50,
    )
    assert result.exists()
    assert result.stat().st_size > 1000


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_render_comparison_animation(tmp_path: Path) -> None:
    """Rendering a 2-panel comparison animation should produce a file."""
    from traffic_rl.animate import collect_episode, render_comparison_animation
    from traffic_rl.baselines import FixedTimeController, MaxPressureController
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 60

    ft_ctrl = FixedTimeController(n_actions=4, steps_per_phase=5)
    ft_data = collect_episode(cfg, controller=ft_ctrl, max_steps=5)

    mp_ctrl = MaxPressureController()
    mp_data = collect_episode(cfg, controller=mp_ctrl, max_steps=5)

    gif_path = tmp_path / "compare.gif"
    result = render_comparison_animation(
        net_file=cfg.sumo.net_file,
        episodes={"Fixed-Time": ft_data, "Max-Pressure": mp_data},
        output_path=gif_path,
        fps=5,
        dpi=50,
    )
    assert result.exists()
    assert result.stat().st_size > 1000
