"""Tests for baseline controllers and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from tests.sumo_runtime import TRACI_AVAILABLE, TRACI_SKIP_REASON

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ------------------------------------------------------------------
# Unit tests (no SUMO required)
# ------------------------------------------------------------------

def test_fixed_time_cycling() -> None:
    """FixedTimeController should cycle through phases deterministically."""
    from traffic_rl.baselines import FixedTimeController

    ctrl = FixedTimeController(n_actions=4, steps_per_phase=3)

    actions = [ctrl.predict(obs=None) for _ in range(12)]
    expected = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert actions == expected


def test_fixed_time_wraps() -> None:
    """FixedTimeController should wrap around after all phases."""
    from traffic_rl.baselines import FixedTimeController

    ctrl = FixedTimeController(n_actions=2, steps_per_phase=1)
    actions = [ctrl.predict(obs=None) for _ in range(6)]
    assert actions == [0, 1, 0, 1, 0, 1]


def test_fixed_time_reset() -> None:
    """Reset should restart the cycle."""
    from traffic_rl.baselines import FixedTimeController

    ctrl = FixedTimeController(n_actions=4, steps_per_phase=2)
    for _ in range(5):
        ctrl.predict(obs=None)
    ctrl.reset()
    assert ctrl.predict(obs=None) == 0


def test_max_pressure_requires_env() -> None:
    """MaxPressureController should raise if env not provided."""
    from traffic_rl.baselines import MaxPressureController

    ctrl = MaxPressureController()
    with pytest.raises(ValueError, match="requires the env"):
        ctrl.predict(obs=None, env=None)


def test_build_comparison_table() -> None:
    """build_comparison_table should produce correct DataFrame shape."""
    from traffic_rl.baselines import build_comparison_table, COMPARISON_METRICS

    summaries = {
        "a": {
            "mean_total_reward": 10.0, "mean_avg_waiting_time": 5.0,
            "mean_avg_queue_length": 3.0, "mean_episode_length": 100.0,
            "mean_avg_speed": 8.5, "mean_throughput": 50.0,
            "mean_avg_time_loss": 2.1, "mean_peak_queue": 6.0,
            "mean_congestion_index": 0.3, "mean_total_co2_mg": 500000.0,
            "mean_total_fuel_ml": 200.0,
        },
        "b": {
            "mean_total_reward": 15.0, "mean_avg_waiting_time": 3.0,
            "mean_avg_queue_length": 2.0, "mean_episode_length": 100.0,
            "mean_avg_speed": 10.2, "mean_throughput": 65.0,
            "mean_avg_time_loss": 1.5, "mean_peak_queue": 4.0,
            "mean_congestion_index": 0.15, "mean_total_co2_mg": 350000.0,
            "mean_total_fuel_ml": 150.0,
        },
    }
    df = build_comparison_table(summaries)
    assert len(df) == len(COMPARISON_METRICS)
    assert "a" in df.columns
    assert "b" in df.columns
    # Check metric column has display names, not raw keys
    assert df["metric"].iloc[0] == "Total Reward"


def test_episode_metrics_enhanced_properties() -> None:
    """New EpisodeMetrics properties should compute correctly."""
    from traffic_rl.metrics import EpisodeMetrics

    em = EpisodeMetrics()
    # Empty lists → safe defaults
    assert em.avg_speed == 0.0
    assert em.avg_time_loss == 0.0
    assert em.avg_congestion_index == 0.0
    assert em.peak_queue == 0
    assert em.total_co2_mg == 0.0
    assert em.total_fuel_ml == 0.0

    # Populate with data
    em.step_avg_speeds = [10.0, 12.0, 8.0]
    assert abs(em.avg_speed - 10.0) < 1e-6

    em.step_max_queues = [3, 7, 5]
    assert em.peak_queue == 7

    em.step_time_losses = [1.0, 2.0, 3.0]
    assert abs(em.avg_time_loss - 2.0) < 1e-6

    em.step_congestion_indices = [0.1, 0.3, 0.5]
    assert abs(em.avg_congestion_index - 0.3) < 1e-6

    em.step_co2 = [100.0, 200.0, 300.0]
    assert em.total_co2_mg == 600.0

    em.step_fuel = [10.0, 20.0, 30.0]
    assert em.total_fuel_ml == 60.0


def test_aggregate_episodes_enhanced_metrics() -> None:
    """aggregate_episodes should include the new metric keys."""
    from traffic_rl.metrics import EpisodeMetrics, aggregate_episodes

    ep = EpisodeMetrics()
    ep.num_steps = 10
    ep.total_reward = 5.0
    ep.step_waiting_times = [1.0] * 10
    ep.step_queue_lengths = [2.0] * 10
    ep.step_rewards = [0.5] * 10
    ep.step_avg_speeds = [10.0] * 10
    ep.total_arrived = 20
    ep.step_time_losses = [1.5] * 10
    ep.step_max_queues = [5] * 10
    ep.step_congestion_indices = [0.3] * 10
    ep.step_co2 = [100.0] * 10
    ep.step_fuel = [50.0] * 10

    result = aggregate_episodes([ep])
    assert "mean_avg_speed" in result
    assert abs(result["mean_avg_speed"] - 10.0) < 1e-6
    assert "mean_throughput" in result
    assert abs(result["mean_throughput"] - 20.0) < 1e-6
    assert "mean_avg_time_loss" in result
    assert "mean_peak_queue" in result
    assert "mean_congestion_index" in result
    assert "mean_total_co2_mg" in result
    assert abs(result["mean_total_co2_mg"] - 1000.0) < 1e-6
    assert "mean_total_fuel_ml" in result


def test_render_comparison_chart(tmp_path: Path) -> None:
    """render_comparison_chart should produce a PNG file."""
    from traffic_rl.baselines import render_comparison_chart

    summaries = {
        "Fixed-Time": {
            "mean_avg_speed": 8.0, "mean_throughput": 50.0,
            "mean_avg_time_loss": 3.0, "mean_avg_waiting_time": 5.0,
            "mean_peak_queue": 7.0, "mean_congestion_index": 0.4,
        },
        "PPO": {
            "mean_avg_speed": 11.0, "mean_throughput": 70.0,
            "mean_avg_time_loss": 1.5, "mean_avg_waiting_time": 2.0,
            "mean_peak_queue": 3.0, "mean_congestion_index": 0.15,
        },
    }
    out = tmp_path / "chart.png"
    result = render_comparison_chart(summaries, out)
    assert result.exists()
    assert result.stat().st_size > 1000


# ------------------------------------------------------------------
# Integration tests (require TraCI runtime)
# ------------------------------------------------------------------

@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_max_pressure_runs() -> None:
    """MaxPressureController should complete an episode without error."""
    from traffic_rl.baselines import MaxPressureController, evaluate_controller
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 100  # short episode

    ctrl = MaxPressureController()
    episodes = evaluate_controller(ctrl, cfg, n_episodes=1)

    assert len(episodes) == 1
    assert episodes[0].num_steps > 0
    assert episodes[0].total_reward != 0.0
    # Enhanced metrics should be populated
    assert len(episodes[0].step_avg_speeds) == episodes[0].num_steps
    assert episodes[0].total_arrived >= 0


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_fixed_time_evaluate_controller() -> None:
    """evaluate_controller with FixedTimeController should work."""
    from traffic_rl.baselines import FixedTimeController, evaluate_controller
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)
    cfg.sumo.num_seconds = 100

    ctrl = FixedTimeController(n_actions=4, steps_per_phase=5)
    episodes = evaluate_controller(ctrl, cfg, n_episodes=1)

    assert len(episodes) == 1
    assert episodes[0].num_steps > 0
