"""Metrics computation for traffic simulation evaluation.

Collects per-episode statistics from the SUMO-RL environment and
aggregates them into summary metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeMetrics:
    """Metrics collected from a single evaluation episode."""
    total_reward: float = 0.0
    total_waiting_time: float = 0.0
    total_queue_length: float = 0.0
    num_steps: int = 0
    # Per-step accumulators
    step_waiting_times: list[float] = field(default_factory=list)
    step_queue_lengths: list[float] = field(default_factory=list)
    step_rewards: list[float] = field(default_factory=list)
    # --- Enhanced per-step accumulators ---
    step_avg_speeds: list[float] = field(default_factory=list)
    step_throughputs: list[int] = field(default_factory=list)
    step_time_losses: list[float] = field(default_factory=list)
    step_co2: list[float] = field(default_factory=list)
    step_fuel: list[float] = field(default_factory=list)
    step_max_queues: list[int] = field(default_factory=list)
    step_congestion_indices: list[float] = field(default_factory=list)
    total_arrived: int = 0  # cumulative vehicles that completed trips

    # --- Existing properties ---

    @property
    def avg_waiting_time(self) -> float:
        if not self.step_waiting_times:
            return 0.0
        return float(np.mean(self.step_waiting_times))

    @property
    def avg_queue_length(self) -> float:
        if not self.step_queue_lengths:
            return 0.0
        return float(np.mean(self.step_queue_lengths))

    @property
    def avg_reward_per_step(self) -> float:
        if self.num_steps == 0:
            return 0.0
        return self.total_reward / self.num_steps

    # --- Enhanced computed properties ---

    @property
    def avg_speed(self) -> float:
        """Mean vehicle speed across all steps (m/s)."""
        if not self.step_avg_speeds:
            return 0.0
        return float(np.mean(self.step_avg_speeds))

    @property
    def avg_time_loss(self) -> float:
        """Mean per-vehicle time loss across all steps (s)."""
        if not self.step_time_losses:
            return 0.0
        return float(np.mean(self.step_time_losses))

    @property
    def avg_congestion_index(self) -> float:
        """Mean congestion index (stopped/total ratio) across all steps."""
        if not self.step_congestion_indices:
            return 0.0
        return float(np.mean(self.step_congestion_indices))

    @property
    def peak_queue(self) -> int:
        """Worst single-lane queue observed during the episode."""
        if not self.step_max_queues:
            return 0
        return int(max(self.step_max_queues))

    @property
    def total_co2_mg(self) -> float:
        """Total CO2 emissions over the episode (mg)."""
        return float(sum(self.step_co2))

    @property
    def total_fuel_ml(self) -> float:
        """Total fuel consumption over the episode (ml)."""
        return float(sum(self.step_fuel))


def compute_step_metrics(info: dict[str, Any]) -> dict[str, float]:
    """Extract per-step metrics from the SUMO-RL info dict.

    SUMO-RL returns info dicts with keys like:
      - 'agents_total_stopped'
      - 'agents_total_accumulated_waiting_time'
      - step-level metrics per traffic signal

    We extract what's available and return a flat dict.
    """
    metrics: dict[str, float] = {}

    # SUMO-RL single-agent returns info from the TrafficSignal
    # The exact keys depend on sumo-rl version; we handle common ones.
    for key in ("system_total_stopped", "system_total_waiting_time",
                "system_mean_waiting_time", "system_mean_speed"):
        if key in info:
            metrics[key] = float(info[key])

    return metrics


def aggregate_episodes(episodes: list[EpisodeMetrics]) -> dict[str, float]:
    """Aggregate metrics across multiple evaluation episodes.

    Returns:
        Dict with mean and std for each metric.
    """
    if not episodes:
        return {}

    rewards = [ep.total_reward for ep in episodes]
    avg_waits = [ep.avg_waiting_time for ep in episodes]
    avg_queues = [ep.avg_queue_length for ep in episodes]
    lengths = [ep.num_steps for ep in episodes]

    result = {
        "num_episodes": len(episodes),
        "mean_total_reward": float(np.mean(rewards)),
        "std_total_reward": float(np.std(rewards)),
        "mean_avg_waiting_time": float(np.mean(avg_waits)),
        "std_avg_waiting_time": float(np.std(avg_waits)),
        "mean_avg_queue_length": float(np.mean(avg_queues)),
        "std_avg_queue_length": float(np.std(avg_queues)),
        "mean_episode_length": float(np.mean(lengths)),
    }

    # --- Enhanced metrics ---
    avg_speeds = [ep.avg_speed for ep in episodes]
    result["mean_avg_speed"] = float(np.mean(avg_speeds))
    result["std_avg_speed"] = float(np.std(avg_speeds))

    throughputs = [ep.total_arrived for ep in episodes]
    result["mean_throughput"] = float(np.mean(throughputs))
    result["std_throughput"] = float(np.std(throughputs))

    time_losses = [ep.avg_time_loss for ep in episodes]
    result["mean_avg_time_loss"] = float(np.mean(time_losses))
    result["std_avg_time_loss"] = float(np.std(time_losses))

    peak_queues = [ep.peak_queue for ep in episodes]
    result["mean_peak_queue"] = float(np.mean(peak_queues))

    congestions = [ep.avg_congestion_index for ep in episodes]
    result["mean_congestion_index"] = float(np.mean(congestions))

    co2_totals = [ep.total_co2_mg for ep in episodes]
    result["mean_total_co2_mg"] = float(np.mean(co2_totals))

    fuel_totals = [ep.total_fuel_ml for ep in episodes]
    result["mean_total_fuel_ml"] = float(np.mean(fuel_totals))

    return result
