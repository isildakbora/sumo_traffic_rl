"""Baseline controllers for comparison with RL agents.

Implements fixed-time and max-pressure traffic signal controllers,
plus evaluation and comparison utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from traffic_rl.config import Config
from traffic_rl.envs import make_env, make_multi_agent_raw_env
from traffic_rl.metrics import EpisodeMetrics, aggregate_episodes
from traffic_rl.animate import (
    _get_traffic_signal,
    _get_all_traffic_signals,
    collect_step_metrics,
    VehicleSnapshot,
)


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------

class FixedTimeController:
    """Cyclical fixed-time traffic signal controller.

    Cycles through available green phases in order, spending a fixed
    number of decision steps on each phase.

    Args:
        n_actions: Number of discrete actions (green phases).
        steps_per_phase: Decision steps per green phase.
    """

    name: str = "fixed_time"

    def __init__(self, n_actions: int, steps_per_phase: int = 10) -> None:
        self.n_actions = n_actions
        self.steps_per_phase = steps_per_phase
        self._step = 0

    def predict(self, obs: Any, env: Any = None, agent_id: str | None = None) -> int:
        """Return the next phase action by fixed cycling."""
        phase = (self._step // self.steps_per_phase) % self.n_actions
        self._step += 1
        return phase

    def reset(self) -> None:
        self._step = 0


class MaxPressureController:
    """Max-pressure traffic signal controller.

    At each decision step, selects the green phase whose controlled
    movements have the highest *pressure* — defined as the total number
    of vehicles on incoming lanes minus outgoing lanes for that phase.

    This is a well-known adaptive baseline that requires no learning.
    """

    name: str = "max_pressure"

    def __init__(self) -> None:
        self._ts = None  # set on first call via env

    # ---- internal helpers ------------------------------------------------

    @staticmethod
    def _get_traffic_signal(env: Any) -> Any:
        """Dig through wrappers to reach the sumo-rl TrafficSignal object."""
        uw = env
        while hasattr(uw, "env"):
            uw = uw.env
        # uw is now the raw SumoEnvironmentPZ or SumoEnvironment
        ts_id = uw.ts_ids[0]
        return uw.traffic_signals[ts_id]

    def _compute_phase_pressure(self, ts: Any, phase_idx: int) -> float:
        """Compute pressure for a single green phase.

        For each *controlled link* that is green in this phase we add the
        incoming lane vehicle count and subtract the outgoing lane count.
        """
        phase_state = ts.green_phases[phase_idx].state
        links = ts.sumo.trafficlight.getControlledLinks(ts.id)

        pressure = 0.0
        for link_idx, link_group in enumerate(links):
            if link_idx >= len(phase_state):
                break
            if phase_state[link_idx] not in ("G", "g"):
                continue
            for from_lane, to_lane, _via in link_group:
                inc = ts.sumo.lane.getLastStepVehicleNumber(from_lane)
                out = ts.sumo.lane.getLastStepVehicleNumber(to_lane)
                pressure += inc - out
        return pressure

    # ---- public API ------------------------------------------------------

    def predict(self, obs: Any, env: Any = None, agent_id: str | None = None) -> int:
        """Select the phase with maximum pressure.

        Args:
            obs: Current observation (used only for API compat; ignored).
            env: The Gymnasium or PettingZoo environment (needed for TraCI).
            agent_id: In multi-agent mode, the specific agent's TLS id.

        Returns:
            Action index of the highest-pressure green phase.
        """
        if env is None:
            raise ValueError(
                "MaxPressureController.predict() requires the env argument "
                "so it can query TraCI."
            )

        # In multi-agent mode, access the specific agent's TrafficSignal
        if agent_id is not None:
            uw = env
            while not hasattr(uw, "traffic_signals"):
                if hasattr(uw, "env"):
                    uw = uw.env
                elif hasattr(uw, "aec_env"):
                    uw = uw.aec_env
                else:
                    break
            ts = uw.traffic_signals[agent_id]
        else:
            ts = self._get_traffic_signal(env)

        pressures = [
            self._compute_phase_pressure(ts, i)
            for i in range(ts.num_green_phases)
        ]
        return int(np.argmax(pressures))

    def reset(self) -> None:
        self._ts = None


# ---------------------------------------------------------------------------
# Generic controller evaluation
# ---------------------------------------------------------------------------

def evaluate_controller(
    controller: FixedTimeController | MaxPressureController,
    cfg: Config,
    n_episodes: int = 5,
) -> list[EpisodeMetrics]:
    """Run any controller and collect per-episode metrics.

    For multi-agent mode (``cfg.env.mode == "multi"``), delegates to
    :func:`evaluate_controller_multi`.  For single-agent mode, uses the
    standard Gymnasium loop.

    Args:
        controller: A controller with a ``predict(obs, env=)`` method.
        cfg: Experiment configuration.
        n_episodes: Number of evaluation episodes.

    Returns:
        List of EpisodeMetrics.
    """
    if cfg.env.mode == "multi":
        return evaluate_controller_multi(controller, cfg, n_episodes)

    label = getattr(controller, "name", controller.__class__.__name__)
    episodes: list[EpisodeMetrics] = []

    for ep in range(n_episodes):
        env = make_env(cfg)
        obs, info = env.reset()
        controller.reset()

        # FixedTimeController needs n_actions set after env is created
        if isinstance(controller, FixedTimeController):
            controller.n_actions = env.action_space.n

        ep_metrics = EpisodeMetrics()
        done = False

        while not done:
            action = controller.predict(obs, env=env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_metrics.total_reward += float(reward)
            ep_metrics.num_steps += 1
            ep_metrics.step_rewards.append(float(reward))

            wt = info.get("system_total_waiting_time", 0.0)
            ql = info.get("system_total_stopped", 0.0)
            ep_metrics.step_waiting_times.append(float(wt))
            ep_metrics.step_queue_lengths.append(float(ql))

            # --- Enhanced metrics via TraCI ---
            ts = _get_traffic_signal(env)
            all_ts = _get_all_traffic_signals(env)
            veh_ids = ts.sumo.vehicle.getIDList()
            vehs = [
                VehicleSnapshot(
                    x=0.0, y=0.0,  # position not needed for metrics
                    speed=ts.sumo.vehicle.getSpeed(vid),
                    angle=0.0,
                )
                for vid in veh_ids
            ]
            extra = collect_step_metrics(ts, vehs, all_ts=all_ts)

            ep_metrics.step_avg_speeds.append(extra["avg_speed"])
            ep_metrics.step_throughputs.append(extra["arrived_count"])
            ep_metrics.total_arrived += extra["arrived_count"]
            ep_metrics.step_time_losses.append(extra["avg_time_loss"])
            ep_metrics.step_max_queues.append(extra["max_queue_length"])
            n_vehs = extra["vehicle_count"]
            stopped = int(info.get("system_total_stopped", 0))
            congestion = (stopped / n_vehs) if n_vehs > 0 else 0.0
            ep_metrics.step_congestion_indices.append(congestion)
            ep_metrics.step_co2.append(extra["total_co2"])
            ep_metrics.step_fuel.append(extra["total_fuel"])

        env.close()
        episodes.append(ep_metrics)
        print(
            f"  [{label}] episode {ep + 1}/{n_episodes}: "
            f"reward={ep_metrics.total_reward:.2f}, steps={ep_metrics.num_steps}"
        )

    return episodes


def evaluate_controller_multi(
    controller: FixedTimeController | MaxPressureController,
    cfg: Config,
    n_episodes: int = 5,
) -> list[EpisodeMetrics]:
    """Evaluate a controller in multi-agent mode using PettingZoo parallel env.

    Each traffic signal is an independent agent.  The controller's
    ``predict()`` is called once per agent per step, and rewards are
    summed across all agents.

    Args:
        controller: A baseline controller instance.
        cfg: Experiment configuration (must have ``env.mode == "multi"``).
        n_episodes: Number of evaluation episodes.

    Returns:
        List of EpisodeMetrics (one per episode).
    """
    label = getattr(controller, "name", controller.__class__.__name__)
    episodes: list[EpisodeMetrics] = []

    for ep in range(n_episodes):
        env = make_multi_agent_raw_env(cfg)
        observations, infos = env.reset()
        controller.reset()

        # In PettingZoo parallel env, env.agents lists active agent ids
        # Each agent has its own action space
        if isinstance(controller, FixedTimeController):
            # Use action space of the first agent (all agents have same space)
            first_agent = env.agents[0]
            controller.n_actions = env.action_space(first_agent).n

        ep_metrics = EpisodeMetrics()

        while env.agents:
            # Build actions dict: {agent_id: action} for all agents
            actions = {}
            for agent_id in env.agents:
                if isinstance(controller, MaxPressureController):
                    # MaxPressure needs per-agent access for phase pressure
                    actions[agent_id] = controller.predict(
                        observations[agent_id], env=env, agent_id=agent_id,
                    )
                else:
                    actions[agent_id] = controller.predict(
                        observations[agent_id], env=env,
                    )

            observations, rewards, terminations, truncations, infos = env.step(actions)

            # Aggregate rewards across all agents
            step_reward = sum(rewards.values())
            ep_metrics.total_reward += float(step_reward)
            ep_metrics.num_steps += 1
            ep_metrics.step_rewards.append(float(step_reward))

            # Extract network-level metrics from TraCI via any active agent
            # Access the underlying SUMO env for TraCI calls
            uw = env
            while not hasattr(uw, "traffic_signals"):
                if hasattr(uw, "env"):
                    uw = uw.env
                elif hasattr(uw, "aec_env"):
                    uw = uw.aec_env
                else:
                    break
            if hasattr(uw, "traffic_signals") and uw.ts_ids:
                ts = uw.traffic_signals[uw.ts_ids[0]]
                all_ts = uw.traffic_signals

                veh_ids = ts.sumo.vehicle.getIDList()
                vehs = [
                    VehicleSnapshot(
                        x=0.0, y=0.0,
                        speed=ts.sumo.vehicle.getSpeed(vid),
                        angle=0.0,
                    )
                    for vid in veh_ids
                ]
                extra = collect_step_metrics(ts, vehs, all_ts=all_ts)

                # Waiting time: sum across all agents' infos
                total_wt = sum(
                    infos.get(a, {}).get("system_total_waiting_time", 0.0)
                    for a in infos
                )
                total_stopped = sum(
                    infos.get(a, {}).get("system_total_stopped", 0)
                    for a in infos
                )
                ep_metrics.step_waiting_times.append(float(total_wt))
                ep_metrics.step_queue_lengths.append(float(total_stopped))

                ep_metrics.step_avg_speeds.append(extra["avg_speed"])
                ep_metrics.step_throughputs.append(extra["arrived_count"])
                ep_metrics.total_arrived += extra["arrived_count"]
                ep_metrics.step_time_losses.append(extra["avg_time_loss"])
                ep_metrics.step_max_queues.append(extra["max_queue_length"])
                n_vehs = extra["vehicle_count"]
                congestion = (total_stopped / n_vehs) if n_vehs > 0 else 0.0
                ep_metrics.step_congestion_indices.append(congestion)
                ep_metrics.step_co2.append(extra["total_co2"])
                ep_metrics.step_fuel.append(extra["total_fuel"])

        env.close()
        episodes.append(ep_metrics)
        print(
            f"  [{label}] episode {ep + 1}/{n_episodes}: "
            f"reward={ep_metrics.total_reward:.2f}, steps={ep_metrics.num_steps}"
        )

    return episodes


# Keep the old name as an alias for backward compatibility
def evaluate_baseline(
    cfg: Config,
    n_episodes: int = 5,
    steps_per_phase: int = 10,
) -> list[EpisodeMetrics]:
    """Evaluate the fixed-time baseline (backward-compatible wrapper)."""
    ctrl = FixedTimeController(n_actions=4, steps_per_phase=steps_per_phase)
    return evaluate_controller(ctrl, cfg, n_episodes)


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

# Metrics definition: (internal_key, display_name, format_spec, higher_is_better)
COMPARISON_METRICS = [
    ("mean_total_reward",       "Total Reward",            ".1f",  True),
    ("mean_avg_speed",          "Avg Speed (m/s)",         ".2f",  True),
    ("mean_throughput",         "Throughput (veh/ep)",      ".0f",  True),
    ("mean_avg_waiting_time",   "Avg Waiting Time (s)",    ".1f",  False),
    ("mean_avg_time_loss",      "Avg Time Loss (s)",       ".2f",  False),
    ("mean_avg_queue_length",   "Avg Queue Length",        ".1f",  False),
    ("mean_peak_queue",         "Peak Queue",              ".0f",  False),
    ("mean_congestion_index",   "Congestion Index",        ".3f",  False),
    ("mean_total_co2_mg",       "Total CO2 (g)",           ".0f",  False),
    ("mean_total_fuel_ml",      "Total Fuel (ml)",         ".0f",  False),
    ("mean_episode_length",     "Episode Length (steps)",   ".0f",  None),
]


def build_comparison_table(
    summaries: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Build a comparison table across multiple controllers.

    Args:
        summaries: Mapping from label → aggregated metrics dict.
            Example: {"fixed_time": {...}, "max_pressure": {...}, "ppo": {...}}

    Returns:
        DataFrame with one column per controller.
    """
    labels = list(summaries.keys())
    rows = []
    for key, display, fmt, _ in COMPARISON_METRICS:
        row: dict[str, Any] = {"metric": display}
        for label in labels:
            val = summaries[label].get(key, float("nan"))
            # Convert CO2 from mg to grams for display
            if key == "mean_total_co2_mg":
                val = val / 1000.0
            row[label] = f"{val:{fmt}}"
        rows.append(row)

    return pd.DataFrame(rows)


# Backward-compatible alias
def compare_baseline_vs_model(
    baseline_summary: dict[str, float],
    model_summary: dict[str, float],
) -> pd.DataFrame:
    return build_comparison_table({
        "baseline": baseline_summary,
        "ppo_model": model_summary,
    })


def render_comparison_chart(
    summaries: dict[str, dict[str, float]],
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Render a multi-panel bar chart comparing controllers across key metrics.

    Creates a 2×3 grid of grouped bar charts for the six most important
    traffic engineering metrics.

    Args:
        summaries: Mapping from label → aggregated metrics dict.
        output_path: Where to save the PNG.
        dpi: Image resolution.

    Returns:
        Path to the saved chart.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path as _Path

    output_path = _Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Chart panels: (metric_key, display_name, higher_is_better)
    chart_metrics = [
        ("mean_avg_speed",        "Avg Speed (m/s)",      True),
        ("mean_throughput",       "Throughput (veh/ep)",   True),
        ("mean_avg_time_loss",    "Avg Time Loss (s)",     False),
        ("mean_avg_waiting_time", "Avg Waiting Time (s)",  False),
        ("mean_peak_queue",       "Peak Queue",            False),
        ("mean_congestion_index", "Congestion Index",      False),
    ]

    labels = list(summaries.keys())
    n_controllers = len(labels)
    colors = ["#3498db", "#e67e22", "#2ecc71", "#e74c3c"][:n_controllers]
    x = np.arange(n_controllers)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=dpi)
    fig.suptitle("Controller Comparison Dashboard", fontsize=14, fontweight="bold", y=0.98)

    for idx, (key, display, higher_better) in enumerate(chart_metrics):
        ax = axes[idx // 3][idx % 3]
        values = [summaries[l].get(key, 0.0) for l in labels]
        bars = ax.bar(x, values, color=colors, width=0.6, edgecolor="white", linewidth=0.5)

        # Value labels on bars
        for bar, val in zip(bars, values):
            fmt = ".2f" if key == "mean_congestion_index" else (".1f" if val < 100 else ".0f")
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:{fmt}}", ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

        # Highlight best value
        if higher_better:
            best_idx = int(np.argmax(values))
        else:
            best_idx = int(np.argmin(values))
        bars[best_idx].set_edgecolor("#27ae60")
        bars[best_idx].set_linewidth(2.5)

        ax.set_title(display, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Comparison chart saved: {output_path}")
    return output_path
