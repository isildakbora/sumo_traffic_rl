# Modified: 2026-02-25 01:57:13 +0300
"""Traffic simulation animation.

Runs a SUMO episode under a given controller (or trained model), captures
per-step vehicle positions, and renders a side-by-side or individual
animation comparing different control schemes.

Output formats: MP4 (requires ffmpeg via imageio-ffmpeg) or GIF.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import numpy as np
import imageio.v3 as iio
import sumolib

from traffic_rl.config import Config
from traffic_rl.envs import make_env, make_multi_agent_raw_env


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class Controller(Protocol):
    """Anything with a predict(obs, env=) → int method."""
    name: str
    def predict(self, obs: Any, env: Any = None) -> int: ...
    def reset(self) -> None: ...


@dataclass
class VehicleSnapshot:
    """State of one vehicle at one simulation step."""
    x: float
    y: float
    speed: float
    angle: float


@dataclass
class StepData:
    """Aggregate state at one simulation step."""
    vehicles: list[VehicleSnapshot] = field(default_factory=list)
    total_waiting_time: float = 0.0
    total_stopped: int = 0
    reward: float = 0.0
    # --- Enhanced metrics (all defaulted for backward compat) ---
    avg_speed: float = 0.0              # mean speed of all vehicles (m/s)
    arrived_count: int = 0              # vehicles completing trips this step
    departed_count: int = 0             # vehicles entering the network this step
    avg_time_loss: float = 0.0          # mean time loss per vehicle (s)
    avg_accumulated_wait: float = 0.0   # mean accumulated wait per vehicle (s)
    max_queue_length: int = 0           # worst single-lane queue this step
    total_co2: float = 0.0             # total CO2 emissions this step (mg)
    total_fuel: float = 0.0            # total fuel consumption this step (ml)
    vehicle_count: int = 0             # total vehicles in network
    sim_time: float = 0.0              # SUMO simulation clock (seconds)
    tls_states: dict[str, str] = field(default_factory=dict)
    # e.g. {"0/0": "GGrrGGrr", "0/1": "rrGGrrGG", ...}


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def _get_traffic_signal(env: Any) -> Any:
    """Unwrap to the raw sumo-rl env and return the first TrafficSignal.

    Kept for backward compatibility — baselines/eval use it to access
    the TraCI connection (``ts.sumo.*``), which is global regardless
    of which TrafficSignal object you hold.
    """
    uw = env
    while hasattr(uw, "env"):
        uw = uw.env
    ts_id = uw.ts_ids[0]
    return uw.traffic_signals[ts_id]


def _get_all_traffic_signals(env: Any) -> dict[str, Any]:
    """Unwrap to the raw sumo-rl env and return ALL TrafficSignal objects."""
    uw = env
    while hasattr(uw, "env"):
        uw = uw.env
    return uw.traffic_signals


def collect_step_metrics(
    ts: Any,
    vehs: list[VehicleSnapshot],
    all_ts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect enhanced per-step metrics from TraCI.

    This is a shared helper used by collect_episode(), evaluate_controller(),
    and evaluate_model() to avoid code duplication.

    Args:
        ts: The sumo-rl TrafficSignal object (provides ``ts.sumo`` TraCI conn).
        vehs: Already-collected vehicle snapshots for this step.
        all_ts: If provided, use ALL traffic signals' lanes for max queue
            calculation (network-wide). Otherwise falls back to ``ts.lanes``.

    Returns:
        Dict with keys matching StepData enhanced fields.
    """
    veh_ids = ts.sumo.vehicle.getIDList()
    n_vehs = len(veh_ids)

    # Average speed (from already-collected snapshots)
    avg_speed = float(np.mean([v.speed for v in vehs])) if vehs else 0.0

    # Throughput: arrivals & departures this step
    arrived = ts.sumo.simulation.getArrivedNumber()
    departed = ts.sumo.simulation.getDepartedNumber()

    # Per-vehicle time loss and accumulated wait
    time_losses: list[float] = []
    accum_waits: list[float] = []
    co2_sum = 0.0
    fuel_sum = 0.0
    for vid in veh_ids:
        time_losses.append(ts.sumo.vehicle.getTimeLoss(vid))
        accum_waits.append(ts.sumo.vehicle.getAccumulatedWaitingTime(vid))
        co2_sum += ts.sumo.vehicle.getCO2Emission(vid)
        fuel_sum += ts.sumo.vehicle.getFuelConsumption(vid)

    avg_time_loss = float(np.mean(time_losses)) if time_losses else 0.0
    avg_accum_wait = float(np.mean(accum_waits)) if accum_waits else 0.0

    # Max queue across ALL intersections' incoming lanes
    max_queue = 0
    if all_ts is not None:
        for tso in all_ts.values():
            for lane_id in tso.lanes:
                q = ts.sumo.lane.getLastStepHaltingNumber(lane_id)
                max_queue = max(max_queue, q)
    else:
        for lane_id in ts.lanes:
            q = ts.sumo.lane.getLastStepHaltingNumber(lane_id)
            max_queue = max(max_queue, q)

    # Simulation time
    sim_time = ts.sumo.simulation.getTime()

    return {
        "avg_speed": avg_speed,
        "arrived_count": arrived,
        "departed_count": departed,
        "avg_time_loss": avg_time_loss,
        "avg_accumulated_wait": avg_accum_wait,
        "max_queue_length": max_queue,
        "total_co2": co2_sum,
        "total_fuel": fuel_sum,
        "vehicle_count": n_vehs,
        "sim_time": sim_time,
    }


def collect_episode(
    cfg: Config,
    controller: Controller | None = None,
    model: Any | None = None,
    max_steps: int | None = None,
) -> list[StepData]:
    """Run one episode and record per-step vehicle data.

    Provide *either* ``controller`` (baseline) or ``model`` (SB3 PPO).

    For multi-agent mode (``cfg.env.mode == "multi"``), uses a PettingZoo
    parallel env so that all traffic signals are controlled.

    Args:
        cfg: Experiment config.
        controller: A baseline controller instance, or None.
        model: A trained SB3 model, or None.
        max_steps: Cap the number of decision steps (None = run full episode).

    Returns:
        List of StepData, one per decision step.
    """
    if controller is None and model is None:
        raise ValueError("Provide either controller or model.")

    if cfg.env.mode == "multi":
        return _collect_episode_multi(cfg, controller, model, max_steps)
    return _collect_episode_single(cfg, controller, model, max_steps)


def _collect_episode_single(
    cfg: Config,
    controller: Controller | None,
    model: Any | None,
    max_steps: int | None,
) -> list[StepData]:
    """Single-agent episode collection (standard Gymnasium loop)."""
    env = make_env(cfg)
    obs, info = env.reset()

    if controller is not None:
        controller.reset()

    steps: list[StepData] = []
    done = False
    step_count = 0

    while not done:
        if max_steps is not None and step_count >= max_steps:
            break

        # Choose action
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = controller.predict(obs, env=env)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Capture vehicle positions via TraCI
        ts = _get_traffic_signal(env)
        all_ts = _get_all_traffic_signals(env)
        vehs: list[VehicleSnapshot] = []
        for vid in ts.sumo.vehicle.getIDList():
            x, y = ts.sumo.vehicle.getPosition(vid)
            speed = ts.sumo.vehicle.getSpeed(vid)
            angle = ts.sumo.vehicle.getAngle(vid)
            vehs.append(VehicleSnapshot(x=x, y=y, speed=speed, angle=angle))

        # Collect enhanced metrics via shared helper (all lanes for queue)
        extra = collect_step_metrics(ts, vehs, all_ts=all_ts)

        # Capture ALL traffic light states
        tls_states: dict[str, str] = {}
        for tid in all_ts:
            tls_states[tid] = ts.sumo.trafficlight.getRedYellowGreenState(tid)

        sd = StepData(
            vehicles=vehs,
            total_waiting_time=float(info.get("system_total_waiting_time", 0.0)),
            total_stopped=int(info.get("system_total_stopped", 0)),
            reward=float(reward),
            avg_speed=extra["avg_speed"],
            arrived_count=extra["arrived_count"],
            departed_count=extra["departed_count"],
            avg_time_loss=extra["avg_time_loss"],
            avg_accumulated_wait=extra["avg_accumulated_wait"],
            max_queue_length=extra["max_queue_length"],
            total_co2=extra["total_co2"],
            total_fuel=extra["total_fuel"],
            vehicle_count=extra["vehicle_count"],
            sim_time=extra["sim_time"],
            tls_states=tls_states,
        )
        steps.append(sd)
        step_count += 1

    env.close()
    return steps


def _collect_episode_multi(
    cfg: Config,
    controller: Controller | None,
    model: Any | None,
    max_steps: int | None,
) -> list[StepData]:
    """Multi-agent episode collection (PettingZoo parallel env).

    Each traffic signal is an independent agent.  For controllers, we
    call ``predict()`` per agent. For PPO models, both of these are
    supported:
    - a shared PPO model used for every agent
    - a dict of independent PPO models keyed by agent id
    """
    env = make_multi_agent_raw_env(cfg)
    observations, infos = env.reset()

    if controller is not None:
        controller.reset()
        # FixedTimeController needs n_actions from the action space
        if hasattr(controller, "n_actions") and env.agents:
            first_agent = env.agents[0]
            controller.n_actions = env.action_space(first_agent).n

    # Access underlying SUMO env for TraCI
    # PettingZoo parallel wrapper uses .aec_env, sumo-rl PZ uses .env
    uw = env
    while not hasattr(uw, "traffic_signals"):
        if hasattr(uw, "env"):
            uw = uw.env
        elif hasattr(uw, "aec_env"):
            uw = uw.aec_env
        else:
            break

    steps: list[StepData] = []
    step_count = 0

    while env.agents:
        if max_steps is not None and step_count >= max_steps:
            break

        # Build per-agent actions
        actions: dict[str, int] = {}
        for agent_id in env.agents:
            if model is not None:
                if isinstance(model, dict):
                    if agent_id not in model:
                        raise KeyError(
                            f"Missing PPO model for agent '{agent_id}'. "
                            f"Available models: {list(model.keys())}"
                        )
                    action, _ = model[agent_id].predict(
                        observations[agent_id], deterministic=True
                    )
                else:
                    action, _ = model.predict(
                        observations[agent_id], deterministic=True
                    )
                actions[agent_id] = int(action)
            else:
                actions[agent_id] = controller.predict(
                    observations[agent_id], env=env, agent_id=agent_id,
                )

        observations, rewards, terminations, truncations, infos = env.step(actions)
        step_reward = sum(rewards.values())

        # Capture vehicle positions via TraCI (global — any TS handle works)
        ts = uw.traffic_signals[uw.ts_ids[0]]
        vehs: list[VehicleSnapshot] = []
        for vid in ts.sumo.vehicle.getIDList():
            x, y = ts.sumo.vehicle.getPosition(vid)
            speed = ts.sumo.vehicle.getSpeed(vid)
            angle = ts.sumo.vehicle.getAngle(vid)
            vehs.append(VehicleSnapshot(x=x, y=y, speed=speed, angle=angle))

        # Collect enhanced metrics (all lanes across all TLS)
        extra = collect_step_metrics(ts, vehs, all_ts=uw.traffic_signals)

        # Capture ALL traffic light states
        tls_states: dict[str, str] = {}
        for tid in uw.traffic_signals:
            tls_states[tid] = ts.sumo.trafficlight.getRedYellowGreenState(tid)

        sd = StepData(
            vehicles=vehs,
            total_waiting_time=0.0,
            total_stopped=0,
            reward=float(step_reward),
            avg_speed=extra["avg_speed"],
            arrived_count=extra["arrived_count"],
            departed_count=extra["departed_count"],
            avg_time_loss=extra["avg_time_loss"],
            avg_accumulated_wait=extra["avg_accumulated_wait"],
            max_queue_length=extra["max_queue_length"],
            total_co2=extra["total_co2"],
            total_fuel=extra["total_fuel"],
            vehicle_count=extra["vehicle_count"],
            sim_time=extra["sim_time"],
            tls_states=tls_states,
        )
        steps.append(sd)
        step_count += 1

    env.close()
    return steps


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _draw_network(net: sumolib.net.Net, ax: plt.Axes) -> None:
    """Draw the SUMO network on a matplotlib axes (road background)."""
    for edge in net.getEdges():
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            xs = [p[0] for p in shape]
            ys = [p[1] for p in shape]
            ax.plot(xs, ys, color="#999999", linewidth=max(0.5, lane.getWidth() * 0.25),
                    solid_capstyle="round", zorder=1)

    # Draw junctions (non-TLS only — TLS are rendered dynamically by _draw_traffic_lights)
    tls_ids = {tls.getID() for tls in net.getTrafficLights()}
    for node in net.getNodes():
        if node.getID() in tls_ids or node.getType() == "traffic_light":
            continue
        x, y = node.getCoord()
        ax.scatter(x, y, s=20, c="#cccccc", zorder=2, edgecolors="white", linewidths=0.3)


_TLS_COLORS = {
    "G": "#27ae60",  # green (priority)
    "g": "#2ecc71",  # green (non-priority)
    "r": "#e74c3c",  # red
    "y": "#f1c40f",  # yellow
    "Y": "#f1c40f",  # yellow
    "o": "#95a5a6",  # off-blinking
    "O": "#95a5a6",  # off-no-signal
    "u": "#e74c3c",  # red-yellow (treat as red)
}


def _draw_traffic_lights(
    net: sumolib.net.Net,
    ax: plt.Axes,
    tls_states: dict[str, str],
) -> None:
    """Draw per-lane traffic light indicators at lane endpoints for ALL TLS.

    For each controlled connection of every traffic light in the network,
    draws a small colored circle at the incoming lane's endpoint (where it
    meets the junction), coloured by the current signal character.

    Args:
        net: The sumolib network object.
        ax: Matplotlib axes to draw on.
        tls_states: Mapping from TLS id → signal state string,
            e.g. ``{"0/0": "GGrrGGrr", "0/1": "rrGGrrGG"}``.
    """
    if not tls_states:
        return

    # Build a lookup: tls_id → sumolib TLS object
    tls_by_id = {tls.getID(): tls for tls in net.getTrafficLights()}

    # Collect all points across every TLS in one batch
    drawn_lanes: set[str] = set()
    xs, ys, colors = [], [], []

    for tls_id, state_str in tls_states.items():
        tls_obj = tls_by_id.get(tls_id)
        if tls_obj is None:
            continue

        connections = tls_obj.getConnections()
        for conn in connections:
            link_idx = conn[2]  # TL link index
            if link_idx >= len(state_str):
                continue

            signal_char = state_str[link_idx]
            color = _TLS_COLORS.get(signal_char, "#95a5a6")

            from_lane = conn[0]  # sumolib Lane object
            lane_id = from_lane.getID()

            if lane_id in drawn_lanes:
                continue
            drawn_lanes.add(lane_id)

            # Get the endpoint of the lane (where it meets the junction)
            shape = from_lane.getShape()
            if not shape:
                continue
            endpoint = shape[-1]  # (x, y) at junction

            xs.append(endpoint[0])
            ys.append(endpoint[1])
            colors.append(color)

    if xs:
        ax.scatter(
            xs, ys, s=60, c=colors, zorder=5,
            edgecolors="black", linewidths=0.8, marker="o",
        )


def _speed_color(speed: float, max_speed: float = 15.0) -> tuple:
    """Map speed to a red-yellow-green colour."""
    norm = min(speed / max_speed, 1.0)
    cmap = matplotlib.colormaps["RdYlGn"]
    return cmap(norm)


def _render_frame(
    net: sumolib.net.Net,
    step_data: StepData,
    step_idx: int,
    label: str,
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
) -> None:
    """Draw one simulation frame on an axes."""
    ax.clear()
    ax.set_facecolor("#f8f8f8")
    _draw_network(net, ax)

    # Traffic light indicators (real-time signal state for ALL intersections)
    if step_data.tls_states:
        _draw_traffic_lights(net, ax, step_data.tls_states)

    # Vehicles
    if step_data.vehicles:
        xs = [v.x for v in step_data.vehicles]
        ys = [v.y for v in step_data.vehicles]
        speeds = [v.speed for v in step_data.vehicles]
        colors = [_speed_color(s) for s in speeds]
        ax.scatter(xs, ys, s=18, c=colors, zorder=3, edgecolors="black", linewidths=0.3)

    xmin, ymin, xmax, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=5)
    ax.set_title(label, fontsize=9, fontweight="bold", pad=4)

    # HUD — two-line overlay with core traffic metrics
    n_veh = len(step_data.vehicles)
    hud_line1 = (
        f"Step {step_idx}  |  Vehicles: {n_veh}  |  "
        f"Stopped: {step_data.total_stopped}  |  "
        f"Avg Speed: {step_data.avg_speed:.1f} m/s"
    )
    hud_line2 = (
        f"Arrivals: {step_data.arrived_count}  |  "
        f"Queue peak: {step_data.max_queue_length}  |  "
        f"CO2: {step_data.total_co2 / 1000:.1f} g"
    )
    hud = f"{hud_line1}\n{hud_line2}"
    ax.text(
        0.02, 0.02, hud, transform=ax.transAxes,
        fontsize=5.5, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7),
    )


def _network_bounds(net: sumolib.net.Net, margin: float = 0.05) -> tuple:
    """Compute (xmin, ymin, xmax, ymax) with margin."""
    xs, ys = [], []
    for node in net.getNodes():
        x, y = node.getCoord()
        xs.append(x)
        ys.append(y)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = (xmax - xmin) * margin
    dy = (ymax - ymin) * margin
    return (xmin - dx, ymin - dy, xmax + dx, ymax + dy)


# ---------------------------------------------------------------------------
# Animation builders
# ---------------------------------------------------------------------------

def render_single_animation(
    net_file: str | Path,
    episode_data: list[StepData],
    output_path: str | Path,
    label: str = "Simulation",
    fps: int = 10,
    dpi: int = 100,
    max_frames: int | None = None,
) -> Path:
    """Render a single-panel animation from collected episode data.

    Args:
        net_file: Path to the SUMO .net.xml.
        episode_data: List of StepData from ``collect_episode``.
        output_path: Output file path (.mp4 or .gif).
        label: Title for the animation panel.
        fps: Frames per second.
        dpi: Resolution.
        max_frames: Limit rendered frames (None = all).

    Returns:
        Path to the saved animation file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net = sumolib.net.readNet(str(net_file), withInternal=False)
    bounds = _network_bounds(net)

    n_frames = len(episode_data) if max_frames is None else min(max_frames, len(episode_data))

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        fig, ax = plt.subplots(figsize=(6, 6), dpi=dpi)
        _render_frame(net, episode_data[i], i, label, ax, bounds)
        fig.tight_layout(pad=0.5)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(img)
        plt.close(fig)
        if (i + 1) % 20 == 0:
            print(f"    rendered {i + 1}/{n_frames} frames")

    _save_video(frames, output_path, fps)
    print(f"  Animation saved: {output_path}")
    return output_path


def render_comparison_animation(
    net_file: str | Path,
    episodes: dict[str, list[StepData]],
    output_path: str | Path,
    fps: int = 10,
    dpi: int = 100,
    max_frames: int | None = None,
) -> Path:
    """Render a side-by-side animation comparing multiple controllers.

    Args:
        net_file: Path to the SUMO .net.xml.
        episodes: Mapping from label → episode data.
            Example: {"Fixed-Time": [...], "Max-Pressure": [...], "PPO": [...]}
        output_path: Output file (.mp4 or .gif).
        fps: Frames per second.
        dpi: Resolution.
        max_frames: Cap rendered frames.

    Returns:
        Path to saved animation.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net = sumolib.net.readNet(str(net_file), withInternal=False)
    bounds = _network_bounds(net)

    labels = list(episodes.keys())
    n_panels = len(labels)
    min_len = min(len(episodes[l]) for l in labels)
    n_frames = min_len if max_frames is None else min(max_frames, min_len)

    # Cumulative trackers for the HUD
    cum_rewards = {l: 0.0 for l in labels}
    cum_arrived = {l: 0 for l in labels}

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6), dpi=dpi)
        if n_panels == 1:
            axes = [axes]

        for ax, label in zip(axes, labels):
            sd = episodes[label][i]
            cum_rewards[label] += sd.reward
            cum_arrived[label] += sd.arrived_count
            _render_frame(net, sd, i, label, ax, bounds)

            # Congestion label (plain ASCII — emojis crash matplotlib fonts)
            congestion = (sd.total_stopped / sd.vehicle_count) if sd.vehicle_count > 0 else 0.0
            if congestion < 0.2:
                cong_label = "FREE"
                cong_color = "#2ecc71"
            elif congestion < 0.5:
                cong_label = "MODERATE"
                cong_color = "#f39c12"
            else:
                cong_label = "HEAVY"
                cong_color = "#e74c3c"

            # Enhanced right-side HUD
            ax.text(
                0.98, 0.02,
                f"Reward: {cum_rewards[label]:.0f}  |  "
                f"Flow: {cum_arrived[label]} veh\n"
                f"Congestion: {cong_label}",
                transform=ax.transAxes, fontsize=5.5, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", fc=cong_color, alpha=0.7),
                color="white", fontweight="bold",
            )

        # Speed legend — dedicated horizontal bar below panels (avoids stealing panel space)
        fig.subplots_adjust(bottom=0.10)
        sm = cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(0, 15))
        sm.set_array([])
        cbar_ax = fig.add_axes([0.3, 0.03, 0.4, 0.015])
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
        cbar.set_label("Speed (m/s)", fontsize=7)
        cbar.ax.tick_params(labelsize=6)

        fig.tight_layout(rect=[0, 0.07, 1, 1], pad=1.0)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(img)
        plt.close(fig)

        if (i + 1) % 20 == 0:
            print(f"    rendered {i + 1}/{n_frames} frames")

    _save_video(frames, output_path, fps)
    print(f"  Comparison animation saved: {output_path}")
    return output_path


def _save_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    """Save frames to MP4 or GIF based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264")
    elif suffix == ".gif":
        iio.imwrite(path, np.stack(frames), duration=int(1000 / fps), loop=0)
    else:
        # Default to GIF
        path = path.with_suffix(".gif")
        iio.imwrite(path, np.stack(frames), duration=int(1000 / fps), loop=0)
