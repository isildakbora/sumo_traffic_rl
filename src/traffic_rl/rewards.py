# Modified: 2026-02-26 02:17:25 +0300
"""Custom reward functions for SUMO-RL environments.

SUMO-RL supports built-in reward functions via the `reward_fn` parameter.
This module provides the mapping from config strings to reward callables,
plus any custom reward functions.

Built-in SUMO-RL reward options:
  - "diff-waiting-time" (default): negative change in cumulative waiting time
  - "queue": negative total queue length
  - "pressure": difference between incoming and outgoing vehicles
  - "mixed": weighted mix of waiting-time, throughput, and emissions
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _waiting_time_reward(traffic_signal) -> float:  # type: ignore[no-untyped-def]
    """Negative sum of waiting times for all vehicles at the intersection."""
    ts = traffic_signal
    return -sum(ts.sumo.vehicle.getWaitingTime(v) for v in ts.sumo.vehicle.getIDList())


def _queue_reward(traffic_signal) -> float:  # type: ignore[no-untyped-def]
    """Negative total number of halted vehicles."""
    ts = traffic_signal
    return -sum(
        ts.sumo.lane.getLastStepHaltingNumber(lane)
        for lane in ts.lanes
    )


def _pressure_reward(traffic_signal) -> float:  # type: ignore[no-untyped-def]
    """Pressure = incoming vehicles - outgoing vehicles (negated)."""
    ts = traffic_signal
    incoming = sum(
        ts.sumo.lane.getLastStepVehicleNumber(lane)
        for lane in ts.lanes
    )
    outgoing = sum(
        ts.sumo.lane.getLastStepVehicleNumber(lane)
        for lane in ts.out_lanes
    )
    return -(incoming - outgoing)


def _mixed_reward_factory(
    weights: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
) -> Callable:
    """Build a mixed reward: lower waiting/emissions, higher throughput.

    Reward formula:
        R = -w_wait * (avg_wait / s_wait)
            + w_throughput * (outflow / s_throughput)
            - w_emissions * (co2_mg / s_emissions)
    """
    w = {
        "waiting_time": 1.0,
        "throughput": 1.0,
        "emissions": 1.0,
    }
    if weights:
        for key in w:
            if key in weights:
                w[key] = float(weights[key])

    s = {
        "waiting_time": 1.0,   # seconds
        "throughput": 1.0,     # vehicles
        "emissions": 1000.0,   # mg -> g-like scale
    }
    if scales:
        for key in s:
            if key in scales and float(scales[key]) > 0:
                s[key] = float(scales[key])

    def _mixed_reward(traffic_signal) -> float:  # type: ignore[no-untyped-def]
        ts = traffic_signal

        veh_ids: set[str] = set()
        for lane in ts.lanes:
            veh_ids.update(ts.sumo.lane.getLastStepVehicleIDs(lane))

        # Waiting-time term (average waiting time on controlled incoming lanes)
        if veh_ids:
            avg_wait = float(
                np.mean([ts.sumo.vehicle.getWaitingTime(vid) for vid in veh_ids])
            )
            total_co2 = float(
                np.sum([ts.sumo.vehicle.getCO2Emission(vid) for vid in veh_ids])
            )
        else:
            avg_wait = 0.0
            total_co2 = 0.0

        # Throughput proxy: vehicles on outgoing lanes this step
        outflow = float(
            np.sum([ts.sumo.lane.getLastStepVehicleNumber(l) for l in ts.out_lanes])
        )

        reward = (
            -w["waiting_time"] * (avg_wait / s["waiting_time"])
            + w["throughput"] * (outflow / s["throughput"])
            - w["emissions"] * (total_co2 / s["emissions"])
        )
        return float(reward)

    return _mixed_reward


# Registry of static reward functions
STATIC_REWARD_REGISTRY: dict[str, Callable | None] = {
    "diff-waiting-time": None,  # Use SUMO-RL default (built-in)
    "queue": _queue_reward,
    "pressure": _pressure_reward,
}


def get_reward_fn(
    reward_type: str,
    reward_weights: dict[str, float] | None = None,
    reward_scales: dict[str, float] | None = None,
) -> Callable | None:
    """Return the reward callable for the given type string.

    Returns None for 'diff-waiting-time' to let SUMO-RL use its built-in default.

    Raises:
        ValueError: If reward_type is not recognized.
    """
    if reward_type == "mixed":
        return _mixed_reward_factory(reward_weights, reward_scales)

    if reward_type not in STATIC_REWARD_REGISTRY:
        raise ValueError(
            f"Unknown reward type '{reward_type}'. "
            f"Available: {list(STATIC_REWARD_REGISTRY.keys()) + ['mixed']}"
        )
    return STATIC_REWARD_REGISTRY[reward_type]
