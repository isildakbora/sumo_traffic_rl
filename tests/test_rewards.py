# Modified: 2026-02-26 02:17:25 +0300
"""Unit tests for reward functions."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


class _FakeLaneAPI:
    def __init__(self) -> None:
        self._lane_vehicles = {
            "in_1": ["v1"],
            "in_2": ["v2"],
        }
        self._lane_counts = {
            "out_1": 3,
            "out_2": 1,
        }

    def getLastStepVehicleIDs(self, lane_id: str) -> list[str]:
        return list(self._lane_vehicles.get(lane_id, []))

    def getLastStepVehicleNumber(self, lane_id: str) -> int:
        return int(self._lane_counts.get(lane_id, 0))


class _FakeVehicleAPI:
    def __init__(self) -> None:
        self._wait = {"v1": 10.0, "v2": 20.0}
        self._co2 = {"v1": 1000.0, "v2": 2000.0}

    def getWaitingTime(self, vehicle_id: str) -> float:
        return float(self._wait[vehicle_id])

    def getCO2Emission(self, vehicle_id: str) -> float:
        return float(self._co2[vehicle_id])


class _FakeSumo:
    def __init__(self) -> None:
        self.lane = _FakeLaneAPI()
        self.vehicle = _FakeVehicleAPI()


class _FakeTrafficSignal:
    def __init__(self) -> None:
        self.lanes = ["in_1", "in_2"]
        self.out_lanes = ["out_1", "out_2"]
        self.sumo = _FakeSumo()


def test_mixed_reward_value() -> None:
    """Mixed reward should combine wait, throughput, and emissions terms."""
    from traffic_rl.rewards import get_reward_fn

    fn = get_reward_fn(
        "mixed",
        reward_weights={
            "waiting_time": 1.0,
            "throughput": 1.0,
            "emissions": 1.0,
        },
        reward_scales={
            "waiting_time": 1.0,
            "throughput": 1.0,
            "emissions": 1000.0,
        },
    )
    ts = _FakeTrafficSignal()
    reward = fn(ts)
    # avg_wait=15, outflow=4, total_co2=3000 -> -15 + 4 - 3 = -14
    assert reward == pytest.approx(-14.0, abs=1e-9)


def test_mixed_reward_throughput_weight_effect() -> None:
    """Increasing throughput weight should increase mixed reward."""
    from traffic_rl.rewards import get_reward_fn

    ts = _FakeTrafficSignal()
    fn_low = get_reward_fn(
        "mixed",
        reward_weights={"waiting_time": 1.0, "throughput": 0.5, "emissions": 1.0},
    )
    fn_high = get_reward_fn(
        "mixed",
        reward_weights={"waiting_time": 1.0, "throughput": 2.0, "emissions": 1.0},
    )

    assert fn_high(ts) > fn_low(ts)
