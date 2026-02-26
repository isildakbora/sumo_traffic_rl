# Modified: 2026-02-25 01:57:13 +0300
"""Tests for Gymnasium wrappers."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from traffic_rl.wrappers import AutoCycleUncontrolledWrapper


class _FakeSumoEnv(gym.Env):
    """Minimal fake that mimics sumo-rl's SumoEnvironment for testing.

    Provides ``ts_ids``, ``sumo`` (TraCI mock), and ``_start_simulation``
    so that ``AutoCycleUncontrolledWrapper`` can patch and use them.
    """

    metadata = {"render_modes": []}

    def __init__(self, ts_ids: list[str]) -> None:
        super().__init__()
        self.ts_ids = ts_ids
        self.sumo = MagicMock()

        # Each TLS returns a distinct fake program logic object
        def _get_programs(tls_id):
            prog = MagicMock()
            prog.programID = "0"
            prog.type = 0
            prog.phases = [MagicMock()]
            prog._tls_id = tls_id  # tag for identification in tests
            return [prog]

        self.sumo.trafficlight.getAllProgramLogics = _get_programs
        self.sumo.trafficlight.getProgram = MagicMock(return_value="0")
        self.sumo.trafficlight.setProgramLogic = MagicMock()
        self.sumo.trafficlight.setProgram = MagicMock()

        # Simple obs/action spaces
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(4,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)

    def _start_simulation(self) -> None:
        """Simulates SUMO starting (loading programs from .net.xml)."""
        pass

    def reset(self, **kwargs):
        # Simulate sumo-rl flow: start SUMO, then build phases (which
        # would normally replace programs — here it's a no-op)
        self._start_simulation()
        obs = self.observation_space.sample()
        return obs, {"step": 0}

    def step(self, action):
        obs = self.observation_space.sample()
        return obs, 0.0, False, False, {}


class TestAutoCycleUncontrolledWrapper:
    """Tests for AutoCycleUncontrolledWrapper."""

    def test_patches_start_simulation(self) -> None:
        """Wrapper should monkey-patch _start_simulation on the unwrapped env."""
        env = _FakeSumoEnv(["0/0", "0/1", "1/0", "1/1"])
        original_start = env._start_simulation

        wrapper = AutoCycleUncontrolledWrapper(env)

        # _start_simulation should now be patched (different function object)
        assert env._start_simulation is not original_start

    def test_captures_original_programs_on_reset(self) -> None:
        """After reset, wrapper should have captured original programs for all TLS."""
        env = _FakeSumoEnv(["A", "B", "C"])
        wrapper = AutoCycleUncontrolledWrapper(env)

        assert len(wrapper._original_programs) == 0  # not captured yet

        wrapper.reset()

        assert len(wrapper._original_programs) == 3
        assert set(wrapper._original_programs.keys()) == {"A", "B", "C"}

    def test_controlled_ts_is_first(self) -> None:
        """The controlled TLS should be ts_ids[0]."""
        env = _FakeSumoEnv(["north", "south", "east"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        wrapper.reset()

        assert wrapper._controlled_ts == "north"

    def test_select_specific_controlled_ts(self) -> None:
        """Wrapper should allow choosing the controlled TLS explicitly."""
        env = _FakeSumoEnv(["north", "south", "east"])
        wrapper = AutoCycleUncontrolledWrapper(env, controlled_ts_id="east")
        wrapper.reset()

        assert wrapper._controlled_ts == "east"
        assert env.ts_ids[0] == "east"

    def test_restores_programs_for_uncontrolled_tls(self) -> None:
        """After reset, program logic should be restored for uncontrolled TLS."""
        env = _FakeSumoEnv(["0/0", "0/1", "1/0", "1/1"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        wrapper.reset()

        calls = env.sumo.trafficlight.setProgramLogic.call_args_list
        restored_ids = [c[0][0] for c in calls]

        assert "0/0" not in restored_ids  # controlled — should NOT be restored
        assert "0/1" in restored_ids
        assert "1/0" in restored_ids
        assert "1/1" in restored_ids
        assert len(restored_ids) == 3

    def test_reenables_program_for_uncontrolled_tls(self) -> None:
        """After reset, setProgram should be called for uncontrolled TLS."""
        env = _FakeSumoEnv(["ctrl", "auto1", "auto2"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        wrapper.reset()

        calls = env.sumo.trafficlight.setProgram.call_args_list
        restored_ids = [c[0][0] for c in calls]

        assert "ctrl" not in restored_ids
        assert "auto1" in restored_ids
        assert "auto2" in restored_ids
        assert len(restored_ids) == 2

    def test_does_not_restore_controlled_tls(self) -> None:
        """The RL-controlled TLS should keep its sumo-rl manual program."""
        env = _FakeSumoEnv(["ctrl", "auto1", "auto2"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        wrapper.reset()

        calls = env.sumo.trafficlight.setProgramLogic.call_args_list
        restored_ids = [c[0][0] for c in calls]

        assert "ctrl" not in restored_ids

    def test_single_tls_no_restoration(self) -> None:
        """With only one TLS, no restoration should happen (it's the controlled one)."""
        env = _FakeSumoEnv(["only"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        wrapper.reset()

        env.sumo.trafficlight.setProgramLogic.assert_not_called()

    def test_reset_returns_obs_info(self) -> None:
        """Wrapper's reset should pass through obs and info from the inner env."""
        env = _FakeSumoEnv(["A", "B"])
        wrapper = AutoCycleUncontrolledWrapper(env)
        obs, info = wrapper.reset()

        # obs should be a numpy array from the observation space
        assert obs.shape == (4,)
        assert "step" in info

    def test_multiple_resets(self) -> None:
        """Programs should be restored correctly across multiple resets."""
        env = _FakeSumoEnv(["X", "Y", "Z"])
        wrapper = AutoCycleUncontrolledWrapper(env)

        wrapper.reset()
        first_call_count = env.sumo.trafficlight.setProgramLogic.call_count
        assert first_call_count == 2  # Y and Z restored

        wrapper.reset()
        # Should have been called 2 more times (Y and Z again)
        assert env.sumo.trafficlight.setProgramLogic.call_count == 4
