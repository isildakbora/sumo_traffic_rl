"""Smoke tests for environment creation and basic stepping.

These tests require a working TraCI runtime (SUMO + localhost socket access).
They are skipped when TraCI is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tests.sumo_runtime import TRACI_AVAILABLE, TRACI_SKIP_REASON

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture
def debug_config():
    """Load the small_debug configuration."""
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    return load_config(cfg_path)


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_env_creation(debug_config) -> None:
    """Creating a SUMO-RL env should succeed."""
    from traffic_rl.envs import make_env

    env = make_env(debug_config)
    assert env.action_space is not None
    assert env.observation_space is not None
    env.close()


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_env_reset_and_step(debug_config) -> None:
    """Env should reset and take a few steps without error."""
    from traffic_rl.envs import make_env

    env = make_env(debug_config)
    obs, info = env.reset()
    assert obs is not None

    for _ in range(3):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    env.close()


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_vec_env_creation(debug_config) -> None:
    """Creating a vectorized env should work."""
    from traffic_rl.envs import make_vec_env

    vec_env = make_vec_env(debug_config, n_envs=1)
    obs = vec_env.reset()
    assert obs is not None
    vec_env.close()


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_multi_agent_env_creation(debug_config) -> None:
    """Creating a multi-agent env via SuperSuit should produce a valid VecEnv."""
    from traffic_rl.envs import make_multi_agent_env

    debug_config.env.mode = "multi"
    vec_env = make_multi_agent_env(debug_config)
    obs = vec_env.reset()
    assert obs is not None
    # SuperSuit VecEnv should have num_envs > 0
    assert vec_env.num_envs > 0
    vec_env.close()


@pytest.mark.skipif(not TRACI_AVAILABLE, reason=TRACI_SKIP_REASON)
def test_multi_agent_raw_env_creation(debug_config) -> None:
    """Creating a raw PettingZoo parallel env should produce valid agents."""
    from traffic_rl.envs import make_multi_agent_raw_env

    debug_config.env.mode = "multi"
    env = make_multi_agent_raw_env(debug_config)
    observations, infos = env.reset()
    # Should have at least one agent
    assert len(env.agents) > 0
    # Each agent should have an observation
    for agent_id in env.agents:
        assert agent_id in observations
    env.close()


def test_env_mode_routing() -> None:
    """env.mode should be correctly accepted by Config validation."""
    from traffic_rl.config import Config

    cfg = Config()
    assert cfg.env.mode == "single"  # default

    cfg.env.mode = "multi"
    assert cfg.env.mode == "multi"
