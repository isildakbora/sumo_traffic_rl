# Modified: 2026-02-26 02:29:13 +0300
"""Tests for configuration loading and validation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import yaml

# Ensure src is on path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(autouse=True)
def _set_sumo_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure SUMO_HOME is set for config validation."""
    if not os.environ.get("SUMO_HOME"):
        monkeypatch.setenv("SUMO_HOME", "/tmp/fake_sumo")


def _write_yaml(data: dict, path: Path) -> None:
    with open(path, "w") as f:
        yaml.dump(data, f)


def test_load_default_config() -> None:
    """Loading the default config file should succeed."""
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    cfg = load_config(cfg_path)

    assert cfg.experiment.name == "ppo_traffic"
    assert cfg.experiment.seed == 42
    assert cfg.ppo.learning_rate == 0.0003
    assert cfg.training.total_timesteps == 200_000
    assert cfg.sumo.use_gui is False


def test_load_debug_config() -> None:
    """Loading the small_debug config should succeed with reduced params."""
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "small_debug.yaml"
    cfg = load_config(cfg_path)

    assert cfg.experiment.name == "debug_run"
    assert cfg.training.total_timesteps == 1000
    assert cfg.ppo.n_steps == 128


def test_config_roundtrip() -> None:
    """Config should survive save/load roundtrip."""
    from traffic_rl.config import Config, config_to_dict, load_config, save_config

    cfg = Config()
    cfg.experiment.name = "roundtrip_test"
    cfg.ppo.learning_rate = 0.001

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.yaml"
        save_config(cfg, path)
        loaded = load_config(path)

    assert loaded.experiment.name == "roundtrip_test"
    assert loaded.ppo.learning_rate == 0.001


def test_config_to_dict() -> None:
    """config_to_dict should return a plain dict."""
    from traffic_rl.config import Config, config_to_dict

    cfg = Config()
    d = config_to_dict(cfg)
    assert isinstance(d, dict)
    assert "experiment" in d
    assert "ppo" in d
    assert d["experiment"]["seed"] == 42


def test_invalid_reward_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid reward type should cause sys.exit."""
    from traffic_rl.config import load_config

    data = {
        "env": {"reward_type": "invalid_reward", "mode": "single"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.yaml"
        _write_yaml(data, path)
        with pytest.raises(SystemExit):
            load_config(path)


def test_invalid_env_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid env mode should cause sys.exit."""
    from traffic_rl.config import load_config

    data = {
        "env": {"mode": "invalid_mode", "reward_type": "diff-waiting-time"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.yaml"
        _write_yaml(data, path)
        with pytest.raises(SystemExit):
            load_config(path)


def test_invalid_multi_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid multi_policy should cause sys.exit."""
    from traffic_rl.config import load_config

    data = {
        "env": {
            "mode": "multi",
            "multi_policy": "invalid",
            "reward_type": "diff-waiting-time",
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.yaml"
        _write_yaml(data, path)
        with pytest.raises(SystemExit):
            load_config(path)


def test_mixed_reward_config_valid() -> None:
    """A mixed reward config with weights/scales should load."""
    from traffic_rl.config import load_config

    data = {
        "env": {
            "mode": "single",
            "reward_type": "mixed",
            "reward_weights": {
                "waiting_time": 1.0,
                "throughput": 2.0,
                "emissions": 0.5,
            },
            "reward_scales": {
                "waiting_time": 1.0,
                "throughput": 1.0,
                "emissions": 1000.0,
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mixed.yaml"
        _write_yaml(data, path)
        cfg = load_config(path)

    assert cfg.env.reward_type == "mixed"
    assert cfg.env.reward_weights["throughput"] == 2.0
    assert cfg.env.reward_scales["emissions"] == 1000.0


def test_invalid_mixed_reward_scale() -> None:
    """Mixed reward scales must be strictly positive."""
    from traffic_rl.config import load_config

    data = {
        "env": {
            "mode": "single",
            "reward_type": "mixed",
            "reward_scales": {
                "waiting_time": 0.0,
                "throughput": 1.0,
                "emissions": 1000.0,
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad_mixed.yaml"
        _write_yaml(data, path)
        with pytest.raises(SystemExit):
            load_config(path)


def test_invalid_live_compare_freq() -> None:
    """live_compare_freq must be positive when provided."""
    from traffic_rl.config import load_config

    data = {
        "training": {"live_compare_freq": 0},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad_live_compare.yaml"
        _write_yaml(data, path)
        with pytest.raises(SystemExit):
            load_config(path)


# ------------------------------------------------------------------
# NetworkConfig tests
# ------------------------------------------------------------------

@pytest.fixture()
def _mock_auto_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable _auto_generate_network during config parsing tests."""
    import traffic_rl.config as _cfg_mod
    monkeypatch.setattr(_cfg_mod, "_auto_generate_network", lambda cfg: None)


@pytest.mark.usefixtures("_mock_auto_generate")
def test_load_config_with_network() -> None:
    """A YAML with a 'network' section should populate cfg.network."""
    from traffic_rl.config import load_config

    data = {
        "network": {
            "topology": "spider",
            "output_dir": "/tmp/test_nets",
            "name": "my_spider",
            "spider": {
                "arm_number": 6,
                "circle_number": 2,
            },
            "routes": {
                "end_time": 1800,
                "period": 2.0,
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "net_cfg.yaml"
        _write_yaml(data, path)
        cfg = load_config(path)

    assert cfg.network is not None
    assert cfg.network.topology == "spider"
    assert cfg.network.name == "my_spider"
    assert cfg.network.output_dir == "/tmp/test_nets"
    assert cfg.network.spider.arm_number == 6
    assert cfg.network.spider.circle_number == 2
    # Defaults preserved for unset fields
    assert cfg.network.spider.lanes == 1
    assert cfg.network.routes.end_time == 1800
    assert cfg.network.routes.period == 2.0
    assert cfg.network.routes.seed == 42  # default


def test_load_config_without_network() -> None:
    """A YAML without 'network' section should leave cfg.network as None."""
    from traffic_rl.config import load_config

    data = {
        "experiment": {"name": "no_net"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "no_net.yaml"
        _write_yaml(data, path)
        cfg = load_config(path)

    assert cfg.network is None
    assert cfg.experiment.name == "no_net"


@pytest.mark.usefixtures("_mock_auto_generate")
def test_load_config_network_grid_defaults() -> None:
    """Minimal network section should use grid defaults."""
    from traffic_rl.config import load_config

    data = {
        "network": {
            "topology": "grid",
            "name": "test_grid",
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid_cfg.yaml"
        _write_yaml(data, path)
        cfg = load_config(path)

    assert cfg.network is not None
    assert cfg.network.topology == "grid"
    assert cfg.network.grid.x_number == 3
    assert cfg.network.grid.y_number == 3
    assert cfg.network.grid.x_length == 200.0
    assert cfg.network.grid.lanes == 1


def test_config_to_dict_with_network() -> None:
    """config_to_dict should include the network section when present."""
    from traffic_rl.config import Config, NetworkConfig, config_to_dict

    cfg = Config()
    cfg.network = NetworkConfig(topology="random", name="rand_net")
    d = config_to_dict(cfg)

    assert "network" in d
    assert d["network"]["topology"] == "random"
    assert d["network"]["name"] == "rand_net"
    assert d["network"]["grid"]["x_number"] == 3  # defaults present


def test_config_to_dict_without_network() -> None:
    """config_to_dict should have network=None when not set."""
    from traffic_rl.config import Config, config_to_dict

    cfg = Config()
    d = config_to_dict(cfg)
    assert d["network"] is None


@pytest.mark.usefixtures("_mock_auto_generate")
def test_load_default_grid_config() -> None:
    """Loading the default_grid config should parse network section."""
    from traffic_rl.config import load_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default_grid.yaml"
    if not cfg_path.exists():
        pytest.skip("default_grid.yaml not found")

    cfg = load_config(cfg_path)

    assert cfg.network is not None
    assert cfg.network.topology == "grid"
    assert cfg.network.name == "grid_3x3"
    assert cfg.network.grid.x_number == 3
    assert cfg.network.grid.attach_length == 200.0
    assert cfg.network.routes.fringe_factor == 5.0
    assert cfg.experiment.name == "ppo_grid"


@pytest.mark.usefixtures("_mock_auto_generate")
def test_config_roundtrip_with_network() -> None:
    """Config with network section should survive save/load roundtrip."""
    from traffic_rl.config import Config, NetworkConfig, load_config, save_config

    cfg = Config()
    cfg.experiment.name = "roundtrip_net"
    cfg.network = NetworkConfig(topology="spider", name="rt_spider")
    cfg.network.spider.arm_number = 8

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rt.yaml"
        save_config(cfg, path)
        loaded = load_config(path)

    assert loaded.experiment.name == "roundtrip_net"
    assert loaded.network is not None
    assert loaded.network.topology == "spider"
    assert loaded.network.name == "rt_spider"
    assert loaded.network.spider.arm_number == 8


# ------------------------------------------------------------------
# find_latest_checkpoint tests
# ------------------------------------------------------------------

def test_find_latest_checkpoint() -> None:
    """Should return the checkpoint with the highest step count."""
    from traffic_rl.utils import find_latest_checkpoint

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir()

        # Create fake checkpoint files
        (ckpt_dir / "rl_model_20000_steps.zip").write_text("fake")
        (ckpt_dir / "rl_model_40000_steps.zip").write_text("fake")
        (ckpt_dir / "rl_model_100000_steps.zip").write_text("fake")
        (ckpt_dir / "rl_model_60000_steps.zip").write_text("fake")
        # Unrelated file that should be ignored
        (ckpt_dir / "some_other_file.zip").write_text("fake")

        path, steps = find_latest_checkpoint(run_dir)

    assert steps == 100000
    assert path.name == "rl_model_100000_steps.zip"


def test_find_latest_checkpoint_empty() -> None:
    """Should raise FileNotFoundError when no checkpoints exist."""
    from traffic_rl.utils import find_latest_checkpoint

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir()

        with pytest.raises(FileNotFoundError, match="No checkpoints found"):
            find_latest_checkpoint(run_dir)


def test_find_latest_checkpoint_single() -> None:
    """Should work with a single checkpoint."""
    from traffic_rl.utils import find_latest_checkpoint

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir()

        (ckpt_dir / "rl_model_50000_steps.zip").write_text("fake")

        path, steps = find_latest_checkpoint(run_dir)

    assert steps == 50000
    assert path.name == "rl_model_50000_steps.zip"
