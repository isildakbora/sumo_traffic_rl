# Modified: 2026-02-26 02:29:13 +0300
"""Configuration loading and validation for Traffic-RL experiments."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str = "ppo_traffic"
    output_dir: str = "outputs"
    seed: int = 42
    device: str = "auto"


@dataclass
class SumoConfig:
    net_file: str = ""
    route_file: str = ""
    use_gui: bool = False
    num_seconds: int = 5000
    yellow_time: int = 2
    min_green: int = 5
    max_green: int = 50


@dataclass
class EnvConfig:
    mode: str = "single"  # "single" or "multi"
    multi_policy: str = "independent"  # "independent" or "shared" (used when mode="multi")
    reward_type: str = "diff-waiting-time"
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "waiting_time": 1.0,
            "throughput": 1.0,
            "emissions": 1.0,
        }
    )
    reward_scales: dict[str, float] = field(
        default_factory=lambda: {
            "waiting_time": 1.0,
            "throughput": 1.0,
            "emissions": 1000.0,
        }
    )
    auto_cycle_uncontrolled: bool = True  # restore SUMO cycling for non-RL TLS in single-agent mode
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 10


@dataclass
class TrainingConfig:
    total_timesteps: int = 200_000
    num_envs: int = 1
    eval_freq: int = 10_000
    n_eval_episodes: int = 5
    save_freq: int = 20_000
    live_compare: bool = False
    live_compare_freq: int | None = None
    live_compare_n_episodes: int | None = None
    live_compare_steps_per_phase: int = 10


@dataclass
class LoggingConfig:
    tensorboard: bool = True
    csv: bool = True
    verbose: int = 1


@dataclass
class GridConfig:
    """Grid network parameters (mirrors netgen.GridParams)."""
    x_number: int = 3
    y_number: int = 3
    x_length: float = 200.0
    y_length: float = 200.0
    lanes: int = 1
    attach_length: float = 0.0


@dataclass
class SpiderConfig:
    """Spider network parameters (mirrors netgen.SpiderParams)."""
    arm_number: int = 4
    circle_number: int = 3
    space_radius: float = 100.0
    lanes: int = 1
    omit_center: bool = False


@dataclass
class RandomNetConfig:
    """Random network parameters (mirrors netgen.RandomParams)."""
    iterations: int = 200
    max_distance: float = 300.0
    min_distance: float = 100.0
    min_angle: float = 45.0
    lanes: int = 1


@dataclass
class RouteConfig:
    """Route generation parameters (mirrors netgen.RouteParams)."""
    end_time: int = 3600
    period: float = 1.0
    seed: int = 42
    fringe_factor: float = 5.0
    validate: bool = True


@dataclass
class NetworkConfig:
    """Optional network generation config.

    When present in the main config, the network and routes are
    auto-generated before training, and ``sumo.net_file`` /
    ``sumo.route_file`` are filled automatically.
    """
    topology: str = "grid"  # "grid", "spider", or "random"
    output_dir: str = "nets/generated"
    name: str = "network"
    grid: GridConfig = field(default_factory=GridConfig)
    spider: SpiderConfig = field(default_factory=SpiderConfig)
    random: RandomNetConfig = field(default_factory=RandomNetConfig)
    routes: RouteConfig = field(default_factory=RouteConfig)


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    sumo: SumoConfig = field(default_factory=SumoConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    network: NetworkConfig | None = None


def _merge_dataclass(dc: object, overrides: dict[str, Any]) -> None:
    """Update a dataclass instance from a dict, ignoring unknown keys."""
    for key, value in overrides.items():
        if hasattr(dc, key):
            setattr(dc, key, value)


def load_config(path: str | Path) -> Config:
    """Load a YAML config file and return a validated Config object.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A fully populated Config dataclass.

    Raises:
        FileNotFoundError: If the config file does not exist.
        SystemExit: If SUMO_HOME is not set.
    """
    path = Path(path)
    if not path.exists():
        print(f"ERROR: Config file not found: {path}")
        sys.exit(1)

    with open(path) as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    cfg = Config()
    for section_name in ("experiment", "sumo", "env", "ppo", "training", "logging"):
        if section_name in raw:
            section_obj = getattr(cfg, section_name)
            _merge_dataclass(section_obj, raw[section_name])

    # Parse optional network generation section
    if "network" in raw and raw["network"] is not None:
        cfg.network = NetworkConfig()
        net_raw = raw["network"]
        # Merge top-level scalar fields
        for key in ("topology", "output_dir", "name"):
            if key in net_raw:
                setattr(cfg.network, key, net_raw[key])
        # Merge nested dataclasses (grid, spider, random, routes)
        for sub in ("grid", "spider", "random", "routes"):
            if sub in net_raw:
                _merge_dataclass(getattr(cfg.network, sub), net_raw[sub])

    _validate(cfg)
    return cfg


def _auto_generate_network(cfg: Config) -> None:
    """Auto-generate network and routes when a ``network`` section is present.

    Converts the :class:`NetworkConfig` to a :class:`NetGenConfig` and
    calls :func:`generate_scenario`.  If the output files already exist
    (same name, same output_dir), generation is skipped and the existing
    paths are reused.

    Side-effect: sets ``cfg.sumo.net_file`` and ``cfg.sumo.route_file``.
    """
    nc = cfg.network
    assert nc is not None

    out_dir = Path(nc.output_dir)
    net_path = out_dir / f"{nc.name}.net.xml"
    route_path = out_dir / f"{nc.name}.rou.xml"

    # Skip regeneration if outputs already exist
    if net_path.exists() and route_path.exists():
        print(
            f"  Network files already exist, skipping generation:\n"
            f"    net_file   : {net_path}\n"
            f"    route_file : {route_path}"
        )
        cfg.sumo.net_file = str(net_path)
        cfg.sumo.route_file = str(route_path)
        return

    # Lazy import to avoid pulling in sumolib/matplotlib at config-load time
    from traffic_rl.netgen import (
        NetGenConfig,
        GridParams,
        SpiderParams,
        RandomParams,
        RouteParams,
        generate_scenario,
    )

    # Convert our lightweight config dataclasses → netgen equivalents
    netgen_cfg = NetGenConfig(
        topology=nc.topology,
        output_dir=nc.output_dir,
        name=nc.name,
        grid=GridParams(
            x_number=nc.grid.x_number,
            y_number=nc.grid.y_number,
            x_length=nc.grid.x_length,
            y_length=nc.grid.y_length,
            lanes=nc.grid.lanes,
            attach_length=nc.grid.attach_length,
        ),
        spider=SpiderParams(
            arm_number=nc.spider.arm_number,
            circle_number=nc.spider.circle_number,
            space_radius=nc.spider.space_radius,
            lanes=nc.spider.lanes,
            omit_center=nc.spider.omit_center,
        ),
        random=RandomParams(
            iterations=nc.random.iterations,
            max_distance=nc.random.max_distance,
            min_distance=nc.random.min_distance,
            min_angle=nc.random.min_angle,
            lanes=nc.random.lanes,
        ),
        routes=RouteParams(
            end_time=nc.routes.end_time,
            period=nc.routes.period,
            seed=nc.routes.seed,
            fringe_factor=nc.routes.fringe_factor,
            validate=nc.routes.validate,
        ),
    )

    result = generate_scenario(netgen_cfg)
    cfg.sumo.net_file = str(result["net_file"])
    cfg.sumo.route_file = str(result["route_file"])


def _validate(cfg: Config) -> None:
    """Run basic validation checks on the config."""
    # Check SUMO_HOME
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        print(
            "ERROR: SUMO_HOME environment variable is not set.\n"
            "Install SUMO and set SUMO_HOME to the SUMO installation directory.\n"
            "  e.g. export SUMO_HOME=/usr/share/sumo\n"
            "See README.md for detailed instructions."
        )
        sys.exit(1)

    # Auto-generate network if the 'network' section is present
    if cfg.network is not None:
        _auto_generate_network(cfg)

    # Resolve scenario file paths
    # sumo-rl ships example nets; allow relative paths from SUMO_HOME/.. or cwd
    for attr in ("net_file", "route_file"):
        fpath = getattr(cfg.sumo, attr)
        if not fpath:
            continue
        p = Path(fpath)
        if p.exists():
            continue
        # Try relative to SUMO_HOME
        sumo_candidate = Path(sumo_home) / fpath
        if sumo_candidate.exists():
            setattr(cfg.sumo, attr, str(sumo_candidate))
            continue
        # Not found – warn but don't exit (user may fix later)
        print(
            f"WARNING: SUMO file not found: {fpath}\n"
            f"  Checked: {p.resolve()}\n"
            f"  Checked: {sumo_candidate}\n"
            f"  Make sure the file exists before running."
        )

    if cfg.env.mode not in ("single", "multi"):
        print(f"ERROR: env.mode must be 'single' or 'multi', got '{cfg.env.mode}'")
        sys.exit(1)

    if cfg.env.multi_policy not in ("independent", "shared"):
        print(
            "ERROR: env.multi_policy must be 'independent' or 'shared', "
            f"got '{cfg.env.multi_policy}'"
        )
        sys.exit(1)

    if cfg.training.num_envs < 1:
        print("ERROR: training.num_envs must be >= 1")
        sys.exit(1)

    if cfg.training.eval_freq < 1:
        print("ERROR: training.eval_freq must be >= 1")
        sys.exit(1)

    if cfg.training.save_freq < 1:
        print("ERROR: training.save_freq must be >= 1")
        sys.exit(1)

    if cfg.training.n_eval_episodes < 1:
        print("ERROR: training.n_eval_episodes must be >= 1")
        sys.exit(1)

    if (
        cfg.training.live_compare_freq is not None
        and cfg.training.live_compare_freq < 1
    ):
        print("ERROR: training.live_compare_freq must be >= 1 when set")
        sys.exit(1)

    if (
        cfg.training.live_compare_n_episodes is not None
        and cfg.training.live_compare_n_episodes < 1
    ):
        print("ERROR: training.live_compare_n_episodes must be >= 1 when set")
        sys.exit(1)

    if cfg.training.live_compare_steps_per_phase < 1:
        print("ERROR: training.live_compare_steps_per_phase must be >= 1")
        sys.exit(1)

    valid_rewards = ("diff-waiting-time", "queue", "pressure", "mixed")
    if cfg.env.reward_type not in valid_rewards:
        print(
            f"ERROR: env.reward_type must be one of {valid_rewards}, "
            f"got '{cfg.env.reward_type}'"
        )
        sys.exit(1)

    for key in ("waiting_time", "throughput", "emissions"):
        if key not in cfg.env.reward_weights:
            print(
                f"ERROR: env.reward_weights must include key '{key}'. "
                f"Got keys: {list(cfg.env.reward_weights.keys())}"
            )
            sys.exit(1)
        if key not in cfg.env.reward_scales:
            print(
                f"ERROR: env.reward_scales must include key '{key}'. "
                f"Got keys: {list(cfg.env.reward_scales.keys())}"
            )
            sys.exit(1)
        if float(cfg.env.reward_scales[key]) <= 0:
            print(
                f"ERROR: env.reward_scales['{key}'] must be > 0, "
                f"got {cfg.env.reward_scales[key]}"
            )
            sys.exit(1)


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Serialize a Config to a plain dict (for saving)."""
    from dataclasses import asdict
    return asdict(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    """Save the resolved config as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(config_to_dict(cfg), f, default_flow_style=False, sort_keys=False)
