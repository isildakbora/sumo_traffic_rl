# Modified: 2026-02-26 02:17:25 +0300
"""Environment factory: create SUMO-RL envs with wrappers for SB3."""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from traffic_rl.config import Config
from traffic_rl.rewards import get_reward_fn
from traffic_rl.utils import check_traci_runtime


def _patch_sumo_rl_pettingzoo_compat() -> None:
    """Fix PettingZoo 1.25+ / sumo-rl 1.4.5 compatibility.

    PettingZoo 1.25 changed ``pettingzoo.utils.agent_selector`` from a
    directly-importable class to a module containing the class.  sumo-rl
    1.4.5 does ``from pettingzoo.utils import agent_selector`` and then
    calls ``agent_selector(self.agents)`` — which fails because it's now
    calling a module, not a class.

    This function patches the sumo-rl module's reference so the call works.
    It's safe to call multiple times and is a no-op on older PettingZoo
    versions where ``agent_selector`` is already a class.
    """
    import sumo_rl.environment.env as senv
    from pettingzoo.utils import agent_selector as _agent_selector_ref

    if isinstance(_agent_selector_ref, type):
        return  # Already a class (older PettingZoo) — nothing to patch
    # It's a module — extract the actual class from within it
    senv.agent_selector = _agent_selector_ref.agent_selector


def _build_env_kwargs(cfg: Config) -> dict[str, Any]:
    """Build the keyword arguments for sumo-rl gymnasium env."""
    reward_fn = get_reward_fn(
        cfg.env.reward_type,
        reward_weights=cfg.env.reward_weights,
        reward_scales=cfg.env.reward_scales,
    )

    kwargs: dict[str, Any] = {
        "net_file": cfg.sumo.net_file,
        "route_file": cfg.sumo.route_file,
        "use_gui": cfg.sumo.use_gui,
        "num_seconds": cfg.sumo.num_seconds,
        "yellow_time": cfg.sumo.yellow_time,
        "min_green": cfg.sumo.min_green,
        "max_green": cfg.sumo.max_green,
        "single_agent": True,
    }

    if reward_fn is not None:
        kwargs["reward_fn"] = reward_fn

    # Merge any extra kwargs from config
    kwargs.update(cfg.env.extra_kwargs or {})
    return kwargs


def make_env(
    cfg: Config,
    csv_path: str | None = None,
    controlled_ts_id: str | None = None,
) -> gym.Env:
    """Create a single SUMO-RL Gymnasium environment with wrappers.

    Args:
        cfg: Experiment configuration.
        csv_path: Optional path for SUMO-RL CSV output.
        controlled_ts_id: Optional TLS id to control in single-agent mode.
            If provided, this intersection is moved to index 0 internally so
            the single-agent policy acts on it.

    Returns:
        Wrapped Gymnasium environment.
    """
    check_traci_runtime()
    import sumo_rl  # noqa: F401 – registers the gymnasium env

    kwargs = _build_env_kwargs(cfg)
    if csv_path is not None:
        kwargs["out_csv_name"] = csv_path

    env = gym.make("sumo-rl-v0", **kwargs)

    # In single-agent mode on multi-TLS networks, restore default SUMO
    # cycling for uncontrolled intersections so they don't freeze.
    if cfg.env.auto_cycle_uncontrolled:
        from traffic_rl.wrappers import AutoCycleUncontrolledWrapper
        env = AutoCycleUncontrolledWrapper(
            env, controlled_ts_id=controlled_ts_id
        )

    env = RecordEpisodeStatistics(env)
    return env


def make_env_fn(
    cfg: Config,
    csv_path: str | None = None,
    controlled_ts_id: str | None = None,
) -> Callable[[], gym.Env]:
    """Return a callable that creates a fresh env (for VecEnv factories).

    Args:
        cfg: Experiment configuration.
        csv_path: Optional CSV output path.
        controlled_ts_id: Optional TLS id to control in single-agent mode.

    Returns:
        A zero-argument callable that produces a Gymnasium env.
    """
    def _thunk() -> gym.Env:
        return make_env(
            cfg,
            csv_path=csv_path,
            controlled_ts_id=controlled_ts_id,
        )
    return _thunk


def make_vec_env(
    cfg: Config,
    n_envs: int = 1,
    normalize: bool = False,
) -> DummyVecEnv | VecNormalize:
    """Create a vectorized environment for parallel training.

    Uses DummyVecEnv (in-process) because SUMO TraCI connections are not
    trivially picklable for SubprocVecEnv. For most single-intersection
    scenarios DummyVecEnv is sufficient.

    Args:
        cfg: Experiment configuration.
        n_envs: Number of parallel environments.
        normalize: Whether to wrap with VecNormalize for observation normalization.

    Returns:
        A vectorized (and optionally normalized) environment.
    """
    env_fns = [make_env_fn(cfg) for _ in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)

    if normalize:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

    return vec_env


def make_multi_agent_env(cfg: Config) -> Any:
    """Create a multi-agent PettingZoo env with parameter sharing for SB3.

    Uses sumo-rl's PettingZoo parallel API where each traffic signal is
    an independent agent.  SuperSuit converts the PettingZoo parallel env
    into an SB3-compatible VecEnv so that all agents share a single PPO
    network (parameter sharing).

    Args:
        cfg: Experiment configuration.

    Returns:
        An SB3-compatible vectorized environment with one "sub-env"
        per traffic signal agent.
    """
    check_traci_runtime()
    import sumo_rl
    import supersuit as ss

    _patch_sumo_rl_pettingzoo_compat()

    reward_fn = get_reward_fn(
        cfg.env.reward_type,
        reward_weights=cfg.env.reward_weights,
        reward_scales=cfg.env.reward_scales,
    )

    pz_kwargs: dict[str, Any] = {
        "net_file": cfg.sumo.net_file,
        "route_file": cfg.sumo.route_file,
        "use_gui": cfg.sumo.use_gui,
        "num_seconds": cfg.sumo.num_seconds,
        "yellow_time": cfg.sumo.yellow_time,
        "min_green": cfg.sumo.min_green,
        "max_green": cfg.sumo.max_green,
    }

    if reward_fn is not None:
        pz_kwargs["reward_fn"] = reward_fn

    # Merge any extra kwargs from config
    pz_kwargs.update(cfg.env.extra_kwargs or {})

    env = sumo_rl.parallel_env(**pz_kwargs)

    # sumo-rl 1.4.5 doesn't set render_mode on its PettingZoo env,
    # but SuperSuit 3.10+ requires it.  Patch it in.
    if not hasattr(env.unwrapped, "render_mode"):
        env.unwrapped.render_mode = None

    # SuperSuit: convert PettingZoo parallel → SB3-compatible VecEnv
    # pettingzoo_env_to_vec_env_v1 stacks all agents into a batch dim
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(
        env,
        num_vec_envs=1,
        num_cpus=1,
        base_class="stable_baselines3",
    )

    # SuperSuit's ConcatVecEnv doesn't implement seed(), but SB3's
    # VecEnvWrapper.seed() delegates to self.venv.seed().  Patch seed()
    # on every layer of the wrapper chain that lacks it.
    target = env
    while target is not None:
        if not hasattr(target, "seed"):
            n = getattr(target, "num_envs", 1)
            target.seed = lambda seed=None, _n=n: [None] * _n
        target = getattr(target, "venv", None)

    return env


def make_multi_agent_raw_env(cfg: Config) -> Any:
    """Create a raw PettingZoo parallel env (no SuperSuit wrapping).

    Used for baseline evaluation in multi-agent mode, where we need
    direct access to per-agent observations and actions.

    Args:
        cfg: Experiment configuration.

    Returns:
        A PettingZoo parallel environment.
    """
    check_traci_runtime()
    import sumo_rl

    _patch_sumo_rl_pettingzoo_compat()

    reward_fn = get_reward_fn(
        cfg.env.reward_type,
        reward_weights=cfg.env.reward_weights,
        reward_scales=cfg.env.reward_scales,
    )

    pz_kwargs: dict[str, Any] = {
        "net_file": cfg.sumo.net_file,
        "route_file": cfg.sumo.route_file,
        "use_gui": cfg.sumo.use_gui,
        "num_seconds": cfg.sumo.num_seconds,
        "yellow_time": cfg.sumo.yellow_time,
        "min_green": cfg.sumo.min_green,
        "max_green": cfg.sumo.max_green,
    }

    if reward_fn is not None:
        pz_kwargs["reward_fn"] = reward_fn

    pz_kwargs.update(cfg.env.extra_kwargs or {})

    return sumo_rl.parallel_env(**pz_kwargs)


def make_eval_env(cfg: Config) -> Any:
    """Create an environment configured for evaluation (no CSV output).

    For multi-agent mode, returns an SB3-compatible VecEnv (via SuperSuit).
    For single-agent mode, returns a standard Gymnasium env.
    """
    if cfg.env.mode == "multi":
        return make_multi_agent_env(cfg)
    return make_env(cfg, csv_path=None)
