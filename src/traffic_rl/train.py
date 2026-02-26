# Modified: 2026-02-25 02:03:04 +0300
"""Training loop: build env, create PPO model, train with callbacks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecEnv, VecMonitor

from traffic_rl.callbacks import build_callbacks
from traffic_rl.config import Config, save_config
from traffic_rl.envs import (
    make_env,
    make_multi_agent_env,
    make_multi_agent_raw_env,
    make_vec_env,
)
from traffic_rl.utils import (
    find_latest_checkpoint,
    make_run_dir,
    print_run_summary,
    resolve_device,
    set_seeds,
)


def train(cfg: Config, resume_dir: Path | None = None) -> Path:
    """Run the full PPO training pipeline.

    ``env.mode == "single"``:
        Standard PPO training (one model).
    ``env.mode == "multi"``:
        ``env.multi_policy == "shared"``: one shared PPO policy for all TLS.
        ``env.multi_policy == "independent"``: one PPO model per TLS.
    """
    set_seeds(cfg.experiment.seed)

    if cfg.env.mode == "multi":
        if cfg.env.multi_policy == "shared":
            return _train_multi_shared(cfg, resume_dir=resume_dir)
        return _train_multi_independent(cfg, resume_dir=resume_dir)
    return _train_single(cfg, resume_dir=resume_dir)


def _train_single(cfg: Config, resume_dir: Path | None = None) -> Path:
    """Standard single-policy training."""
    if resume_dir is not None:
        run_dir = resume_dir
        checkpoint_path, completed_steps = find_latest_checkpoint(run_dir)
        remaining_steps = cfg.training.total_timesteps - completed_steps
        if remaining_steps <= 0:
            print(
                f"Training already completed: {completed_steps} / "
                f"{cfg.training.total_timesteps} steps. Nothing to do."
            )
            return run_dir
        print(f"Resuming from checkpoint: {checkpoint_path}")
        print(f"  Completed steps : {completed_steps}")
        print(f"  Remaining steps : {remaining_steps}")
    else:
        run_dir = make_run_dir(cfg)
        save_config(cfg, run_dir / "config_resolved.yaml")
        checkpoint_path = None
        completed_steps = 0

    print_run_summary(cfg, run_dir)
    device = resolve_device(cfg.experiment.device)

    if cfg.training.num_envs > 1:
        env = make_vec_env(cfg, n_envs=cfg.training.num_envs)
    else:
        env = make_env(cfg)

    tb_log_dir = str(run_dir / "logs") if cfg.logging.tensorboard else None
    if checkpoint_path is not None:
        model = PPO.load(
            str(checkpoint_path),
            env=env,
            device=device,
            tensorboard_log=tb_log_dir,
        )
        model.num_timesteps = completed_steps
        print(f"  Loaded model from: {checkpoint_path}")
    else:
        model = _build_ppo(cfg, env, device=device, tensorboard_log=tb_log_dir)

    _set_model_logger(model, cfg, run_dir / "logs")
    callbacks = build_callbacks(cfg, run_dir)

    if resume_dir is not None:
        print(
            f"\nResuming training: {completed_steps} done, "
            f"target {cfg.training.total_timesteps} total timesteps...\n"
        )
        model.learn(
            total_timesteps=cfg.training.total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
        )
    else:
        print(f"\nStarting training for {cfg.training.total_timesteps} timesteps...\n")
        model.learn(
            total_timesteps=cfg.training.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )

    final_path = run_dir / "final_model"
    model.save(str(final_path))
    print(f"\nFinal model saved to: {final_path}.zip")

    env.close()
    _close_eval_envs(callbacks)
    print(f"Training complete. All outputs in: {run_dir}")
    return run_dir


def _train_multi_shared(cfg: Config, resume_dir: Path | None = None) -> Path:
    """Train one shared PPO policy across all traffic-light agents."""
    if resume_dir is not None:
        run_dir = resume_dir
        checkpoint_path, completed_steps = find_latest_checkpoint(run_dir)
        remaining_steps = cfg.training.total_timesteps - completed_steps
        if remaining_steps <= 0:
            print(
                f"Training already completed: {completed_steps} / "
                f"{cfg.training.total_timesteps} steps. Nothing to do."
            )
            return run_dir
        print(f"Resuming from checkpoint: {checkpoint_path}")
        print(f"  Completed steps : {completed_steps}")
        print(f"  Remaining steps : {remaining_steps}")
    else:
        run_dir = make_run_dir(cfg)
        save_config(cfg, run_dir / "config_resolved.yaml")
        checkpoint_path = None
        completed_steps = 0

    print_run_summary(cfg, run_dir)
    device = resolve_device(cfg.experiment.device)
    print("  Mode: multi-agent (shared PPO policy)")
    env = make_multi_agent_env(cfg)

    tb_log_dir = str(run_dir / "logs") if cfg.logging.tensorboard else None
    if checkpoint_path is not None:
        model = PPO.load(
            str(checkpoint_path),
            env=env,
            device=device,
            tensorboard_log=tb_log_dir,
        )
        model.num_timesteps = completed_steps
        print(f"  Loaded model from: {checkpoint_path}")
    else:
        model = _build_ppo(cfg, env, device=device, tensorboard_log=tb_log_dir)

    _set_model_logger(model, cfg, run_dir / "logs")
    callbacks = build_callbacks(cfg, run_dir)

    if resume_dir is not None:
        model.learn(
            total_timesteps=cfg.training.total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=False,
        )
    else:
        model.learn(
            total_timesteps=cfg.training.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )

    final_path = run_dir / "final_model"
    model.save(str(final_path))
    print(f"\nFinal model saved to: {final_path}.zip")

    env.close()
    _close_eval_envs(callbacks)
    print(f"Shared multi-agent training complete. Outputs in: {run_dir}")
    return run_dir


def _train_multi_independent(cfg: Config, resume_dir: Path | None = None) -> Path:
    """Train one PPO model per traffic-light intersection."""
    if resume_dir is not None:
        run_dir = resume_dir
    else:
        run_dir = make_run_dir(cfg)
        save_config(cfg, run_dir / "config_resolved.yaml")

    print_run_summary(cfg, run_dir)
    device = resolve_device(cfg.experiment.device)
    print("  Mode: multi-agent (independent PPO per intersection)")

    agent_ids = _discover_multi_agent_ids(cfg)
    if not agent_ids:
        raise RuntimeError("No traffic-signal agents found for multi-agent training.")
    print(f"  Traffic-signal agents: {len(agent_ids)}")
    print(f"  IDs: {agent_ids}")

    models_root = run_dir / "multi_models"
    models_root.mkdir(parents=True, exist_ok=True)

    id_to_dir: dict[str, str] | None = None
    if resume_dir is not None:
        id_to_dir = _load_multi_manifest(run_dir)
    if id_to_dir is None:
        id_to_dir = _build_agent_dir_map(agent_ids)
        _save_multi_manifest(run_dir, id_to_dir)
    else:
        # Keep existing mapping stable on resume, but add any newly-seen ids.
        if any(agent_id not in id_to_dir for agent_id in agent_ids):
            used = set(id_to_dir.values())
            for agent_id in agent_ids:
                if agent_id in id_to_dir:
                    continue
                base = _sanitize_agent_id(agent_id)
                name = base
                suffix = 2
                while name in used:
                    name = f"{base}_{suffix}"
                    suffix += 1
                id_to_dir[agent_id] = name
                used.add(name)
            _save_multi_manifest(run_dir, id_to_dir)

    for idx, agent_id in enumerate(agent_ids, start=1):
        agent_dir = models_root / id_to_dir[agent_id]
        (agent_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (agent_dir / "best_model").mkdir(parents=True, exist_ok=True)
        (agent_dir / "logs").mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print(f"  [{idx}/{len(agent_ids)}] Training controller for TLS '{agent_id}'")
        print(f"  Output dir: {agent_dir}")
        print("=" * 60)

        train_env = make_env(cfg, controlled_ts_id=agent_id)
        eval_env = make_env(cfg, controlled_ts_id=agent_id)
        callbacks = _build_independent_callbacks(cfg, agent_dir, eval_env)

        tb_log_dir = str(agent_dir / "logs") if cfg.logging.tensorboard else None
        checkpoint_path: Path | None = None
        completed_steps = 0

        if resume_dir is not None:
            try:
                checkpoint_path, completed_steps = find_latest_checkpoint(agent_dir)
                remaining_steps = cfg.training.total_timesteps - completed_steps
                if remaining_steps <= 0:
                    print(
                        f"  Already completed: {completed_steps} / "
                        f"{cfg.training.total_timesteps}. Skipping."
                    )
                    train_env.close()
                    _close_eval_envs(callbacks)
                    continue
                print(f"  Resuming from: {checkpoint_path}")
                print(f"    completed: {completed_steps}")
                print(f"    remaining: {remaining_steps}")
            except FileNotFoundError:
                checkpoint_path = None
                completed_steps = 0
                print("  No checkpoint found, starting fresh.")

        if checkpoint_path is not None:
            model = PPO.load(
                str(checkpoint_path),
                env=train_env,
                device=device,
                tensorboard_log=tb_log_dir,
            )
            model.num_timesteps = completed_steps
        else:
            model = _build_ppo(
                cfg,
                train_env,
                device=device,
                tensorboard_log=tb_log_dir,
            )

        _set_model_logger(model, cfg, agent_dir / "logs")

        if checkpoint_path is not None:
            model.learn(
                total_timesteps=cfg.training.total_timesteps,
                callback=callbacks,
                progress_bar=True,
                reset_num_timesteps=False,
            )
        else:
            model.learn(
                total_timesteps=cfg.training.total_timesteps,
                callback=callbacks,
                progress_bar=True,
            )

        final_path = agent_dir / "final_model"
        model.save(str(final_path))
        print(f"  Saved final model: {final_path}.zip")

        train_env.close()
        _close_eval_envs(callbacks)

    print(f"\nIndependent multi-agent training complete. Outputs in: {run_dir}")
    return run_dir


def _build_ppo(cfg: Config, env: Any, device: str, tensorboard_log: str | None) -> PPO:
    """Construct a PPO model from config."""
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=cfg.ppo.learning_rate,
        n_steps=cfg.ppo.n_steps,
        batch_size=cfg.ppo.batch_size,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        clip_range=cfg.ppo.clip_range,
        ent_coef=cfg.ppo.ent_coef,
        vf_coef=cfg.ppo.vf_coef,
        max_grad_norm=cfg.ppo.max_grad_norm,
        n_epochs=cfg.ppo.n_epochs,
        seed=cfg.experiment.seed,
        device=device,
        verbose=cfg.logging.verbose,
        tensorboard_log=tensorboard_log,
    )


def _set_model_logger(model: PPO, cfg: Config, folder: Path) -> None:
    """Attach SB3 logger to a model."""
    log_formats = []
    if cfg.logging.tensorboard:
        log_formats.append("tensorboard")
    if cfg.logging.csv:
        log_formats.append("csv")
    log_formats.append("stdout")

    logger = configure_logger(
        folder=str(folder),
        format_strings=log_formats,
    )
    model.set_logger(logger)


def _build_independent_callbacks(
    cfg: Config,
    agent_dir: Path,
    eval_env: Any,
) -> list[BaseCallback]:
    """Build callbacks for one independently-trained TLS controller."""
    eval_env = _ensure_monitor_wrapper(eval_env)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(cfg.training.save_freq, 1),
        save_path=str(agent_dir / "checkpoints"),
        name_prefix="rl_model",
        verbose=cfg.logging.verbose,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(agent_dir / "best_model"),
        log_path=str(agent_dir / "logs"),
        eval_freq=max(cfg.training.eval_freq, 1),
        n_eval_episodes=cfg.training.n_eval_episodes,
        deterministic=True,
        verbose=cfg.logging.verbose,
    )
    return [checkpoint_cb, eval_cb]


def _ensure_monitor_wrapper(env: Any) -> Any:
    """Ensure eval env has Monitor/VecMonitor for accurate EvalCallback stats."""
    if isinstance(env, VecEnv):
        if isinstance(env, VecMonitor):
            return env
        return VecMonitor(env)
    if isinstance(env, Monitor):
        return env
    return Monitor(env)


def _close_eval_envs(callbacks: list[BaseCallback]) -> None:
    """Close eval envs attached to callback list."""
    for cb in callbacks:
        if hasattr(cb, "eval_env") and cb.eval_env is not None:
            cb.eval_env.close()


def _discover_multi_agent_ids(cfg: Config) -> list[str]:
    """Discover TLS ids from the raw PettingZoo environment."""
    env = make_multi_agent_raw_env(cfg)
    try:
        observations, infos = env.reset()
        if env.agents:
            return list(env.agents)
        return list(observations.keys())
    finally:
        env.close()


def _build_agent_dir_map(agent_ids: list[str]) -> dict[str, str]:
    """Create stable, filesystem-safe per-agent directory names."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for agent_id in agent_ids:
        base = _sanitize_agent_id(agent_id)
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        mapping[agent_id] = name
        used.add(name)
    return mapping


def _save_multi_manifest(run_dir: Path, id_to_dir: dict[str, str]) -> None:
    """Persist mapping of traffic-signal ids to model subdirectories."""
    manifest = {
        "policy_mode": "independent_per_tls",
        "id_to_dir": id_to_dir,
    }
    manifest_path = run_dir / "multi_models" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


def _sanitize_agent_id(agent_id: str) -> str:
    """Convert raw traffic-signal id to a filesystem-safe base name."""
    base = re.sub(r"[^A-Za-z0-9._-]", "_", agent_id).strip("_")
    return base or "agent"


def _load_multi_manifest(run_dir: Path) -> dict[str, str] | None:
    """Load existing TLS-id -> model-dir mapping if available."""
    manifest_path = run_dir / "multi_models" / "manifest.json"
    if not manifest_path.exists():
        return None
    with open(manifest_path) as f:
        manifest = json.load(f)
    id_to_dir = manifest.get("id_to_dir", {})
    if not isinstance(id_to_dir, dict):
        return None
    return {str(k): str(v) for k, v in id_to_dir.items()}
