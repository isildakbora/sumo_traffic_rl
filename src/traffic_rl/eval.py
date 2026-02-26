# Modified: 2026-02-25 01:57:13 +0300
"""Evaluation: run trained model(s) and compute metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from traffic_rl.animate import (
    _get_all_traffic_signals,
    _get_traffic_signal,
    VehicleSnapshot,
    collect_step_metrics,
)
from traffic_rl.config import Config, load_config
from traffic_rl.envs import make_env, make_multi_agent_raw_env
from traffic_rl.metrics import EpisodeMetrics, aggregate_episodes

ModelBundle = PPO | dict[str, PPO]


def evaluate_model(
    model: ModelBundle,
    cfg: Config,
    n_episodes: int = 5,
    deterministic: bool = True,
) -> list[EpisodeMetrics]:
    """Run evaluation episodes and collect per-episode metrics.

    ``model`` can be:
    - a single PPO policy (single mode or shared multi-agent policy)
    - a dict of per-agent PPO policies (independent multi-agent setup)
    """
    if cfg.env.mode == "multi":
        return _evaluate_model_multi(model, cfg, n_episodes, deterministic)
    if isinstance(model, dict):
        raise TypeError("Single-agent evaluation expects one PPO model, got dict.")
    return _evaluate_model_single(model, cfg, n_episodes, deterministic)


def _evaluate_model_single(
    model: PPO,
    cfg: Config,
    n_episodes: int = 5,
    deterministic: bool = True,
) -> list[EpisodeMetrics]:
    """Evaluate in single-agent mode (standard Gymnasium loop)."""
    episodes: list[EpisodeMetrics] = []

    for ep in range(n_episodes):
        env = make_env(cfg)
        obs, info = env.reset()
        ep_metrics = EpisodeMetrics()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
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
                    x=0.0, y=0.0,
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
        print(f"  Episode {ep + 1}/{n_episodes}: reward={ep_metrics.total_reward:.2f}, "
              f"steps={ep_metrics.num_steps}")

    return episodes


def _evaluate_model_multi(
    model: ModelBundle,
    cfg: Config,
    n_episodes: int = 5,
    deterministic: bool = True,
) -> list[EpisodeMetrics]:
    """Evaluate in multi-agent mode using raw PettingZoo parallel env.

    Uses the raw env (not SuperSuit VecEnv) for direct TraCI access.
    Supports either:
    - shared model: one PPO reused for all agents
    - independent models: dict agent_id -> PPO
    """
    episodes: list[EpisodeMetrics] = []

    for ep in range(n_episodes):
        env = make_multi_agent_raw_env(cfg)
        observations, infos = env.reset()
        ep_metrics = EpisodeMetrics()

        # Unwrap to SUMO env for TraCI
        uw = env
        while not hasattr(uw, "traffic_signals"):
            if hasattr(uw, "env"):
                uw = uw.env
            elif hasattr(uw, "aec_env"):
                uw = uw.aec_env
            else:
                break

        while env.agents:
            # Per-agent action predictions
            actions = {}
            for agent_id in env.agents:
                if isinstance(model, dict):
                    if agent_id not in model:
                        raise KeyError(
                            f"Missing PPO model for agent '{agent_id}'. "
                            f"Available models: {list(model.keys())}"
                        )
                    action, _ = model[agent_id].predict(
                        observations[agent_id],
                        deterministic=deterministic,
                    )
                else:
                    action, _ = model.predict(
                        observations[agent_id],
                        deterministic=deterministic,
                    )
                actions[agent_id] = int(action)

            observations, rewards, terminations, truncations, infos = env.step(actions)

            step_reward = sum(rewards.values())
            ep_metrics.total_reward += float(step_reward)
            ep_metrics.num_steps += 1
            ep_metrics.step_rewards.append(float(step_reward))

            # Collect TraCI metrics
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
        print(f"  Episode {ep + 1}/{n_episodes}: reward={ep_metrics.total_reward:.2f}, "
              f"steps={ep_metrics.num_steps}")

    return episodes


def run_evaluation(
    run_dir: str | Path,
    model_name: str = "best_model",
    n_episodes: int = 5,
) -> dict[str, Any]:
    """Full evaluation pipeline: load model, run episodes, save results.

    Args:
        run_dir: Path to the training run directory.
        model_name: Name of the model file (without .zip) or subdirectory.
        n_episodes: Number of evaluation episodes.

    Returns:
        Aggregated metrics dict.
    """
    run_dir = Path(run_dir)

    # Load config
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    cfg = load_config(config_path)

    # Locate and load model(s)
    model, model_ref = load_models_for_run(run_dir, cfg, model_name=model_name)
    print(f"Loading model from: {model_ref}")

    # Run evaluation
    print(f"\nRunning {n_episodes} evaluation episodes...")
    episodes = evaluate_model(model, cfg, n_episodes=n_episodes)

    # Aggregate
    summary = aggregate_episodes(episodes)
    summary["model_path"] = model_ref
    summary["run_dir"] = str(run_dir)

    # Save results
    _save_results(summary, episodes, run_dir)

    return summary


def load_models_for_run(
    run_dir: str | Path,
    cfg: Config,
    model_name: str = "best_model",
) -> tuple[ModelBundle, str]:
    """Load one shared PPO model or per-agent independent PPO models."""
    run_dir = Path(run_dir)

    if cfg.env.mode == "multi":
        independent = _load_independent_models(run_dir, model_name)
        if independent is not None:
            models, label = independent
            return models, label

    # Fallback: shared single model
    model_path = _find_model(run_dir, model_name)
    return PPO.load(str(model_path)), str(model_path)


def _load_independent_models(
    run_dir: Path,
    model_name: str,
) -> tuple[dict[str, PPO], str] | None:
    """Load per-agent PPO models from ``multi_models/`` if present."""
    models_root = run_dir / "multi_models"
    manifest_path = models_root / "manifest.json"
    if not manifest_path.exists():
        return None

    with open(manifest_path) as f:
        manifest = json.load(f)

    id_to_dir = manifest.get("id_to_dir", {})
    if not isinstance(id_to_dir, dict) or not id_to_dir:
        return None

    models: dict[str, PPO] = {}
    for agent_id, dir_name in id_to_dir.items():
        agent_dir = models_root / str(dir_name)
        model_path = _find_agent_model(agent_dir, model_name)
        models[str(agent_id)] = PPO.load(str(model_path))

    if not models:
        return None
    return models, str(models_root)


def _find_agent_model(agent_dir: Path, model_name: str) -> Path:
    """Locate a model file inside one agent directory."""
    if model_name == "best_model":
        candidates = [
            agent_dir / "best_model" / "best_model.zip",
            agent_dir / "best_model.zip",
            agent_dir / "best_model",
        ]
    elif model_name == "final_model":
        candidates = [
            agent_dir / "final_model.zip",
            agent_dir / "final_model",
        ]
    else:
        candidates = [
            agent_dir / model_name / "best_model.zip",
            agent_dir / f"{model_name}.zip",
            agent_dir / model_name,
        ]

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Model not found for agent dir {agent_dir}. Tried: {[str(c) for c in candidates]}"
    )


def _find_model(run_dir: Path, model_name: str) -> Path:
    """Locate the model file within the run directory."""
    # Try direct path (e.g., "best_model" -> "best_model/best_model.zip")
    candidates = [
        run_dir / model_name / "best_model.zip",
        run_dir / f"{model_name}.zip",
        run_dir / model_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Model not found. Tried: {[str(c) for c in candidates]}"
    )


def _save_results(
    summary: dict[str, Any],
    episodes: list[EpisodeMetrics],
    run_dir: Path,
) -> None:
    """Save evaluation results as JSON and CSV."""
    # JSON summary
    json_path = run_dir / "eval_results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # CSV with per-episode data
    rows = []
    for i, ep in enumerate(episodes):
        rows.append({
            "episode": i,
            "total_reward": ep.total_reward,
            "num_steps": ep.num_steps,
            "avg_waiting_time": ep.avg_waiting_time,
            "avg_queue_length": ep.avg_queue_length,
        })
    csv_path = run_dir / "eval_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Per-episode CSV: {csv_path}")
