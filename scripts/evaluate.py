#!/usr/bin/env python3
"""CLI entrypoint for evaluating a trained PPO model and comparing to baseline.

Usage:
    python scripts/evaluate.py --run_dir outputs/ppo_traffic/20240101_120000 --model best_model
    python scripts/evaluate.py --run_dir outputs/ppo_traffic/20240101_120000 --model final_model --episodes 10
    python scripts/evaluate.py --run_dir outputs/ppo_traffic/20240101_120000 --baseline_only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src/ to path so traffic_rl is importable without pip install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from traffic_rl.baselines import compare_baseline_vs_model, evaluate_baseline
from traffic_rl.config import load_config
from traffic_rl.eval import run_evaluation
from traffic_rl.metrics import aggregate_episodes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO model and compare with fixed-time baseline."
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="Path to the training run directory (contains config_resolved.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_model",
        help="Model name/path within run_dir (default: best_model).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes (default: 5).",
    )
    parser.add_argument(
        "--baseline_only",
        action="store_true",
        help="Only run the fixed-time baseline (skip model evaluation).",
    )
    parser.add_argument(
        "--steps_per_phase",
        type=int,
        default=10,
        help="Steps per green phase for the fixed-time baseline (default: 10).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        print(f"ERROR: config_resolved.yaml not found in {run_dir}")
        sys.exit(1)

    cfg = load_config(config_path)

    # --- Baseline ---
    print("\n" + "=" * 60)
    print("  Fixed-Time Baseline Evaluation")
    print("=" * 60)
    baseline_episodes = evaluate_baseline(
        cfg,
        n_episodes=args.episodes,
        steps_per_phase=args.steps_per_phase,
    )
    baseline_summary = aggregate_episodes(baseline_episodes)

    if args.baseline_only:
        _print_summary("Baseline", baseline_summary)
        return

    # --- Trained model ---
    print("\n" + "=" * 60)
    print("  PPO Model Evaluation")
    print("=" * 60)
    model_summary = run_evaluation(
        run_dir,
        model_name=args.model,
        n_episodes=args.episodes,
    )

    # --- Comparison ---
    print("\n" + "=" * 60)
    print("  Comparison: Baseline vs PPO")
    print("=" * 60)
    comparison_df = compare_baseline_vs_model(baseline_summary, model_summary)
    print(comparison_df.to_string(index=False))

    # Save comparison CSV
    comparison_csv = run_dir / "comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)
    print(f"\nComparison saved to: {comparison_csv}")


def _print_summary(label: str, summary: dict) -> None:
    """Print a metrics summary to console."""
    print(f"\n--- {label} Summary ---")
    for key, val in summary.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
