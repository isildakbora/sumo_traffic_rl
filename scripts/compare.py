#!/usr/bin/env python3
# Modified: 2026-02-25 01:57:13 +0300
"""CLI: compare Fixed-Time, Max-Pressure, and PPO controllers.

Runs evaluation episodes for each scheme, prints a comparison table,
and optionally renders a side-by-side animation.

Usage examples:

  # Full comparison (metrics only)
  python scripts/compare.py \\
      --run_dir outputs/ppo_traffic/20240101_120000 \\
      --episodes 3

  # With side-by-side animation (MP4)
  python scripts/compare.py \\
      --run_dir outputs/ppo_traffic/20240101_120000 \\
      --episodes 1 --animate --format mp4

  # Animation only, GIF, limited to 50 frames
  python scripts/compare.py \\
      --run_dir outputs/ppo_traffic/20240101_120000 \\
      --episodes 1 --animate --format gif --max-frames 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from traffic_rl.animate import (
    collect_episode,
    render_comparison_animation,
)
from traffic_rl.baselines import (
    FixedTimeController,
    MaxPressureController,
    build_comparison_table,
    evaluate_controller,
    render_comparison_chart,
)
from traffic_rl.config import load_config
from traffic_rl.eval import evaluate_model, load_models_for_run
from traffic_rl.metrics import aggregate_episodes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Fixed-Time, Max-Pressure, and PPO controllers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run_dir", type=str, required=True,
        help="Training run directory (contains config_resolved.yaml + model).",
    )
    parser.add_argument(
        "--model", type=str, default="best_model",
        help="Model name within run_dir (default: best_model).",
    )
    parser.add_argument(
        "--episodes", type=int, default=3,
        help="Evaluation episodes per controller (default: 3).",
    )
    parser.add_argument(
        "--steps_per_phase", type=int, default=10,
        help="Steps per phase for fixed-time controller (default: 10).",
    )
    parser.add_argument(
        "--animate", action="store_true",
        help="Produce a side-by-side animation comparing all three controllers.",
    )
    parser.add_argument(
        "--format", type=str, default="mp4", choices=["mp4", "gif"],
        help="Animation output format (default: mp4).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Cap the number of animation frames (default: all steps).",
    )
    parser.add_argument(
        "--fps", type=int, default=5,
        help="Animation frames per second (default: 5).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        print(f"ERROR: config_resolved.yaml not found in {run_dir}")
        sys.exit(1)

    cfg = load_config(config_path)

    # Locate PPO model(s)
    model, model_ref = load_models_for_run(run_dir, cfg, model_name=args.model)
    print(f"Loading PPO model from: {model_ref}")

    # ======================================================================
    #  Metrics evaluation
    # ======================================================================
    sep = "=" * 64
    summaries: dict[str, dict] = {}

    # --- Fixed-Time ---
    print(f"\n{sep}")
    print("  Fixed-Time Controller")
    print(sep)
    ft_ctrl = FixedTimeController(n_actions=4, steps_per_phase=args.steps_per_phase)
    ft_episodes = evaluate_controller(ft_ctrl, cfg, n_episodes=args.episodes)
    summaries["fixed_time"] = aggregate_episodes(ft_episodes)

    # --- Max-Pressure ---
    print(f"\n{sep}")
    print("  Max-Pressure Controller")
    print(sep)
    mp_ctrl = MaxPressureController()
    mp_episodes = evaluate_controller(mp_ctrl, cfg, n_episodes=args.episodes)
    summaries["max_pressure"] = aggregate_episodes(mp_episodes)

    # --- PPO ---
    print(f"\n{sep}")
    print("  PPO Agent")
    print(sep)
    ppo_episodes = evaluate_model(model, cfg, n_episodes=args.episodes)
    summaries["ppo"] = aggregate_episodes(ppo_episodes)

    # --- Comparison table ---
    print(f"\n{sep}")
    print("  Comparison Table")
    print(sep)
    table = build_comparison_table(summaries)
    print(table.to_string(index=False))

    # Save results
    results_path = run_dir / "comparison_3way.json"
    with open(results_path, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    table_path = run_dir / "comparison_3way.csv"
    table.to_csv(table_path, index=False)
    print(f"Table saved to:   {table_path}")

    # --- Bar chart dashboard ---
    chart_path = run_dir / "comparison_chart.png"
    render_comparison_chart(summaries, chart_path)

    # ======================================================================
    #  Animation
    # ======================================================================
    if args.animate:
        print(f"\n{sep}")
        print("  Generating side-by-side animation")
        print(sep)

        print("  Collecting Fixed-Time episode...")
        ft_data = collect_episode(cfg, controller=ft_ctrl, max_steps=args.max_frames)
        print(f"    {len(ft_data)} steps collected")

        print("  Collecting Max-Pressure episode...")
        mp_ctrl_anim = MaxPressureController()
        mp_data = collect_episode(cfg, controller=mp_ctrl_anim, max_steps=args.max_frames)
        print(f"    {len(mp_data)} steps collected")

        print("  Collecting PPO episode...")
        ppo_data = collect_episode(cfg, model=model, max_steps=args.max_frames)
        print(f"    {len(ppo_data)} steps collected")

        anim_path = run_dir / f"comparison.{args.format}"
        render_comparison_animation(
            net_file=cfg.sumo.net_file,
            episodes={
                "Fixed-Time": ft_data,
                "Max-Pressure": mp_data,
                "PPO Agent": ppo_data,
            },
            output_path=anim_path,
            fps=args.fps,
            max_frames=args.max_frames,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
