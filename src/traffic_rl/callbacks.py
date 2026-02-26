# Modified: 2026-02-26 02:37:46 +0300
"""SB3 callbacks for checkpointing and evaluation during training."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecEnv, VecMonitor

from traffic_rl.config import Config
from traffic_rl.eval import evaluate_model
from traffic_rl.envs import make_eval_env
from traffic_rl.baselines import (
    FixedTimeController,
    MaxPressureController,
    build_comparison_table,
    evaluate_controller,
)
from traffic_rl.metrics import aggregate_episodes


class LiveComparisonCallback(BaseCallback):
    """Periodically evaluate Fixed-Time, Max-Pressure, and PPO during training."""

    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        eval_freq: int,
        n_eval_episodes: int,
        steps_per_phase: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.cfg = cfg
        self.run_dir = run_dir
        self.eval_freq = max(int(eval_freq), 1)
        self.n_eval_episodes = max(int(n_eval_episodes), 1)
        self.steps_per_phase = max(int(steps_per_phase), 1)

        self.live_dir = self.run_dir / "live_comparison"
        self.history_path = self.live_dir / "history.json"
        self.latest_json_path = self.live_dir / "latest.json"
        self.table_path = self.live_dir / "comparison_latest.csv"
        self.dashboard_path = self.live_dir / "index.html"

        self.history: list[dict[str, Any]] = []

    def _on_training_start(self) -> None:
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self._write_dashboard()
        self._write_history_files()
        print(
            "\n[LiveComparison] Enabled. Open browser dashboard:\n"
            f"  {self.dashboard_path}\n"
            "For auto-refresh in browser over HTTP:\n"
            f"  python -m http.server 8000 --directory {self.live_dir}\n"
            "  http://localhost:8000"
        )

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        summaries = self._run_three_way_evaluation()
        if summaries is None:
            return True

        point = {
            "timesteps": int(self.num_timesteps),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "summaries": summaries,
        }
        self.history.append(point)

        self._write_history_files(latest=point)
        table = build_comparison_table(summaries)
        table.to_csv(self.table_path, index=False)

        self._log_to_tensorboard(summaries)
        self._print_live_table(point, table)
        return True

    def _run_three_way_evaluation(self) -> dict[str, dict[str, float]] | None:
        try:
            ft_ctrl = FixedTimeController(n_actions=4, steps_per_phase=self.steps_per_phase)
            ft_eps = evaluate_controller(
                ft_ctrl, self.cfg, n_episodes=self.n_eval_episodes
            )

            mp_ctrl = MaxPressureController()
            mp_eps = evaluate_controller(
                mp_ctrl, self.cfg, n_episodes=self.n_eval_episodes
            )

            ppo_eps = evaluate_model(
                self.model, self.cfg, n_episodes=self.n_eval_episodes
            )

            return {
                "fixed_time": aggregate_episodes(ft_eps),
                "max_pressure": aggregate_episodes(mp_eps),
                "ppo": aggregate_episodes(ppo_eps),
            }
        except Exception as exc:  # pragma: no cover - runtime safeguard
            print(f"[LiveComparison] WARNING: evaluation failed: {exc}")
            return None

    def _log_to_tensorboard(self, summaries: dict[str, dict[str, float]]) -> None:
        """Log comparison metrics so they are visible in TensorBoard."""
        metrics = (
            "mean_total_reward",
            "mean_avg_waiting_time",
            "mean_throughput",
            "mean_avg_speed",
            "mean_total_co2_mg",
            "mean_total_fuel_ml",
        )
        for controller, summary in summaries.items():
            for metric in metrics:
                if metric in summary:
                    self.logger.record(
                        f"live_compare/{controller}/{metric}",
                        float(summary[metric]),
                    )

    def _write_history_files(self, latest: dict[str, Any] | None = None) -> None:
        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        if latest is not None:
            with open(self.latest_json_path, "w") as f:
                json.dump(latest, f, indent=2)

    def _write_dashboard(self) -> None:
        html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Traffic RL Live Comparison (Plotly)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 20px; color: #111; }
    h1 { margin-bottom: 8px; }
    .meta { margin-bottom: 12px; color: #444; }
    .status { margin-bottom: 16px; font-size: 14px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(420px, 1fr));
      gap: 14px;
    }
    .chart {
      border: 1px solid #ddd;
      border-radius: 8px;
      background: #fff;
      min-height: 280px;
    }
    code { background: #f5f5f5; padding: 2px 5px; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>Traffic RL Live Comparison (Plotly)</h1>
  <div class="meta">
    Reads <code>history.json</code> and updates every 10 seconds.
  </div>
  <div id="status" class="status">
    Waiting for first live comparison point...
  </div>
  <div class="grid">
    <div id="mean_total_reward" class="chart"></div>
    <div id="mean_avg_waiting_time" class="chart"></div>
    <div id="mean_throughput" class="chart"></div>
    <div id="mean_avg_speed" class="chart"></div>
    <div id="mean_total_co2_mg" class="chart"></div>
    <div id="mean_total_fuel_ml" class="chart"></div>
  </div>
  <script>
    const METRICS = [
      { key: "mean_total_reward", label: "Total Reward" },
      { key: "mean_avg_waiting_time", label: "Avg Waiting Time (s)" },
      { key: "mean_throughput", label: "Throughput (veh/ep)" },
      { key: "mean_avg_speed", label: "Avg Speed (m/s)" },
      { key: "mean_total_co2_mg", label: "Total CO2 (mg)" },
      { key: "mean_total_fuel_ml", label: "Total Fuel (ml)" },
    ];

    const CONTROLLERS = [
      { key: "fixed_time", label: "Fixed-Time", color: "#3498db" },
      { key: "max_pressure", label: "Max-Pressure", color: "#e67e22" },
      { key: "ppo", label: "PPO", color: "#2ecc71" },
    ];

    async function fetchJson(path) {
      try {
        const res = await fetch(path + "?t=" + Date.now(), { cache: "no-store" });
        if (!res.ok) return null;
        return await res.json();
      } catch (err) {
        return null;
      }
    }

    function series(history, controllerKey, metricKey) {
      const xs = [];
      const ys = [];
      for (const point of history) {
        const summary = (point.summaries || {})[controllerKey] || {};
        if (summary[metricKey] !== undefined) {
          xs.push(point.timesteps);
          ys.push(summary[metricKey]);
        }
      }
      return { xs, ys };
    }

    function renderCharts(history) {
      for (const m of METRICS) {
        const traces = CONTROLLERS.map((c) => {
          const s = series(history, c.key, m.key);
          return {
            x: s.xs,
            y: s.ys,
            mode: "lines+markers",
            name: c.label,
            line: { color: c.color, width: 2 },
            marker: { size: 5 },
          };
        });

        const layout = {
          title: { text: m.label, font: { size: 14 } },
          margin: { l: 55, r: 20, t: 42, b: 45 },
          xaxis: { title: "Timesteps", automargin: true },
          yaxis: { automargin: true },
          legend: { orientation: "h", y: 1.18, x: 0 },
        };

        Plotly.react(m.key, traces, layout, {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ["lasso2d", "select2d"],
        });
      }
    }

    function renderStatus(latest) {
      const el = document.getElementById("status");
      if (!latest) {
        el.textContent = "Waiting for first live comparison point...";
        return;
      }
      el.textContent = `Last update: ${latest.timestamp_utc} | Timesteps: ${latest.timesteps}`;
    }

    async function refresh() {
      const history = await fetchJson("history.json");
      renderCharts(Array.isArray(history) ? history : []);

      const latest = await fetchJson("latest.json");
      renderStatus(latest);
    }

    refresh();
    setInterval(refresh, 10000);
  </script>
</body>
</html>
"""
        with open(self.dashboard_path, "w") as f:
            f.write(html)

    def _print_live_table(self, point: dict[str, Any], table: Any) -> None:
        print("\n" + "=" * 64)
        print(f"  Live Comparison @ {point['timesteps']} timesteps")
        print("=" * 64)
        print(table.to_string(index=False))
        print(f"Dashboard: {self.dashboard_path}")


def build_callbacks(cfg: Config, run_dir: Path) -> list[BaseCallback]:
    """Build the list of SB3 callbacks for training.

    Args:
        cfg: Experiment configuration.
        run_dir: Path to the current run directory.

    Returns:
        List of configured SB3 callbacks.
    """
    callbacks: list[BaseCallback] = []

    # --- Checkpoint callback ---
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_cb = CheckpointCallback(
        save_freq=max(cfg.training.save_freq // max(cfg.training.num_envs, 1), 1),
        save_path=str(checkpoint_dir),
        name_prefix="rl_model",
        verbose=cfg.logging.verbose,
    )
    callbacks.append(checkpoint_cb)

    # --- Eval callback (saves best model) ---
    eval_env = make_eval_env(cfg)
    if isinstance(eval_env, VecEnv):
        if not isinstance(eval_env, VecMonitor):
            eval_env = VecMonitor(eval_env)
    elif not isinstance(eval_env, Monitor):
        eval_env = Monitor(eval_env)
    best_model_dir = run_dir / "best_model"
    best_model_dir.mkdir(exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(run_dir / "logs"),
        eval_freq=max(cfg.training.eval_freq // max(cfg.training.num_envs, 1), 1),
        n_eval_episodes=cfg.training.n_eval_episodes,
        deterministic=True,
        verbose=cfg.logging.verbose,
    )
    callbacks.append(eval_cb)

    if cfg.training.live_compare:
        compare_cb = LiveComparisonCallback(
            cfg=cfg,
            run_dir=run_dir,
            eval_freq=(
                cfg.training.live_compare_freq
                if cfg.training.live_compare_freq is not None
                else cfg.training.eval_freq
            ),
            n_eval_episodes=(
                cfg.training.live_compare_n_episodes
                if cfg.training.live_compare_n_episodes is not None
                else cfg.training.n_eval_episodes
            ),
            steps_per_phase=cfg.training.live_compare_steps_per_phase,
            verbose=cfg.logging.verbose,
        )
        callbacks.append(compare_cb)

    return callbacks
