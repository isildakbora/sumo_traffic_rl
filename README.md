<!-- Modified: 2026-02-26 02:37:46 +0300 -->
# Traffic-RL

Reinforcement-learning-based traffic light control using [SUMO](https://eclipse.dev/sumo/), [SUMO-RL](https://github.com/LucasAlegre/sumo-rl), and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

Trains a PPO agent to control traffic signals, with configurable rewards, evaluation pipelines, and baseline comparisons.

## Repository Structure

```
traffic_rl/
  configs/
    default.yaml          # Full training configuration
    small_debug.yaml      # Quick sanity-check run (~1-2 min)
    netgen_grid.yaml      # Network generator config (grid)
    netgen_spider.yaml    # Network generator config (spider)
  src/traffic_rl/
    config.py             # YAML loading and validation
    envs.py               # Env factory, wrappers, VecEnv
    rewards.py            # Reward functions (waiting-time, queue, pressure)
    baselines.py          # Fixed-time controller baseline
    callbacks.py          # SB3 callbacks (checkpoint, eval)
    train.py              # Training loop
    eval.py               # Model evaluation and metrics export
    metrics.py            # Metric computation and aggregation
    netgen.py             # Network generator + image renderer
    animate.py            # Traffic animation (single + side-by-side)
    utils.py              # Seeding, paths, helpers
  scripts/
    train.py              # CLI: training entrypoint
    evaluate.py           # CLI: evaluation entrypoint
    compare.py            # CLI: 3-way comparison + animation
    generate_network.py   # CLI: network generation + visualisation
  tests/
    test_config.py        # Config loading tests
    test_env_smoke.py     # Env creation smoke tests (requires SUMO)
    test_train_smoke.py   # Short training smoke test (requires SUMO)
    test_netgen.py        # Network generation + rendering tests
    test_baselines.py     # Baseline controller tests
    test_animate.py       # Animation rendering tests
  outputs/                # Created at runtime
```

## Installation

### 1. Create a conda environment

```bash
conda create -n traffic-rl python=3.10 -y
conda activate traffic-rl
```

### 2. Install SUMO

**macOS (Homebrew):**
```bash
brew install sumo
export SUMO_HOME=$(brew --prefix sumo)/share/sumo
```

**Ubuntu/Debian:**
```bash
sudo add-apt-repository ppa:sumo/stable -y
sudo apt-get update
sudo apt-get install sumo sumo-tools -y
export SUMO_HOME=/usr/share/sumo
```

**Any platform (pip):**
```bash
pip install eclipse-sumo
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
```

**Windows (installer):**
Download from https://eclipse.dev/sumo/ and set `SUMO_HOME` to the installation directory.

Add to your shell profile (e.g., `~/.bashrc` or `~/.zshrc`):
```bash
export SUMO_HOME=/path/to/sumo
```

### 3. Install the package

```bash
# From the repo root:
pip install -e ".[dev]"
```

Or install dependencies directly:
```bash
pip install sumo-rl stable-baselines3 gymnasium pyyaml pandas tensorboard pytest
```

### 4. Get scenario files

SUMO-RL ships with example networks. After installing `sumo-rl`, you can find them at:

```bash
python -c "import sumo_rl; print(sumo_rl.__file__)"
# Example nets are in the sumo-rl package directory under nets/
```

Copy or symlink them, or update `net_file` and `route_file` in your config to absolute paths.

The default config expects:
- `nets/2way-single-intersection/single-intersection.net.xml`
- `nets/2way-single-intersection/single-intersection.rou.xml`

You can copy these from the sumo-rl installation:
```bash
# Find where sumo-rl is installed
SUMO_RL_DIR=$(python -c "import sumo_rl, os; print(os.path.dirname(sumo_rl.__file__))")
cp -r "$SUMO_RL_DIR/nets" ./nets
```

## Usage

### Training

```bash
# Full training run
python scripts/train.py --config configs/default.yaml

# Quick debug run (~1-2 minutes)
python scripts/train.py --config configs/small_debug.yaml
```

Output is saved to `outputs/<experiment_name>/<timestamp>/`:
- `config_resolved.yaml` - exact config used
- Single mode:
  - `final_model.zip` - model at end of training
  - `best_model/best_model.zip` - best model by eval reward
  - `checkpoints/` - periodic checkpoints
  - `logs/` - TensorBoard and CSV logs
- Multi mode with shared policy (`env.mode: "multi"`, `env.multi_policy: "shared"`):
  - same layout as single mode (`final_model.zip`, `best_model/`, etc.)
- Multi mode with independent policies (`env.mode: "multi"`, `env.multi_policy: "independent"`):
  - `multi_models/manifest.json` - mapping TLS id -> model directory
  - `multi_models/<tls_dir>/final_model.zip` - final model per intersection
  - `multi_models/<tls_dir>/best_model/best_model.zip` - best eval model per intersection
  - `multi_models/<tls_dir>/checkpoints/` - checkpoints per intersection
  - `multi_models/<tls_dir>/logs/` - logs per intersection
- Live 3-way comparison (if `training.live_compare: true`):
  - `live_comparison/index.html` - interactive Plotly dashboard
  - `live_comparison/comparison_latest.csv` - latest metrics table
  - `live_comparison/history.json` - metric history over timesteps
  - `live_comparison/latest.json` - latest comparison snapshot

### Monitoring with TensorBoard

```bash
tensorboard --logdir outputs/
```

### Live Browser Dashboard During Training

Enable in config:

```yaml
training:
  live_compare: true
  live_compare_freq: 5000
  live_compare_n_episodes: 1
```

Then, while training is running, serve the dashboard:

```bash
python -m http.server 8000 --directory outputs/<experiment>/<timestamp>/live_comparison
```

Open: `http://localhost:8000`

### Evaluation

```bash
# Evaluate best model and compare with fixed-time baseline
python scripts/evaluate.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --model best_model \
    --episodes 10

# Evaluate final model
python scripts/evaluate.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --model final_model

# Run only the baseline
python scripts/evaluate.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --baseline_only
```

Results are saved as `eval_results.json`, `eval_results.csv`, and `comparison.csv` in the run directory.

### 3-Way Comparison (Fixed-Time vs Max-Pressure vs PPO)

Run all three controllers on the same scenario, print a metrics table, and optionally generate a side-by-side animation:

```bash
# Metrics comparison only
python scripts/compare.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --episodes 5

# With side-by-side animation (MP4)
python scripts/compare.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --episodes 3 --animate --format mp4

# GIF animation, limited to 50 frames
python scripts/compare.py \
    --run_dir outputs/ppo_traffic/20240101_120000 \
    --episodes 1 --animate --format gif --max-frames 50 --fps 10
```

This produces:
- `comparison_3way.json` — per-controller aggregated metrics
- `comparison_3way.csv` — tabular comparison
- `comparison.mp4` or `comparison.gif` — side-by-side animation (if `--animate`)

The animation shows vehicles color-coded by speed (red = stopped, green = full speed) with per-panel HUD displaying step count, vehicle count, stopped vehicles, and cumulative reward.

#### Controllers

| Controller | Description |
|------------|-------------|
| **Fixed-Time** | Cycles through green phases in order, spending a fixed number of steps per phase |
| **Max-Pressure** | Adaptive baseline: at each step selects the phase with highest pressure (incoming minus outgoing vehicles) |
| **PPO** | Trained reinforcement learning agent |

### Network Generation

Generate custom SUMO networks (grid, spider, or random topology), random routes, and a rendered image — all in one command:

```bash
# Generate a 3x3 grid network with routes and image
python scripts/generate_network.py --topology grid --grid-x 3 --grid-y 3 --name my_grid

# Generate a spider (radial) network
python scripts/generate_network.py --topology spider --arms 6 --circles 3 --name my_spider

# Generate a random network
python scripts/generate_network.py --topology random --iterations 300 --name my_random

# Use a YAML config for full control
python scripts/generate_network.py --config configs/netgen_grid.yaml

# Only render an existing .net.xml as an image (no generation)
python scripts/generate_network.py --render-only path/to/network.net.xml
```

Output files are placed in `--output-dir` (default `nets/generated/`):
- `<name>.net.xml` — SUMO network
- `<name>.rou.xml` — random vehicle routes
- `<name>_network.png` — rendered network image (junctions in red, traffic lights in green)

To use a generated network for training, update your training config:
```yaml
sumo:
  net_file: "nets/generated/my_grid.net.xml"
  route_file: "nets/generated/my_grid.rou.xml"
```

#### Generator CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--topology` | `grid` | `grid`, `spider`, or `random` |
| `--name` | `network` | Base name for output files |
| `--output-dir` | `nets/generated` | Output directory |
| `--lanes` | `1` | Lanes per edge |
| `--grid-x`, `--grid-y` | `3` | Grid dimensions |
| `--grid-length` | `200` | Street length (m) |
| `--arms` | `4` | Spider radial arms |
| `--circles` | `3` | Spider concentric rings |
| `--radius` | `100` | Spider ring spacing (m) |
| `--iterations` | `200` | Random network iterations |
| `--route-end` | `3600` | Route generation end time (s) |
| `--route-period` | `1.0` | Vehicle insertion period (s) |
| `--dpi` | `150` | Image resolution |
| `--image-format` | `png` | `png`, `pdf`, or `svg` |
| `--no-labels` | — | Hide junction IDs in image |

### Tests

```bash
# Config tests (no SUMO needed)
pytest tests/test_config.py -v

# All tests (requires SUMO + scenario files)
pytest tests/ -v
```

## Configuration

All parameters are set in YAML config files. Key sections:

### Reward Functions

Set `env.reward_type` in your config:

| Value | Description |
|-------|-------------|
| `diff-waiting-time` | (default) Negative change in cumulative vehicle waiting time |
| `queue` | Negative total number of halted vehicles |
| `pressure` | Negative difference between incoming and outgoing vehicles |
| `mixed` | Weighted mix: lower waiting time + higher throughput + lower CO2 emissions |

Example mixed reward configuration:

```yaml
env:
  reward_type: "mixed"
  reward_weights:
    waiting_time: 1.0
    throughput: 1.0
    emissions: 1.0
  reward_scales:
    waiting_time: 1.0
    throughput: 1.0
    emissions: 1000.0
```

### PPO Hyperparameters

```yaml
ppo:
  learning_rate: 0.0003    # Adam learning rate
  n_steps: 2048            # Steps per rollout
  batch_size: 64           # Minibatch size
  gamma: 0.99              # Discount factor
  gae_lambda: 0.95         # GAE lambda
  clip_range: 0.2          # PPO clip range
  ent_coef: 0.01           # Entropy coefficient
  vf_coef: 0.5             # Value function coefficient
  max_grad_norm: 0.5       # Gradient clipping
  n_epochs: 10             # Optimization epochs per rollout
```

### Device

Set `experiment.device`:
- `"auto"` - uses CUDA if available, else CPU (default)
- `"cpu"` - force CPU
- `"cuda"` - force GPU

## Troubleshooting

### SUMO_HOME not set
```
ERROR: SUMO_HOME environment variable is not set.
```
Export `SUMO_HOME` pointing to your SUMO installation directory.

### TraCI connection issues
- Make sure no other SUMO instances are running.
- Try setting `sumo.use_gui: false` in your config.
- On Linux, check that `sumo` and `sumo-gui` are on your `PATH`.
- TraCI needs to bind a localhost TCP port. In restricted sandboxes/containers,
  socket bind may be blocked and SUMO env creation will fail (often with
  `--remote-port None`). Run in a less restricted environment or allow
  local socket access.

### GUI mode
- Set `sumo.use_gui: true` to visualize the simulation.
- GUI mode is much slower; use only for debugging.
- Requires a display server (won't work in headless SSH).

### Net/route files not found
- Provide absolute paths in the config, or place files relative to the working directory.
- Copy the example nets from the sumo-rl package (see Installation above).

### Permission errors on macOS
If SUMO binaries are blocked by Gatekeeper:
```bash
xattr -d com.apple.quarantine $(which sumo)
```

## License

MIT
