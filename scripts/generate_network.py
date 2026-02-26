#!/usr/bin/env python3
"""CLI entrypoint for generating SUMO networks, routes, and images.

Usage examples:

  # Generate a 3x3 grid network (default):
  python scripts/generate_network.py

  # Generate a 5x5 grid with custom output dir:
  python scripts/generate_network.py --topology grid --grid-x 5 --grid-y 5 --name my_grid

  # Generate a spider (radial) network:
  python scripts/generate_network.py --topology spider --arms 6 --circles 4

  # Generate a random network:
  python scripts/generate_network.py --topology random --iterations 300

  # Only render an existing network as an image:
  python scripts/generate_network.py --render-only nets/my_net.net.xml

  # Full config from YAML:
  python scripts/generate_network.py --config configs/netgen_grid.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Add src/ to path so traffic_rl is importable without pip install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from traffic_rl.netgen import (
    GridParams,
    NetGenConfig,
    RandomParams,
    RouteParams,
    SpiderParams,
    generate_scenario,
    render_network,
)
from traffic_rl.utils import check_sumo_home


def _build_config_from_args(args: argparse.Namespace) -> NetGenConfig:
    """Build a NetGenConfig from CLI arguments."""
    cfg = NetGenConfig(
        topology=args.topology,
        output_dir=args.output_dir,
        name=args.name,
        image_dpi=args.dpi,
        image_format=args.image_format,
    )

    # Grid overrides
    cfg.grid.x_number = args.grid_x
    cfg.grid.y_number = args.grid_y
    cfg.grid.x_length = args.grid_length
    cfg.grid.y_length = args.grid_length
    cfg.grid.lanes = args.lanes

    # Spider overrides
    cfg.spider.arm_number = args.arms
    cfg.spider.circle_number = args.circles
    cfg.spider.space_radius = args.radius
    cfg.spider.lanes = args.lanes

    # Random overrides
    cfg.random.iterations = args.iterations
    cfg.random.lanes = args.lanes

    # Route overrides
    cfg.routes.end_time = args.route_end
    cfg.routes.period = args.route_period
    cfg.routes.seed = args.seed

    return cfg


def _load_config_from_yaml(path: str) -> NetGenConfig:
    """Load a NetGenConfig from a YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    ng = raw.get("netgen", raw)  # support top-level or nested under "netgen"
    cfg = NetGenConfig()

    for key in ("topology", "output_dir", "name", "image_dpi", "image_format"):
        if key in ng:
            setattr(cfg, key, ng[key])

    if "grid" in ng:
        for k, v in ng["grid"].items():
            if hasattr(cfg.grid, k):
                setattr(cfg.grid, k, v)
    if "spider" in ng:
        for k, v in ng["spider"].items():
            if hasattr(cfg.spider, k):
                setattr(cfg.spider, k, v)
    if "random" in ng:
        for k, v in ng["random"].items():
            if hasattr(cfg.random, k):
                setattr(cfg.random, k, v)
    if "routes" in ng:
        for k, v in ng["routes"].items():
            if hasattr(cfg.routes, k):
                setattr(cfg.routes, k, v)

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SUMO network + routes + network image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- Mode ---
    parser.add_argument(
        "--render-only", type=str, default=None, metavar="NET_FILE",
        help="Skip generation; only render an existing .net.xml as an image.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Load all netgen parameters from a YAML file.",
    )

    # --- General ---
    parser.add_argument("--topology", type=str, default="grid",
                        choices=["grid", "spider", "random"],
                        help="Network topology (default: grid).")
    parser.add_argument("--name", type=str, default="network",
                        help="Base name for output files (default: network).")
    parser.add_argument("--output-dir", type=str, default="nets/generated",
                        help="Directory for generated files.")
    parser.add_argument("--lanes", type=int, default=1,
                        help="Number of lanes per edge (default: 1).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for route generation.")

    # --- Grid ---
    grid_grp = parser.add_argument_group("Grid topology")
    grid_grp.add_argument("--grid-x", type=int, default=3,
                          help="Junctions in x direction (default: 3).")
    grid_grp.add_argument("--grid-y", type=int, default=3,
                          help="Junctions in y direction (default: 3).")
    grid_grp.add_argument("--grid-length", type=float, default=200.0,
                          help="Street length in metres (default: 200).")

    # --- Spider ---
    spider_grp = parser.add_argument_group("Spider topology")
    spider_grp.add_argument("--arms", type=int, default=4,
                            help="Number of radial arms (default: 4).")
    spider_grp.add_argument("--circles", type=int, default=3,
                            help="Number of concentric circles (default: 3).")
    spider_grp.add_argument("--radius", type=float, default=100.0,
                            help="Spacing between circles in metres (default: 100).")

    # --- Random ---
    rand_grp = parser.add_argument_group("Random topology")
    rand_grp.add_argument("--iterations", type=int, default=200,
                          help="Random generation iterations (default: 200).")

    # --- Routes ---
    route_grp = parser.add_argument_group("Route generation")
    route_grp.add_argument("--route-end", type=int, default=3600,
                           help="End time for route generation in seconds (default: 3600).")
    route_grp.add_argument("--route-period", type=float, default=1.0,
                           help="Vehicle insertion period in seconds (default: 1.0).")

    # --- Image ---
    img_grp = parser.add_argument_group("Image output")
    img_grp.add_argument("--dpi", type=int, default=150,
                         help="Image resolution (default: 150).")
    img_grp.add_argument("--image-format", type=str, default="png",
                         choices=["png", "pdf", "svg"],
                         help="Image file format (default: png).")
    img_grp.add_argument("--no-labels", action="store_true",
                         help="Omit junction ID labels from the image.")

    args = parser.parse_args()

    # --- Render-only mode ---
    if args.render_only:
        check_sumo_home()
        net_path = Path(args.render_only)
        if not net_path.exists():
            print(f"ERROR: Network file not found: {net_path}")
            sys.exit(1)
        img_path = net_path.with_name(f"{net_path.stem}_network.{args.image_format}")
        render_network(
            net_path, output_path=img_path,
            dpi=args.dpi,
            show_labels=not args.no_labels,
        )
        return

    # --- Full generation ---
    check_sumo_home()

    if args.config:
        cfg = _load_config_from_yaml(args.config)
    else:
        cfg = _build_config_from_args(args)

    generate_scenario(cfg)


if __name__ == "__main__":
    main()
