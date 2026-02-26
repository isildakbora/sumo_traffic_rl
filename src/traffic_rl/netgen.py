"""Network generator: create SUMO networks and route files, render as images.

Supports three network topologies via SUMO's ``netgenerate``:
  - **grid**: regular grid of intersections
  - **spider**: radial / ring-road layout
  - **random**: stochastic graph

After generating the ``.net.xml``, route demand is produced with
``randomTrips.py`` + ``duarouter`` (bundled with SUMO), and the network is
rendered to an image using ``sumolib`` + ``matplotlib``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend – safe for headless servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

import sumolib


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class GridParams:
    """Parameters for grid network generation."""
    x_number: int = 3
    y_number: int = 3
    x_length: float = 200.0
    y_length: float = 200.0
    lanes: int = 1
    attach_length: float = 0.0  # 0 = no fringe streets


@dataclass
class SpiderParams:
    """Parameters for spider (radial) network generation."""
    arm_number: int = 4
    circle_number: int = 3
    space_radius: float = 100.0
    lanes: int = 1
    omit_center: bool = False


@dataclass
class RandomParams:
    """Parameters for random network generation."""
    iterations: int = 200
    max_distance: float = 300.0
    min_distance: float = 100.0
    min_angle: float = 45.0
    lanes: int = 1


@dataclass
class RouteParams:
    """Parameters for random route/trip generation."""
    end_time: int = 3600
    period: float = 1.0
    seed: int = 42
    fringe_factor: float = 5.0
    validate: bool = True


@dataclass
class NetGenConfig:
    """Top-level configuration for network generation."""
    topology: str = "grid"  # "grid", "spider", or "random"
    output_dir: str = "nets/generated"
    name: str = "network"
    grid: GridParams = field(default_factory=GridParams)
    spider: SpiderParams = field(default_factory=SpiderParams)
    random: RandomParams = field(default_factory=RandomParams)
    routes: RouteParams = field(default_factory=RouteParams)
    # Image rendering
    image_dpi: int = 150
    image_format: str = "png"  # png, pdf, svg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_tool(name: str) -> str:
    """Locate a SUMO tool script (e.g. ``randomTrips.py``)."""
    sumo_home = os.environ.get("SUMO_HOME", "")
    candidates = [
        Path(sumo_home) / "tools" / name,
        Path(sumo_home) / name,
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        f"Cannot find SUMO tool '{name}'. "
        f"Ensure SUMO_HOME is set correctly (currently: '{sumo_home}')."
    )


def _run(cmd: list[str], label: str) -> None:
    """Run a subprocess, printing the command and checking for errors."""
    print(f"  [{label}] {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr.strip()}")
        raise RuntimeError(f"{label} failed (exit {result.returncode})")


# ---------------------------------------------------------------------------
# Network generation
# ---------------------------------------------------------------------------

def generate_network(cfg: NetGenConfig) -> Path:
    """Generate a SUMO ``.net.xml`` file using ``netgenerate``.

    Args:
        cfg: Network generation configuration.

    Returns:
        Path to the generated ``.net.xml`` file.
    """
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_file = out_dir / f"{cfg.name}.net.xml"

    cmd = ["netgenerate"]

    if cfg.topology == "grid":
        g = cfg.grid
        cmd += [
            "--grid",
            f"--grid.x-number={g.x_number}",
            f"--grid.y-number={g.y_number}",
            f"--grid.x-length={g.x_length}",
            f"--grid.y-length={g.y_length}",
            f"--default.lanenumber={g.lanes}",
        ]
        if g.attach_length > 0:
            cmd.append(f"--grid.attach-length={g.attach_length}")

    elif cfg.topology == "spider":
        s = cfg.spider
        cmd += [
            "--spider",
            f"--spider.arm-number={s.arm_number}",
            f"--spider.circle-number={s.circle_number}",
            f"--spider.space-radius={s.space_radius}",
            f"--default.lanenumber={s.lanes}",
        ]
        if s.omit_center:
            cmd.append("--spider.omit-center")

    elif cfg.topology == "random":
        r = cfg.random
        cmd += [
            "--rand",
            f"--rand.iterations={r.iterations}",
            f"--rand.max-distance={r.max_distance}",
            f"--rand.min-distance={r.min_distance}",
            f"--rand.min-angle={r.min_angle}",
            f"--default.lanenumber={r.lanes}",
        ]
    else:
        raise ValueError(
            f"Unknown topology '{cfg.topology}'. "
            "Choose from: grid, spider, random."
        )

    cmd += [
        f"--output-file={net_file}",
        "--tls.guess",               # auto-add traffic lights at junctions
        "--tls.guess.threshold=0",   # lower threshold so single-lane grids get TLS
    ]

    _run(cmd, "netgenerate")
    print(f"  Network written to: {net_file}")
    return net_file


# ---------------------------------------------------------------------------
# Route generation
# ---------------------------------------------------------------------------

def generate_routes(cfg: NetGenConfig, net_file: Path) -> Path:
    """Generate random routes using SUMO's ``randomTrips.py``.

    Produces a ``.rou.xml`` file with validated routes.

    Args:
        cfg: Network generation configuration.
        net_file: Path to the ``.net.xml`` network file.

    Returns:
        Path to the generated ``.rou.xml`` file.
    """
    out_dir = Path(cfg.output_dir)
    trip_file = out_dir / f"{cfg.name}.trips.xml"
    route_file = out_dir / f"{cfg.name}.rou.xml"

    random_trips = _find_tool("randomTrips.py")
    r = cfg.routes

    cmd = [
        sys.executable, random_trips,
        f"-n", str(net_file),
        f"-o", str(trip_file),
        f"-r", str(route_file),
        f"-e", str(r.end_time),
        f"-p", str(r.period),
        f"--seed", str(r.seed),
        f"--fringe-factor", str(r.fringe_factor),
    ]
    if r.validate:
        cmd.append("--validate")

    _run(cmd, "randomTrips")
    print(f"  Routes written to: {route_file}")
    return route_file


# ---------------------------------------------------------------------------
# Network visualisation
# ---------------------------------------------------------------------------

def render_network(
    net_file: str | Path,
    output_path: str | Path | None = None,
    *,
    dpi: int = 150,
    figsize: tuple[float, float] = (12, 12),
    title: str | None = None,
    show_labels: bool = True,
    edge_color: str = "#2d2d2d",
    junction_color: str = "#e74c3c",
    tls_color: str = "#2ecc71",
    lane_width_scale: float = 1.0,
    bg_color: str = "#f5f5f5",
) -> Path:
    """Render a SUMO ``.net.xml`` as an image using sumolib + matplotlib.

    Draws every lane as a line (width proportional to lane width), highlights
    junctions as circles, and marks traffic-light-controlled nodes in green.

    Args:
        net_file: Path to the SUMO network file.
        output_path: Where to save the image.  Defaults to
            ``<net_file_stem>_network.png`` next to the net file.
        dpi: Image resolution.
        figsize: Figure dimensions in inches ``(width, height)``.
        title: Optional plot title (defaults to the file name).
        show_labels: Annotate junction IDs on the plot.
        edge_color: Colour for lane lines.
        junction_color: Colour for normal junctions.
        tls_color: Colour for traffic-light junctions.
        lane_width_scale: Multiplier on lane drawing width.
        bg_color: Background colour of the figure.

    Returns:
        Path to the saved image file.
    """
    net_file = Path(net_file)
    if not net_file.exists():
        raise FileNotFoundError(f"Network file not found: {net_file}")

    if output_path is None:
        output_path = net_file.with_name(f"{net_file.stem}_network.png")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Read network ----
    net = sumolib.net.readNet(str(net_file), withInternal=False)

    fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=bg_color)
    ax.set_facecolor(bg_color)

    # ---- Draw lanes ----
    for edge in net.getEdges():
        for lane in edge.getLanes():
            shape = lane.getShape()
            if len(shape) < 2:
                continue
            xs = [p[0] for p in shape]
            ys = [p[1] for p in shape]
            lw = max(0.5, lane.getWidth() * 0.3 * lane_width_scale)
            ax.plot(xs, ys, color=edge_color, linewidth=lw, solid_capstyle="round",
                    zorder=1)

    # ---- Draw junctions ----
    tls_ids = {tls.getID() for tls in net.getTrafficLights()}

    for node in net.getNodes():
        x, y = node.getCoord()
        node_type = node.getType()
        nid = node.getID()

        # Determine colour and size
        is_tls = nid in tls_ids or node_type == "traffic_light"
        colour = tls_color if is_tls else junction_color
        size = 60 if is_tls else 25

        ax.scatter(x, y, s=size, c=colour, zorder=3, edgecolors="white",
                   linewidths=0.5)

        if show_labels:
            ax.annotate(
                nid, (x, y),
                fontsize=5, ha="center", va="bottom",
                xytext=(0, 4), textcoords="offset points",
                color="#555555", zorder=4,
            )

    # ---- Legend ----
    legend_handles = [
        mpatches.Patch(color=junction_color, label="Junction"),
        mpatches.Patch(color=tls_color, label="Traffic Light"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8,
              framealpha=0.9)

    # ---- Cosmetics ----
    ax.set_aspect("equal")
    ax.margins(0.05)
    ax.set_xlabel("x (m)", fontsize=9)
    ax.set_ylabel("y (m)", fontsize=9)
    ax.tick_params(labelsize=7)

    if title is None:
        title = f"SUMO Network: {net_file.stem}"
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    # Stats annotation
    n_edges = len(net.getEdges())
    n_nodes = len(net.getNodes())
    n_tls = len(tls_ids)
    stats_text = f"Edges: {n_edges}  |  Junctions: {n_nodes}  |  Traffic lights: {n_tls}"
    ax.text(0.5, -0.04, stats_text, transform=ax.transAxes,
            fontsize=8, ha="center", color="#777777")

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor=bg_color)
    plt.close(fig)

    print(f"  Network image saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def generate_scenario(cfg: NetGenConfig) -> dict[str, Path]:
    """Run the full network generation pipeline.

    1. Generate network (``.net.xml``)
    2. Generate routes (``.rou.xml``)
    3. Render network image

    Args:
        cfg: Network generation configuration.

    Returns:
        Dict with paths: ``net_file``, ``route_file``, ``image_file``.
    """
    print("=" * 60)
    print(f"  Generating '{cfg.topology}' network: {cfg.name}")
    print("=" * 60)

    net_file = generate_network(cfg)
    route_file = generate_routes(cfg, net_file)

    img_ext = cfg.image_format
    image_path = Path(cfg.output_dir) / f"{cfg.name}_network.{img_ext}"
    image_file = render_network(
        net_file,
        output_path=image_path,
        dpi=cfg.image_dpi,
    )

    print("=" * 60)
    print("  Scenario ready:")
    print(f"    net_file   : {net_file}")
    print(f"    route_file : {route_file}")
    print(f"    image      : {image_file}")
    print("=" * 60)

    return {
        "net_file": net_file,
        "route_file": route_file,
        "image_file": image_file,
    }
