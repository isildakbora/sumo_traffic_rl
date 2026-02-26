"""Tests for network generation and rendering."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tests.sumo_runtime import SUMO_AVAILABLE, SUMO_SKIP_REASON

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture
def tmp_output(tmp_path: Path) -> Path:
    """Return a temporary output directory."""
    return tmp_path / "nets"


# ------------------------------------------------------------------
# Unit tests (no SUMO required)
# ------------------------------------------------------------------

def test_netgen_config_defaults() -> None:
    """NetGenConfig should have sensible defaults."""
    from traffic_rl.netgen import NetGenConfig
    cfg = NetGenConfig()
    assert cfg.topology == "grid"
    assert cfg.grid.x_number == 3
    assert cfg.spider.arm_number == 4
    assert cfg.routes.period == 1.0


def test_netgen_config_from_yaml() -> None:
    """Loading a netgen YAML config should work."""
    import yaml
    from traffic_rl.netgen import NetGenConfig

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "netgen_grid.yaml"
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)

    ng = raw["netgen"]
    assert ng["topology"] == "grid"
    assert ng["grid"]["x_number"] == 3


# ------------------------------------------------------------------
# Integration tests (require SUMO)
# ------------------------------------------------------------------

@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_generate_grid_network(tmp_output: Path) -> None:
    """Generate a small grid network and verify output files."""
    from traffic_rl.netgen import NetGenConfig, generate_network

    cfg = NetGenConfig(
        topology="grid",
        output_dir=str(tmp_output),
        name="test_grid",
    )
    cfg.grid.x_number = 2
    cfg.grid.y_number = 2
    cfg.grid.x_length = 100.0
    cfg.grid.y_length = 100.0

    net_file = generate_network(cfg)
    assert net_file.exists()
    assert net_file.suffix == ".xml"


@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_generate_spider_network(tmp_output: Path) -> None:
    """Generate a small spider network."""
    from traffic_rl.netgen import NetGenConfig, generate_network

    cfg = NetGenConfig(
        topology="spider",
        output_dir=str(tmp_output),
        name="test_spider",
    )
    cfg.spider.arm_number = 3
    cfg.spider.circle_number = 2

    net_file = generate_network(cfg)
    assert net_file.exists()


@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_generate_random_network(tmp_output: Path) -> None:
    """Generate a small random network."""
    from traffic_rl.netgen import NetGenConfig, generate_network

    cfg = NetGenConfig(
        topology="random",
        output_dir=str(tmp_output),
        name="test_random",
    )
    cfg.random.iterations = 50

    net_file = generate_network(cfg)
    assert net_file.exists()


@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_render_existing_network() -> None:
    """Rendering the bundled example network should produce an image."""
    from traffic_rl.netgen import render_network

    net_path = Path("nets/2way-single-intersection/single-intersection.net.xml")
    if not net_path.exists():
        pytest.skip("Example network not available")

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "test_render.png"
        result = render_network(net_path, output_path=img_path, dpi=72)
        assert result.exists()
        assert result.stat().st_size > 0


@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_generate_routes(tmp_output: Path) -> None:
    """Generate routes for a grid network."""
    from traffic_rl.netgen import NetGenConfig, generate_network, generate_routes

    cfg = NetGenConfig(
        topology="grid",
        output_dir=str(tmp_output),
        name="test_routes",
    )
    cfg.grid.x_number = 2
    cfg.grid.y_number = 2
    cfg.routes.end_time = 100
    cfg.routes.period = 5.0

    net_file = generate_network(cfg)
    route_file = generate_routes(cfg, net_file)
    assert route_file.exists()


@pytest.mark.skipif(not SUMO_AVAILABLE, reason=SUMO_SKIP_REASON)
def test_full_scenario_pipeline(tmp_output: Path) -> None:
    """Full pipeline: network + routes + image."""
    from traffic_rl.netgen import NetGenConfig, generate_scenario

    cfg = NetGenConfig(
        topology="grid",
        output_dir=str(tmp_output),
        name="test_full",
    )
    cfg.grid.x_number = 2
    cfg.grid.y_number = 2
    cfg.routes.end_time = 100
    cfg.routes.period = 5.0

    result = generate_scenario(cfg)
    assert result["net_file"].exists()
    assert result["route_file"].exists()
    assert result["image_file"].exists()
    # Image should be non-trivial
    assert result["image_file"].stat().st_size > 1000
