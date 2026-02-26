"""Shared SUMO runtime checks for integration tests."""

from __future__ import annotations

import os
import socket


def _can_bind_local_socket() -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False
    finally:
        sock.close()


SUMO_AVAILABLE = os.environ.get("SUMO_HOME") is not None
SUMO_SKIP_REASON = "SUMO not installed (SUMO_HOME is not set)"

TRACI_AVAILABLE = SUMO_AVAILABLE and _can_bind_local_socket()
TRACI_SKIP_REASON = (
    SUMO_SKIP_REASON
    if not SUMO_AVAILABLE
    else (
        "TraCI runtime unavailable: cannot bind localhost TCP socket "
        "(likely restricted sandbox permissions)"
    )
)
