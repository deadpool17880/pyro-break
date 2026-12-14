"""Compatibility re-export of root FastAPI `app` for `backend.app:app` runners."""

from main import (
    OptimizeRequest,
    RouteRequest,
    _warmup,
    app,
    bootstrap,
    compute_routes,
    get_sector,
    get_tile,
    health,
    run_optimize,
)

__all__ = [
    "OptimizeRequest",
    "RouteRequest",
    "_warmup",
    "app",
    "bootstrap",
    "compute_routes",
    "get_sector",
    "get_tile",
    "health",
    "run_optimize",
]
