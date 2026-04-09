"""FastAPI application factory for ARGUS."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from argus import __version__
from argus.api.routes import orchestrator, router
from argus.api.schemas import HealthResponse

logger = logging.getLogger(__name__)


def _setup_logging() -> None:
    """Configure structured console logging."""
    import sys
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        root.addHandler(handler)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown."""
    _setup_logging()
    logger.info("ARGUS v%s starting up", __version__)

    # Try to load pre-trained models
    try:
        orchestrator.load_models()
    except Exception:
        logger.info("No pre-trained models found — starting with fresh agent")

    yield

    # Save on shutdown
    try:
        orchestrator.save_models()
        logger.info("Models saved on shutdown")
    except Exception:
        logger.warning("Failed to save models on shutdown", exc_info=True)

    logger.info("ARGUS shutting down")


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    app = FastAPI(
        title="ARGUS API",
        description=(
            "Self-Healing LLM Security System — RL-based adaptive defense against "
            "prompt injection attacks. Uses DQN with ε-greedy exploration to learn "
            "optimal Allow / Sanitize / Block decisions."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    app.include_router(router)
    return app


app = create_app()
