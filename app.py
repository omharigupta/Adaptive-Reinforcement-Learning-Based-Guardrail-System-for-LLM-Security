"""ARGUS entry point — run the API server.

Usage:
    python app.py
"""

import uvicorn

from argus.config import get_settings


def main() -> None:
    cfg = get_settings()
    uvicorn.run(
        "argus.api.app:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
