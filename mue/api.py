"""MUE-X REST API — Control and monitor the agent from anywhere.

Usage:
    pip install fastapi uvicorn
    python -m mue serve
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _get_fastapi():
    """Lazy import FastAPI — only needed for serve mode."""
    try:
        from fastapi import FastAPI, Query, Header, HTTPException, Depends
        return FastAPI, Query, Header, HTTPException, Depends
    except ImportError:
        raise ImportError(
            "FastAPI is required for API mode. Install with: pip install fastapi uvicorn"
        )


def _agent():
    from mue.evo.core import MueAgent
    work_dir = Path(__file__).resolve().parent
    return MueAgent(str(work_dir))


def create_app(token: str | None = None):
    """Create the FastAPI app (lazy — only when serve is used).

    If ``token`` is set, all ``/api/*`` routes (except ``/api/health``) require an
    ``Authorization: Bearer <token>`` header; otherwise a 401 is raised. If
    ``token`` is None the API stays open and a warning is logged at startup.
    """
    FastAPI, Query, Header, HTTPException, Depends = _get_fastapi()

    def require_token(authorization: str | None = Header(default=None)):
        if token is None:
            return
        expected = f"Bearer {token}"
        if not authorization or authorization != expected:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    guarded = [Depends(require_token)]

    if token is None:
        logger.warning(
            "MUE-X API is running WITHOUT authentication — all /api/* routes are "
            "open. Set MUE_API_TOKEN or pass token= to create_app() to protect them."
        )

    app = FastAPI(title="MUE-X API", version="1.0.0", docs_url="/api/docs")

    @app.get("/api/health")
    def get_health():
        return {"ok": True, "authenticated": bool(token)}

    @app.get("/api/status", dependencies=guarded)
    def get_status():
        a = _agent()
        return a.state

    @app.post("/api/evolve", dependencies=guarded)
    def trigger_evolve():
        a = _agent()
        result = a.chat("/mue evolve")
        return {"ok": True, "response": result.get("response", "")}

    @app.post("/api/mine", dependencies=guarded)
    def trigger_mine(query: str = Query("AI agent patterns")):
        a = _agent()
        result = a._handle_mine_command(query)
        return {"ok": True, "result": result}

    @app.post("/api/reflect", dependencies=guarded)
    def trigger_reflect():
        a = _agent()
        result = a._handle_reflect_command()
        return {"ok": True, "response": result.get("response", "")}

    @app.get("/api/genes", dependencies=guarded)
    def list_genes():
        a = _agent()
        return {"genes": a.state.get("genes", [])}

    return app


# Module-level app for uvicorn (uvicorn mue.api:app)
# Created lazily when first accessed
_app = None

def __getattr__(name):
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
