import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.admin import routes as admin
from app.admin.runtime_settings import apply_overrides
from app.api import auth_routes
from app.api.routes import router
from app.db import close_db, init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC = Path(__file__).parent / "static"


def _warm_up() -> None:
    """Load the embedding model (and reranker if on) now, not on the first user's question."""
    try:
        from app.core.config import get_settings
        from app.ingestion.embedder import get_embedder
        from app.retrieval import local_query  # noqa: F401  (imports the planner once)

        get_embedder().embed_queries(["warm up"])
        if get_settings().reranker_enabled:
            from app.retrieval.reranker import _model
            _model()
        logging.getLogger(__name__).info("Models warmed up")
    except Exception:
        logging.getLogger(__name__).exception("Warm-up failed (first question will be slower)")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    apply_overrides()
    threading.Thread(target=_warm_up, daemon=True).start()
    yield
    close_db()


app = FastAPI(title="PropertyAI — Real Estate Legal Assistant", lifespan=lifespan)
app.include_router(router)
app.include_router(auth_routes.router)
app.include_router(admin.public)
app.include_router(admin.router)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC / "admin.html", headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})
