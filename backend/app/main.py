import logging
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


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    apply_overrides()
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
