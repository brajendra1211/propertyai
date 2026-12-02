from pathlib import Path

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.core.config import get_settings

_pool: ConnectionPool | None = None


def _configure(conn) -> None:
    register_vector(conn)


def init_db() -> None:
    """Create the pgvector extension and tables, then open the pool."""
    global _pool
    settings = get_settings()
    sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    sql = sql.replace("__EMBEDDING_DIM__", str(settings.embedding_dim))

    import psycopg

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(sql)

    _pool = ConnectionPool(settings.database_url, configure=_configure, open=True)


def get_pool() -> ConnectionPool:
    if _pool is None:
        init_db()
    return _pool


def close_db() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
