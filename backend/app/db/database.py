"""SQLAlchemy engine and session management with SQLite WAL mode."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import DB_PATH, ensure_directories, settings

ensure_directories()

DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30},
    future=True,
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def _configure_sqlite(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cfg = settings.profile.sqlite
    cursor.execute(f"PRAGMA journal_mode={cfg.journal_mode};")
    cursor.execute(f"PRAGMA synchronous={cfg.synchronous};")
    cursor.execute(f"PRAGMA cache_size=-{cfg.cache_size_kb};")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create database tables if they do not exist."""
    from backend.app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
