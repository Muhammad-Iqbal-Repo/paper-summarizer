"""Database engine and session management for PostgreSQL.

The database URL is intentionally read from secrets/environment variables so no
password is hardcoded in the source code.
"""

from __future__ import annotations

import os
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from src.exceptions import DatabaseConfigurationError, DatabaseConnectionError


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SECRETS_FILE = _PROJECT_ROOT / ".streamlit" / "secrets.toml"


def _read_database_url_from_streamlit_file() -> str:
    """Read [database].url from .streamlit/secrets.toml when available."""
    if not _SECRETS_FILE.exists():
        return ""

    try:
        with _SECRETS_FILE.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DatabaseConfigurationError(f"Failed to read Streamlit secrets file: {exc}") from exc

    database_section = data.get("database", {})
    if isinstance(database_section, dict):
        url = database_section.get("url") or database_section.get("DATABASE_URL")
        if url:
            return str(url).strip()

    url = data.get("DATABASE_URL") or data.get("url")
    return str(url).strip() if url else ""


def _read_database_url_from_streamlit_runtime() -> str:
    """Read st.secrets if the code is running inside Streamlit."""
    try:
        import streamlit as st  # Imported lazily so command-line scripts still work.

        database_section = st.secrets.get("database", {})
        if isinstance(database_section, dict):
            url = database_section.get("url")
            if url:
                return str(url).strip()

        url = st.secrets.get("DATABASE_URL") or st.secrets.get("url", "")
        return str(url).strip() if url else ""
    except Exception:
        return ""


def get_database_url() -> str:
    """Return the configured PostgreSQL connection URL.

    Priority:
    1. DATABASE_URL environment variable.
    2. Streamlit Cloud secrets / runtime st.secrets.
    3. Local .streamlit/secrets.toml for development.

    Streamlit Cloud injects secrets at runtime, so runtime secrets should be
    checked before the local file. This prevents a stale local secrets file from
    taking precedence after deployment.
    """
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        return url

    url = _read_database_url_from_streamlit_runtime()
    if url:
        return url

    url = _read_database_url_from_streamlit_file()
    if url:
        return url

    raise DatabaseConfigurationError(
        "Database URL is missing. Set DATABASE_URL or add [database].url to Streamlit secrets."
    )


def make_engine() -> Engine:
    """Create a SQLAlchemy engine with connection health checks."""
    try:
        url = get_database_url()

        # Supabase and most cloud providers require SSL for external connections.
        connect_args: dict = {}
        if "supabase" in url or "neon" in url or "render" in url:
            connect_args["sslmode"] = "require"

        return create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=180,
            pool_size=1,
            max_overflow=2,
            pool_timeout=30,
            future=True,
            connect_args=connect_args,
        )
    except SQLAlchemyError as exc:
        raise DatabaseConfigurationError(f"Failed to create database engine: {exc}") from exc


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)


@contextmanager
def db_session() -> Iterator[Session]:
    """Open a safe database session.

    The session commits when the block succeeds, rolls back on any exception,
    and always closes the connection.
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_connection() -> str:
    """Return the PostgreSQL version string if the database is reachable."""
    try:
        with engine.connect() as connection:
            return str(connection.execute(text("SELECT version();")).scalar_one())
    except OperationalError as exc:
        raise DatabaseConnectionError(f"Could not connect to PostgreSQL: {exc}") from exc
    except SQLAlchemyError as exc:
        raise DatabaseConnectionError(f"Database connection check failed: {exc}") from exc
