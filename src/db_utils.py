from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd

from src.config import build_dwh_conn_uri


def get_psycopg2_dsn(uri: str | None = None) -> str:
    """Convert SQLAlchemy URI (postgresql+psycopg2://...) to libpq DSN without hardcoded secrets."""
    resolved = (uri if uri is not None else build_dwh_conn_uri()).strip()
    if not resolved:
        raise ValueError(
            "Database URI is not configured. Set DWH_CONN_URI or POSTGRES_USER/POSTGRES_PASSWORD in .env."
        )
    cleaned = resolved.replace("postgresql+psycopg2://", "postgresql://")
    parsed = urlparse(cleaned)
    if not parsed.username or parsed.password is None:
        raise ValueError("Database URI must include both username and password via environment variables.")
    dbname = parsed.path.lstrip("/")
    if not dbname:
        raise ValueError("Database URI must specify a target database name.")
    return (
        f"host={parsed.hostname or 'localhost'} "
        f"port={parsed.port or 5432} "
        f"dbname={dbname} "
        f"user={parsed.username} "
        f"password={parsed.password}"
    )


def get_connection(uri: str | None = None):
    import psycopg2

    return psycopg2.connect(get_psycopg2_dsn(uri))


def run_sql_file(sql_path: Path, uri: str | None = None) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    with get_connection(uri) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
        conn.commit()


def query_dataframe(sql: str, uri: str | None = None) -> pd.DataFrame:
    with get_connection(uri) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


def truncate_and_copy(
    df: pd.DataFrame,
    table_name: str,
    columns: Iterable[str] | None = None,
    uri: str | None = None,
    cascade: bool = False,
) -> int:
    """Idempotently truncate target table and bulk-load DataFrame via COPY."""
    cols = list(columns) if columns is not None else list(df.columns)
    sub = df[cols]
    buf = io.StringIO()
    sub.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)

    cascade_sql = " CASCADE" if cascade else ""
    col_sql = ", ".join(cols)
    copy_sql = f"COPY {table_name} ({col_sql}) FROM STDIN WITH (FORMAT CSV, NULL '')"

    with get_connection(uri) as conn:
        with conn.cursor() as cur:
            cur.execute(f"TRUNCATE TABLE {table_name}{cascade_sql};")
            cur.copy_expert(copy_sql, buf)
        conn.commit()
    return len(sub)
