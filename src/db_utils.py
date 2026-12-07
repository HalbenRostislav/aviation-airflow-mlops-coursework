from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd
import psycopg2

from src.config import DWH_CONN_URI


def get_psycopg2_dsn(uri: str = DWH_CONN_URI) -> str:
    """Convert SQLAlchemy URI (postgresql+psycopg2://...) to libpq DSN."""
    cleaned = uri.replace("postgresql+psycopg2://", "postgresql://")
    parsed = urlparse(cleaned)
    return (
        f"host={parsed.hostname or 'localhost'} "
        f"port={parsed.port or 5432} "
        f"dbname={parsed.path.lstrip('/')} "
        f"user={parsed.username or 'postgres'} "
        f"password={parsed.password or 'postgres'}"
    )


def get_connection(uri: str = DWH_CONN_URI):
    return psycopg2.connect(get_psycopg2_dsn(uri))


def run_sql_file(sql_path: Path, uri: str = DWH_CONN_URI) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    with get_connection(uri) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
        conn.commit()


def query_dataframe(sql: str, uri: str = DWH_CONN_URI) -> pd.DataFrame:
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
    uri: str = DWH_CONN_URI,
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
