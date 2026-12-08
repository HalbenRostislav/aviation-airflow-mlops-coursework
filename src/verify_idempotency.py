from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR
from src.db_utils import get_connection

# (table_name, pk_or_unique_key_cols, deterministic_order_cols, excluded_volatile_cols)
TABLE_SPECS: list[tuple[str, list[str], list[str], set[str]]] = [
    ("bronze.raw_flights", [], ["year", "month", "day", "carrier", "flight", "origin", "dest", "sched_dep_time"], {"ingested_at"}),
    ("bronze.raw_weather", [], ["origin", "year", "month", "day", "hour"], {"ingested_at"}),
    ("bronze.raw_airlines", ["carrier"], ["carrier"], {"ingested_at"}),
    ("bronze.raw_airports", ["faa"], ["faa"], {"ingested_at"}),
    ("bronze.raw_planes", ["tailnum"], ["tailnum"], {"ingested_at"}),
    ("silver.flights_clean", ["flight_key"], ["flight_key"], {"cleaned_at"}),
    ("silver.weather_clean", ["origin", "year", "month", "day", "hour"], ["origin", "year", "month", "day", "hour"], set()),
    ("silver.airlines_clean", ["carrier"], ["carrier"], set()),
    ("silver.airports_clean", ["faa"], ["faa"], set()),
    ("silver.planes_clean", ["tailnum"], ["tailnum"], set()),
    ("gold.dim_date", ["date_sk"], ["date_sk"], set()),
    ("gold.dim_airline", ["carrier_code"], ["carrier_code"], {"airline_sk"}),
    ("gold.dim_airport", ["iata_code"], ["iata_code"], {"airport_sk"}),
    ("gold.dim_route_clusters", ["route_code"], ["route_code"], {"route_cluster_sk"}),
    ("gold.fact_flights", ["flight_key"], ["flight_key"], {"flight_sk"}),
    ("gold.ml_flight_predictions", ["flight_sk"], ["flight_sk"], {"prediction_id", "model_version", "predicted_at"}),
]


def capture_snapshot() -> dict[str, Any]:
    """Capture row count, key uniqueness, and deterministic SHA-256 content hash for all 16 DWH tables."""
    tables_info: dict[str, Any] = {}
    with get_connection() as conn:
        with conn.cursor() as cur:
            for full_table, pk_cols, order_cols, exclude_cols in TABLE_SPECS:
                schema, table = full_table.split(".")
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY ordinal_position;
                    """,
                    (schema, table),
                )
                all_cols = [r[0] for r in cur.fetchall()]
                hash_cols = [c for c in all_cols if c not in exclude_cols]

                cur.execute(f"SELECT COUNT(*)::BIGINT FROM {full_table};")
                row_count = int(cur.fetchone()[0])

                if pk_cols:
                    pk_expr = ", ".join(pk_cols)
                    cur.execute(f"SELECT COUNT(*)::BIGINT FROM (SELECT DISTINCT {pk_expr} FROM {full_table}) t;")
                    distinct_pk = int(cur.fetchone()[0])
                    pk_duplicates = row_count - distinct_pk
                else:
                    distinct_pk = None
                    pk_duplicates = None

                select_expr = ", ".join(hash_cols)
                order_expr = ", ".join(order_cols)
                hasher = hashlib.sha256()
                cur.execute(f"SELECT {select_expr} FROM {full_table} ORDER BY {order_expr};")
                while True:
                    batch = cur.fetchmany(5000)
                    if not batch:
                        break
                    for row in batch:
                        hasher.update(("|".join("" if v is None else str(v) for v in row) + "\n").encode("utf-8"))

                tables_info[full_table] = {
                    "row_count": row_count,
                    "pk_cols": pk_cols,
                    "pk_duplicates": pk_duplicates,
                    "hashed_columns": hash_cols,
                    "content_sha256": hasher.hexdigest(),
                }

    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "tables": tables_info,
    }


def compare_snapshots(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    table_checks: dict[str, Any] = {}
    all_ok = True

    for full_table, _, _, _ in TABLE_SPECS:
        a = pre["tables"][full_table]
        b = post["tables"][full_table]
        count_match = a["row_count"] == b["row_count"]
        hash_match = a["content_sha256"] == b["content_sha256"]
        pk_ok = (a["pk_duplicates"] in (None, 0)) and (b["pk_duplicates"] in (None, 0))
        ok = count_match and hash_match and pk_ok
        if not ok:
            all_ok = False
            diffs.append({
                "table": full_table,
                "count_match": count_match,
                "hash_match": hash_match,
                "pk_ok": pk_ok,
                "pre_rows": a["row_count"],
                "post_rows": b["row_count"],
                "pre_sha256": a["content_sha256"],
                "post_sha256": b["content_sha256"],
            })
        table_checks[full_table] = {
            "row_count": b["row_count"],
            "pk_duplicates": b["pk_duplicates"],
            "count_match": count_match,
            "content_hash_match": hash_match,
            "content_sha256": b["content_sha256"],
            "passed": ok,
        }

    return {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "pre_captured_at": pre["captured_at"],
        "post_captured_at": post["captured_at"],
        "tables_checked": len(TABLE_SPECS),
        "idempotency_verified": all_ok,
        "differences": diffs,
        "table_results": table_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cryptographic idempotency verification for all 16 DWH tables.")
    parser.add_argument("--mode", choices=["pre", "post", "compare"], required=True)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    pre_path = ARTIFACTS_DIR / "idempotency_snapshot_pre.json"
    post_path = ARTIFACTS_DIR / "idempotency_snapshot_post.json"
    report_path = ARTIFACTS_DIR / "idempotency_report.json"

    if args.mode == "pre":
        snap = capture_snapshot()
        pre_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Captured PRE snapshot ({len(snap['tables'])} tables) -> {pre_path}")
    elif args.mode == "post":
        snap = capture_snapshot()
        post_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Captured POST snapshot ({len(snap['tables'])} tables) -> {post_path}")
    else:
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        post = json.loads(post_path.read_text(encoding="utf-8"))
        report = compare_snapshots(pre, post)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Idempotency verified: {report['idempotency_verified']} | Report -> {report_path}")
        if not report["idempotency_verified"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
