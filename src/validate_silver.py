from __future__ import annotations

import json
import time
from typing import Any

from src.config import ARTIFACTS_DIR, SQL_DIR
from src.db_utils import query_dataframe, run_sql_file, truncate_and_copy
from src.silver_core import clean_and_validate_datasets


def validate_and_clean_silver() -> dict[str, Any]:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_flights = query_dataframe("SELECT * FROM bronze.raw_flights;")
    raw_weather = query_dataframe("SELECT * FROM bronze.raw_weather;")
    raw_airlines = query_dataframe("SELECT * FROM bronze.raw_airlines;")
    raw_airports = query_dataframe("SELECT * FROM bronze.raw_airports;")
    raw_planes = query_dataframe("SELECT * FROM bronze.raw_planes;")

    cleaned, dq_report = clean_and_validate_datasets(
        raw_flights=raw_flights,
        raw_weather=raw_weather,
        raw_airlines=raw_airlines,
        raw_airports=raw_airports,
        raw_planes=raw_planes,
    )

    run_sql_file(SQL_DIR / "03_create_silver_tables.sql")

    counts = {
        "silver.flights_clean": truncate_and_copy(cleaned["flights_clean"], "silver.flights_clean"),
        "silver.weather_clean": truncate_and_copy(cleaned["weather_clean"], "silver.weather_clean"),
        "silver.airlines_clean": truncate_and_copy(cleaned["airlines_clean"], "silver.airlines_clean"),
        "silver.airports_clean": truncate_and_copy(cleaned["airports_clean"], "silver.airports_clean"),
        "silver.planes_clean": truncate_and_copy(cleaned["planes_clean"], "silver.planes_clean"),
    }

    dq_report["silver_row_counts"] = counts
    dq_report["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    report_path = ARTIFACTS_DIR / "data_quality_report.json"
    report_path.write_text(json.dumps(dq_report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "stage": "validate_and_clean_silver",
        "raw_flights_rows": dq_report["raw_flights_rows"],
        "clean_flights_rows": dq_report["clean_flights_rows"],
        "retention_rate_pct": dq_report["retention_rate_pct"],
        "all_checks_passed": dq_report["all_checks_passed"],
        "elapsed_sec": dq_report["elapsed_sec"],
    }


if __name__ == "__main__":
    print(validate_and_clean_silver())
