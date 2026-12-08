from __future__ import annotations

from typing import Any

from src.config import ARTIFACTS_DIR
from src.silver_core import run_bronze_to_silver_core


def validate_and_clean_silver() -> dict[str, Any]:
    return run_bronze_to_silver_core(
        target_schema="silver",
        report_path=ARTIFACTS_DIR / "data_quality_report.json",
    )


if __name__ == "__main__":
    print(validate_and_clean_silver())
