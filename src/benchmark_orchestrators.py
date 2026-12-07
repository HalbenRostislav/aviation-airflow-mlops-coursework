from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from src.config import ARTIFACTS_DIR, PROJECT_ROOT


def _count_loc(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))


def _run_trials(module_name: str, trials: int = 3) -> dict:
    durations: list[float] = []
    peaks_mb: list[float] = []
    rows_list: list[int] = []

    env = os.environ.copy()
    env["PREFECT_LOGGING_LEVEL"] = "WARNING"

    for i in range(1, trials + 1):
        proc = subprocess.run(
            [sys.executable, "-m", module_name],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("BENCH_RESULT|")]
        if not marker:
            raise RuntimeError(f"Missing BENCH_RESULT in {module_name}: {proc.stdout}\n{proc.stderr}")
        _, _, rows_s, dur_s, ram_s = marker[-1].split("|")
        rows_list.append(int(rows_s))
        durations.append(float(dur_s))
        peaks_mb.append(float(ram_s))
        print(f"[{module_name}] trial {i}/{trials}: rows={rows_s}, elapsed={dur_s}s, peak_ram={ram_s} MB")

    return {
        "trials": trials,
        "rows_loaded": rows_list[-1],
        "durations_sec": durations,
        "mean_duration_sec": round(statistics.mean(durations), 3),
        "std_duration_sec": round(statistics.stdev(durations), 3) if len(durations) > 1 else 0.0,
        "peak_ram_mb": peaks_mb,
        "mean_peak_ram_mb": round(statistics.mean(peaks_mb), 2),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    prefect_res = _run_trials("src.prefect_etl_benchmark", trials=3)
    luigi_res = _run_trials("src.luigi_etl_benchmark", trials=3)

    loc_counts = {
        "airflow_full_dag_loc": _count_loc(PROJECT_ROOT / "dags" / "aviation_etl_ml_dag.py"),
        "prefect_bronze_to_silver_loc": _count_loc(PROJECT_ROOT / "src" / "prefect_etl_benchmark.py"),
        "luigi_bronze_to_silver_loc": _count_loc(PROJECT_ROOT / "src" / "luigi_etl_benchmark.py"),
        "shared_silver_core_loc": _count_loc(PROJECT_ROOT / "src" / "silver_core.py"),
    }

    prefect_res["orchestration_loc"] = loc_counts["prefect_bronze_to_silver_loc"]
    luigi_res["orchestration_loc"] = loc_counts["luigi_bronze_to_silver_loc"]

    out_path = ARTIFACTS_DIR / "benchmark_orchestrators_raw.json"
    out_path.write_text(
        json.dumps({"prefect": prefect_res, "luigi": luigi_res, "loc": loc_counts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
