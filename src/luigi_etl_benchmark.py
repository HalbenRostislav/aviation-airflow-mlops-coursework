from __future__ import annotations

import resource
import shutil
import time
from pathlib import Path

import luigi
import pandas as pd

from src.db_utils import get_connection, query_dataframe, truncate_and_copy
from src.silver_core import clean_and_validate_datasets

BENCH_TMP = Path("/tmp/bench_luigi")
TARGET_TABLE = "silver.flights_clean_bench_luigi"


class ExtractBronzeLuigi(luigi.Task):
    run_id = luigi.Parameter()

    def output(self):
        return luigi.LocalTarget(str(BENCH_TMP / f"{self.run_id}_extracted.ok"))

    def run(self):
        BENCH_TMP.mkdir(parents=True, exist_ok=True)
        for name, sql in [
            ("flights", "SELECT * FROM bronze.raw_flights;"),
            ("weather", "SELECT * FROM bronze.raw_weather;"),
            ("airlines", "SELECT * FROM bronze.raw_airlines;"),
            ("airports", "SELECT * FROM bronze.raw_airports;"),
            ("planes", "SELECT * FROM bronze.raw_planes;"),
        ]:
            query_dataframe(sql).to_parquet(BENCH_TMP / f"{self.run_id}_{name}.parquet", index=False)
        with self.output().open("w") as f:
            f.write("OK")


class CleanValidateSilverLuigi(luigi.Task):
    run_id = luigi.Parameter()

    def requires(self):
        return ExtractBronzeLuigi(run_id=self.run_id)

    def output(self):
        return luigi.LocalTarget(str(BENCH_TMP / f"{self.run_id}_flights_clean.parquet"))

    def run(self):
        cleaned, _ = clean_and_validate_datasets(
            raw_flights=pd.read_parquet(BENCH_TMP / f"{self.run_id}_flights.parquet"),
            raw_weather=pd.read_parquet(BENCH_TMP / f"{self.run_id}_weather.parquet"),
            raw_airlines=pd.read_parquet(BENCH_TMP / f"{self.run_id}_airlines.parquet"),
            raw_airports=pd.read_parquet(BENCH_TMP / f"{self.run_id}_airports.parquet"),
            raw_planes=pd.read_parquet(BENCH_TMP / f"{self.run_id}_planes.parquet"),
        )
        cleaned["flights_clean"].to_parquet(self.output().path, index=False)


class LoadSilverLuigi(luigi.Task):
    run_id = luigi.Parameter()

    def requires(self):
        return CleanValidateSilverLuigi(run_id=self.run_id)

    def output(self):
        return luigi.LocalTarget(str(BENCH_TMP / f"{self.run_id}_loaded.ok"))

    def run(self):
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE TABLE IF NOT EXISTS {TARGET_TABLE} (LIKE silver.flights_clean INCLUDING ALL);"
                )
            conn.commit()
        df = pd.read_parquet(self.input().path)
        rows = truncate_and_copy(df, TARGET_TABLE)
        with self.output().open("w") as f:
            f.write(str(rows))


if __name__ == "__main__":
    if BENCH_TMP.exists():
        shutil.rmtree(BENCH_TMP)
    t0 = time.perf_counter()
    rid = f"run_{int(time.time() * 1000)}"
    ok = luigi.build([LoadSilverLuigi(run_id=rid)], local_scheduler=True, log_level="WARNING")
    if not ok:
        raise RuntimeError("Luigi pipeline failed")
    rows = int((BENCH_TMP / f"{rid}_loaded.ok").read_text(encoding="utf-8").strip())
    elapsed = round(time.perf_counter() - t0, 3)
    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    print(f"BENCH_RESULT|luigi|{rows}|{elapsed}|{peak_mb}", flush=True)
