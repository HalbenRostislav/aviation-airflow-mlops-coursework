from __future__ import annotations

import json
from pathlib import Path

import luigi

from src.config import ARTIFACTS_DIR
from src.silver_core import run_bronze_to_silver_core

BENCH_TMP = Path("/tmp/bench_luigi")


class BronzeToSilverLuigi(luigi.Task):
    run_id = luigi.Parameter()

    def output(self):
        return luigi.LocalTarget(str(BENCH_TMP / f"{self.run_id}_done.json"))

    def run(self):
        BENCH_TMP.mkdir(parents=True, exist_ok=True)
        res = run_bronze_to_silver_core(
            target_schema="bench_luigi",
            report_path=ARTIFACTS_DIR / "bench_dq_luigi.json",
            bench_tool="luigi",
        )
        with self.output().open("w") as f:
            f.write(json.dumps(res))


# --- BENCHMARK CLI ---
if __name__ == "__main__":
    import shutil
    import time

    if BENCH_TMP.exists():
        shutil.rmtree(BENCH_TMP)
    rid = f"run_{int(time.time() * 1000)}"
    ok = luigi.build([BronzeToSilverLuigi(run_id=rid)], local_scheduler=True, log_level="WARNING")
    if not ok:
        raise RuntimeError("Luigi benchmark pipeline failed")
