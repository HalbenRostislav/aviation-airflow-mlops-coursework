from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR, PROJECT_ROOT

AIRFLOW_SCHEDULER_CONTAINER = "aviation_airflow_scheduler"
AIRFLOW_WEBSERVER_CONTAINER = "aviation_airflow_webserver"
BENCHMARK_CONTAINER = "aviation_benchmark_runner"

_MEM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)")


def _to_mib(mem_token: str) -> float:
    """Convert docker stats memory token (e.g. '512.4MiB', '1.02GiB', '640MB') strictly to MiB."""
    m = _MEM_RE.search(mem_token.strip())
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2)
    factors = {
        "B": 1.0 / (1024.0 * 1024.0),
        "KiB": 1.0 / 1024.0,
        "MiB": 1.0,
        "GiB": 1024.0,
        "kB": 1000.0 / (1024.0 * 1024.0),
        "MB": (1000.0 ** 2) / (1024.0 ** 2),
        "GB": (1000.0 ** 3) / (1024.0 ** 2),
    }
    return round(val * factors.get(unit, 1.0), 2)


def _sample_docker_mem_mib(containers: list[str]) -> float:
    """Return summed MemUsage in MiB across the given Docker containers."""
    cmd = ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", *containers]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return 0.0
    total = 0.0
    for line in proc.stdout.splitlines():
        if "/" in line:
            used_part = line.split("/", 1)[0].strip()
            total += _to_mib(used_part)
    return round(total, 2)


def _count_orchestration_loc(path: Path) -> int:
    """Count non-empty, non-comment orchestration-wrapper LOC strictly above '# --- BENCHMARK CLI ---'."""
    lines = path.read_text(encoding="utf-8").splitlines()
    count = 0
    for ln in lines:
        s = ln.strip()
        if s == "# --- BENCHMARK CLI ---":
            break
        if s and not s.startswith("#"):
            count += 1
    return count


def _run_monitored_trial(
    tool_name: str,
    cmd: list[str],
    mem_containers: list[str],
    sample_interval_sec: float = 0.25,
) -> dict[str, Any]:
    """Execute one benchmark trial while polling container RAM in MiB before and during execution."""
    idle_mib = _sample_docker_mem_mib(mem_containers)
    samples: list[float] = [idle_mib]
    stop_evt = threading.Event()

    def _poller() -> None:
        while not stop_evt.is_set():
            val = _sample_docker_mem_mib(mem_containers)
            if val > 0:
                samples.append(val)
            stop_evt.wait(sample_interval_sec)

    poller_thread = threading.Thread(target=_poller, daemon=True)
    poller_thread.start()

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    finally:
        wall_sec = round(time.perf_counter() - t0, 3)
        stop_evt.set()
        poller_thread.join(timeout=3.0)

    combined = f"{proc.stdout}\n{proc.stderr}"
    markers = [ln.strip() for ln in combined.splitlines() if "BENCH_TASK_RESULT|" in ln]
    if not markers:
        raise RuntimeError(f"Missing BENCH_TASK_RESULT marker for {tool_name}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    payload = markers[-1].split("BENCH_TASK_RESULT|", 1)[1]
    _, rows_s, tables_s, task_s, rss_s = payload.split("|")

    peak_mib = round(max(samples), 2)
    delta_mib = round(max(peak_mib - idle_mib, 0.0), 2)
    return {
        "tool": tool_name,
        "total_rows_written": int(rows_s),
        "tables_written": int(tables_s),
        "wall_time_sec": wall_sec,
        "task_time_sec": float(task_s),
        "orchestrator_overhead_sec": round(max(wall_sec - float(task_s), 0.0), 3),
        "container_idle_ram_mib": idle_mib,
        "container_peak_ram_mib": peak_mib,
        "container_ram_delta_mib": delta_mib,
        "proc_peak_rss_mib": float(rss_s),
    }


def _summarize_series(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def _summarize_tool(
    tool_key: str,
    version: str,
    trials_data: list[dict[str, Any]],
    wrapper_loc: int,
    mem_scope: str,
) -> dict[str, Any]:
    cold = trials_data[0]
    warm = trials_data[1:] if len(trials_data) > 1 else trials_data

    wall_all = [r["wall_time_sec"] for r in trials_data]
    wall_warm = [r["wall_time_sec"] for r in warm]
    task_warm = [r["task_time_sec"] for r in warm]
    peak_ram_warm = [r["container_peak_ram_mib"] for r in warm]
    idle_ram_all = [r["container_idle_ram_mib"] for r in trials_data]
    delta_ram_warm = [r["container_ram_delta_mib"] for r in warm]
    rss_warm = [r["proc_peak_rss_mib"] for r in warm]

    return {
        "tool": tool_key,
        "version": version,
        "mem_scope": mem_scope,
        "total_trials": len(trials_data),
        "warm_trials": len(warm),
        "tables_written": trials_data[-1]["tables_written"],
        "total_rows_written": trials_data[-1]["total_rows_written"],
        "cold_wall_time_sec": cold["wall_time_sec"],
        "cold_task_time_sec": cold["task_time_sec"],
        "wall_time_all_sec": _summarize_series(wall_all),
        "wall_time_warm_sec": _summarize_series(wall_warm),
        "task_time_warm_sec": _summarize_series(task_warm),
        "container_idle_ram_mib": round(statistics.mean(idle_ram_all), 2),
        "container_peak_ram_mib": _summarize_series(peak_ram_warm),
        "container_ram_delta_mib": _summarize_series(delta_ram_warm),
        "proc_peak_rss_mib": _summarize_series(rss_warm),
        "orchestration_wrapper_loc": wrapper_loc,
        "trials": trials_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified fair benchmark for Airflow 2.10.5, Prefect 3, and Luigi 3 on identical 5-table Bronze->Silver ETL."
    )
    parser.add_argument("--trials", type=int, default=6, help="Total trials per orchestrator (1 cold + N-1 warm, default=6).")
    parser.add_argument("--sample-interval", type=float, default=0.25, help="docker stats polling interval in seconds.")
    args = parser.parse_args()
    if args.trials < 2:
        raise ValueError("--trials must be >= 2 to separate cold start from warm runs.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "airflow",
            "Apache Airflow 2.10.5 (LocalExecutor, dags test)",
            ["docker", "exec", AIRFLOW_SCHEDULER_CONTAINER, "airflow", "dags", "test", "aviation_silver_benchmark", "2025-01-01"],
            [AIRFLOW_SCHEDULER_CONTAINER, AIRFLOW_WEBSERVER_CONTAINER],
            "scheduler + webserver containers (MiB)",
            PROJECT_ROOT / "dags" / "bench_airflow_silver_dag.py",
        ),
        (
            "prefect",
            "Prefect 3.3.x (ephemeral local server)",
            ["docker", "exec", "-e", "PREFECT_LOGGING_LEVEL=WARNING", BENCHMARK_CONTAINER, "python", "-m", "src.prefect_etl_benchmark"],
            [BENCHMARK_CONTAINER],
            "benchmark-runner container (MiB)",
            PROJECT_ROOT / "src" / "prefect_etl_benchmark.py",
        ),
        (
            "luigi",
            "Luigi 3.8.x (local scheduler)",
            ["docker", "exec", BENCHMARK_CONTAINER, "python", "-m", "src.luigi_etl_benchmark"],
            [BENCHMARK_CONTAINER],
            "benchmark-runner container (MiB)",
            PROJECT_ROOT / "src" / "luigi_etl_benchmark.py",
        ),
    ]

    all_trial_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for tool_key, version, cmd, mem_containers, mem_scope, wrapper_path in specs:
        wrapper_loc = _count_orchestration_loc(wrapper_path)
        tool_trials: list[dict[str, Any]] = []
        print(f"\n=== Benchmarking {tool_key} ({args.trials} trials: 1 cold + {args.trials - 1} warm) ===")
        for trial_idx in range(1, args.trials + 1):
            phase = "cold" if trial_idx == 1 else "warm"
            rec = _run_monitored_trial(tool_key, cmd, mem_containers, sample_interval_sec=args.sample_interval)
            rec["trial"] = trial_idx
            rec["phase"] = phase
            tool_trials.append(rec)
            all_trial_rows.append(rec)
            print(
                f"[{tool_key}][{trial_idx}/{args.trials} {phase}] "
                f"tables={rec['tables_written']} rows={rec['total_rows_written']} "
                f"wall={rec['wall_time_sec']}s task={rec['task_time_sec']}s "
                f"idle_ram={rec['container_idle_ram_mib']}MiB peak_ram={rec['container_peak_ram_mib']}MiB "
                f"proc_rss={rec['proc_peak_rss_mib']}MiB"
            )

        # Verify identical workload written
        assert all(r["tables_written"] == 5 for r in tool_trials), f"{tool_key} did not write all 5 Silver tables!"
        summaries[tool_key] = _summarize_tool(tool_key, version, tool_trials, wrapper_loc, mem_scope)

    # Confirm exact row-count parity across all 3 orchestrators
    row_totals = {k: summaries[k]["total_rows_written"] for k in ("airflow", "prefect", "luigi")}
    assert len(set(row_totals.values())) == 1, f"Row count mismatch across orchestrators: {row_totals}"

    shared_core_loc = _count_orchestration_loc(PROJECT_ROOT / "src" / "silver_core.py")
    full_dag_loc = _count_orchestration_loc(PROJECT_ROOT / "dags" / "aviation_etl_ml_dag.py")

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_scope": (
            "Identical 5-table Bronze -> Silver ETL + Pandera DQ (flights, weather, airlines, airports, planes) "
            "using shared src/silver_core.py against PostgreSQL 16"
        ),
        "methodology": {
            "trials_per_tool": args.trials,
            "cold_trials": 1,
            "warm_trials": args.trials - 1,
            "timing_metrics": "Unified end-to-end wall_time_sec AND in-task task_time_sec for all three tools",
            "ram_metrics": "Unified docker stats container peak/idle MiB (1 MiB = 1024^2 B) + in-process peak RSS MiB",
            "loc_metric": "Orchestration wrapper LOC exclusively for the identical bronze->silver step",
        },
        "shared_silver_core_loc": shared_core_loc,
        "airflow_full_6task_dag_loc": full_dag_loc,
        "airflow": summaries["airflow"],
        "prefect": summaries["prefect"],
        "luigi": summaries["luigi"],
    }

    json_path = ARTIFACTS_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export raw per-trial CSV
    trials_csv = ARTIFACTS_DIR / "benchmark_trials.csv"
    trial_fields = [
        "tool", "trial", "phase", "tables_written", "total_rows_written",
        "wall_time_sec", "task_time_sec", "orchestrator_overhead_sec",
        "container_idle_ram_mib", "container_peak_ram_mib", "container_ram_delta_mib", "proc_peak_rss_mib",
    ]
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=trial_fields)
        writer.writeheader()
        for row in all_trial_rows:
            writer.writerow({k: row[k] for k in trial_fields})

    # Export aggregated summary CSV
    summary_csv = ARTIFACTS_DIR / "benchmark_summary.csv"
    summary_fields = [
        "tool", "version", "tables_written", "total_rows_written", "total_trials", "warm_trials",
        "cold_wall_time_sec", "warm_wall_mean_sec", "warm_wall_median_sec", "warm_wall_std_sec",
        "warm_task_mean_sec", "warm_task_median_sec", "warm_task_std_sec",
        "container_idle_ram_mib", "container_peak_ram_mean_mib", "container_ram_delta_mean_mib",
        "proc_peak_rss_mean_mib", "orchestration_wrapper_loc",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for k in ("airflow", "prefect", "luigi"):
            s = summaries[k]
            writer.writerow({
                "tool": k,
                "version": s["version"],
                "tables_written": s["tables_written"],
                "total_rows_written": s["total_rows_written"],
                "total_trials": s["total_trials"],
                "warm_trials": s["warm_trials"],
                "cold_wall_time_sec": s["cold_wall_time_sec"],
                "warm_wall_mean_sec": s["wall_time_warm_sec"]["mean"],
                "warm_wall_median_sec": s["wall_time_warm_sec"]["median"],
                "warm_wall_std_sec": s["wall_time_warm_sec"]["std"],
                "warm_task_mean_sec": s["task_time_warm_sec"]["mean"],
                "warm_task_median_sec": s["task_time_warm_sec"]["median"],
                "warm_task_std_sec": s["task_time_warm_sec"]["std"],
                "container_idle_ram_mib": s["container_idle_ram_mib"],
                "container_peak_ram_mean_mib": s["container_peak_ram_mib"]["mean"],
                "container_ram_delta_mean_mib": s["container_ram_delta_mib"]["mean"],
                "proc_peak_rss_mean_mib": s["proc_peak_rss_mib"]["mean"],
                "orchestration_wrapper_loc": s["orchestration_wrapper_loc"],
            })

    print(f"\nSaved unified benchmark outputs:\n  - {json_path}\n  - {trials_csv}\n  - {summary_csv}")


if __name__ == "__main__":
    main()
