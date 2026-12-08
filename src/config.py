from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv(PROJECT_ROOT / ".env")

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "sql"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
DIAGRAMS_DIR = ARTIFACTS_DIR / "diagrams"
SCREENSHOTS_DIR = ARTIFACTS_DIR / "screenshots"


def build_dwh_conn_uri() -> str:
    """Resolve PostgreSQL DWH URI strictly from environment variables (no hardcoded secrets)."""
    explicit = os.getenv("DWH_CONN_URI", "").strip()
    if explicit:
        return explicit
    user = os.getenv("POSTGRES_USER", "").strip()
    password = os.getenv("POSTGRES_PASSWORD", "").strip()
    host = os.getenv("POSTGRES_HOST", "localhost").strip()
    port = os.getenv("POSTGRES_PORT", "5432").strip()
    db = os.getenv("POSTGRES_DWH_DB", "aviation_dwh").strip()
    if user and password:
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    return ""


DWH_CONN_URI = build_dwh_conn_uri()
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

MONTH_START = int(os.getenv("AVIATION_MONTH_START", "1"))
MONTH_END = int(os.getenv("AVIATION_MONTH_END", "5"))
TRAIN_END_MONTH = int(os.getenv("AVIATION_TRAIN_END_MONTH", "3"))
VAL_MONTH = int(os.getenv("AVIATION_VAL_MONTH", "4"))
PREDICTION_HORIZON_HOURS = int(os.getenv("PREDICTION_HORIZON_HOURS", "2"))

DATASET_BASE_URL = "https://raw.githubusercontent.com/moderndive/nycflights23/main/data"
DATASET_FILES = ("flights.rda", "weather.rda", "airlines.rda", "airports.rda", "planes.rda")

EXPERIMENT_CLASSIFICATION = "aviation_delay_prediction"
EXPERIMENT_CLUSTERING = "aviation_route_clustering"
REGISTERED_MODEL_NAME = "flight_delay_classifier"
RANDOM_STATE = 42
