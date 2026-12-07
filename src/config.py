from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "sql"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
DIAGRAMS_DIR = ARTIFACTS_DIR / "diagrams"
SCREENSHOTS_DIR = ARTIFACTS_DIR / "screenshots"

DWH_CONN_URI = os.getenv(
    "DWH_CONN_URI",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/aviation_dwh",
)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

MONTH_START = int(os.getenv("AVIATION_MONTH_START", "1"))
MONTH_END = int(os.getenv("AVIATION_MONTH_END", "5"))

DATASET_BASE_URL = "https://raw.githubusercontent.com/moderndive/nycflights23/main/data"
DATASET_FILES = ("flights.rda", "weather.rda", "airlines.rda", "airports.rda", "planes.rda")

EXPERIMENT_CLASSIFICATION = "aviation_delay_prediction"
EXPERIMENT_CLUSTERING = "aviation_route_clustering"
REGISTERED_MODEL_NAME = "flight_delay_classifier"
RANDOM_STATE = 42
