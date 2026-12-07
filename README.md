# Aviation Analytics DWH & Orchestrated ETL/ML Pipeline

Проєкт практичної частини курсової роботи з дисципліни **«Методи та засоби інженерії даних та знань»** (НУ «Полтавська політехніка імені Юрія Кондратюка», ННІ інформаційних технологій і робототехніки, кафедра КІТС, 2026 р.).

- **Виконав:** студент групи 502ТН **Галбен Ростислав Русланович**
- **Керівник:** старший викладач **Гайтан Олена Миколаївна**
- **Теоретична тема (Розділ 1):** Тема № 8 — «Підходи до автоматизації пайплайнів даних: оркестрація за допомогою Airflow, Prefect та Luigi».
- **Практичний варіант (Розділи 2–3):** Варіант № 24 (*Aviation Analytics*) — побудова сховища даних (Bronze/Silver/Gold + схема «Зірка») та оркестрованого ETL/ML-пайплайна для аналізу й прогнозування затримок авіарейсів.

## Архітектура та технологічний стек
- **Сховище даних (DWH):** `PostgreSQL 16` (`bronze`, `silver`, `gold`: `dim_date`, `dim_airline`, `dim_airport`, `dim_route_clusters`, `fact_flights`, `ml_flight_predictions`)
- **Оркестрація:** `Apache Airflow 2.10.5` (`LocalExecutor`, TaskFlow API `@dag`/`@task`) + бенчмарк на `Prefect 3` та `Luigi 3`
- **Валідація якості даних:** `Pandera` зі збереженням звіту у `artifacts/data_quality_report.json`
- **Машинне навчання та MLOps:** `scikit-learn`, `XGBoost`, `LightGBM` (класифікація затримок >15 хв + кластеризація маршрутів K-Means), `MLflow 2.19.0` (Tracking + Model Registry)
- **Дані:** реальний відкритий набір даних US DOT/BTS + NOAA + FAA (`nycflights23`, січень–травень 2023 р.)

## Структура проєкту
```text
├── dags/                  # Airflow DAG (aviation_etl_ml_pipeline)
├── docker/                # docker-compose.yml, Dockerfiles, init-db SQL
├── sql/                   # DDL-скрипти для bronze / silver / gold
├── src/                   # ETL, Pandera DQ, Feature Engineering, ML, Inference, Benchmark, Visuals
├── notebooks/             # EDA та діагностика якості даних
├── docs/                  # Верифікований список джерел (sources.md)
└── artifacts/             # JSON-метрики, графіки (300 DPI), діаграми, скриншоти UI
```

## Швидкий запуск у Docker
```powershell
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml exec airflow-scheduler airflow dags trigger aviation_etl_ml_pipeline
docker compose -f docker/docker-compose.yml --profile benchmark run --rm benchmark-runner python -m src.benchmark_orchestrators
```
- **Airflow UI:** http://localhost:8080 (`admin` / `admin`)
- **MLflow UI:** http://localhost:5000
