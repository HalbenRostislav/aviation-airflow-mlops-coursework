# Aviation Analytics DWH & Orchestrated ETL/ML Pipeline

Проєкт практичної частини курсової роботи з дисципліни **«Методи та засоби інженерії даних та знань»** (НУ «Полтавська політехніка імені Юрія Кондратюка», ННІ інформаційних технологій і робототехніки, кафедра КІТС, 2026 р.).

- **Виконав:** студент групи 502ТН **Галбен Ростислав Русланович**
- **Керівник:** старший викладач **Гайтан Олена Миколаївна**
- **Теоретична тема (Розділ 1):** Тема № 8 — «Підходи до автоматизації пайплайнів даних: оркестрація за допомогою Airflow, Prefect та Luigi».
- **Практичний варіант (Розділи 2–3):** Варіант № 24 (*Aviation Analytics*) — побудова сховища даних (Bronze/Silver/Gold + схема «Зірка») та оркестрованого ETL/ML-пайплайна для аналізу й прогнозування затримок авіарейсів.

## Архітектура та технологічний стек
- **Сховище даних (DWH):** `PostgreSQL 16` (`bronze`, `silver`, `gold`: `dim_date`, `dim_airline`, `dim_airport`, `dim_route_clusters`, `fact_flights`, `ml_flight_predictions`)
- **Оркестрація:** `Apache Airflow 2.10.5` (`LocalExecutor`, TaskFlow API `@dag`/`@task`) + уніфікований 6-прогінний бенчмарк на `Prefect 3.3.7` та `Luigi 3.8.1` (ідентичні 5 таблиць Silver = 200 045 рядків + Pandera DQ)
- **Якість даних та ідемпотентність:** `Pandera 0.22.1` (`artifacts/data_quality_report.json`), причинна імпутація погоди без часового витоку, криптографічна SHA-256 перевірка ідемпотентності всіх 16 таблиць (`src/verify_idempotency.py`, `artifacts/idempotency_report.json`)
- **Машинне навчання та MLOps:** `scikit-learn`, `XGBoost`, `LightGBM` (горизонт прогнозування `T - 2 год`, причинне expanding-window кодування, суворий протокол Val-відбору й одноразового фінального тесту чемпіона `LightGBM`, кластеризація маршрутів K-Means), `MLflow 2.19.0` (Tracking + Model Registry)
- **Дані:** реальний відкритий набір даних US DOT/BTS + NOAA + FAA (`nycflights23`, 186 481 запис, січень–травень 2023 р.)

## Структура проєкту
```text
├── .env.example           # Шаблон змінних середовища (паролі й ключі без хардкоду)
├── dags/                  # Airflow DAGs (aviation_etl_ml_pipeline, aviation_silver_benchmark)
├── docker/                # docker-compose.yml, Dockerfiles, init-db SQL
├── sql/                   # DDL-скрипти для bronze / silver / gold
├── src/                   # ETL, Pandera DQ, Feature Engineering, ML, Inference, Benchmark, Idempotency, Visuals
├── notebooks/             # EDA та діагностика якості даних
├── docs/                  # Верифікований список джерел за ДСТУ 8302:2015 (sources.md)
└── artifacts/             # JSON/CSV-метрики, графіки (300 DPI), діаграми, скриншоти UI
```

## Швидкий запуск у Docker
```powershell
Copy-Item .env.example .env   # заповнити локальні паролі та AIRFLOW_WEBSERVER_SECRET_KEY
docker compose --env-file .env -f docker/docker-compose.yml --profile benchmark up -d --build
docker exec aviation_airflow_scheduler airflow dags trigger aviation_etl_ml_pipeline
docker exec aviation_airflow_scheduler python -m src.verify_idempotency --mode pre
docker exec aviation_airflow_scheduler airflow dags trigger aviation_etl_ml_pipeline
docker exec aviation_airflow_scheduler python -m src.verify_idempotency --mode post
docker exec aviation_airflow_scheduler python -m src.verify_idempotency --mode compare
python -m src.benchmark_orchestrators --trials 6
python -m src.generate_visuals
```
- **Airflow UI:** http://localhost:8080 (облікові дані з `.env`: `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD`)
- **MLflow UI:** http://localhost:5000
