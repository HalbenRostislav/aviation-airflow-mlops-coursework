# Верифікований список наукових і технічних джерел (2021–2026 рр.)

Список сформовано та перевірено через офіційні наукометричні реєстри й API (Crossref, OpenAlex, arXiv, DataCite/Zenodo, OpenLibrary) та прямі HTTP-запити до офіційної документації. Оформлення бібліографічних записів виконано відповідно до **ДСТУ 8302:2015** із наскрізною нумерацією `[1]`–`[15]` для прямого цитування в тексті курсової роботи.

---

## Блок 1. Оркестрація пайплайнів даних, Data Engineering, якість даних та MLOps (7 рецензованих статей, 2021–2026)

1. **Yasmin J., Wang J. A., Tian Y., Adams B.** An empirical study of developers’ challenges in implementing Workflows as Code: A case study on Apache Airflow // *Journal of Systems and Software*. 2025. Vol. 219. Art. 112248. DOI: https://doi.org/10.1016/j.jss.2024.112248 *(Препринт: arXiv:2406.00180)*.
   - **Верифікація:** Crossref / Elsevier Q1 / arXiv.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.2, 1.3):** емпірична таксономія проблем парадигми *Workflows as Code* в Apache Airflow (помилки конфігурації DAG, залежності завдань, тестування та відлагодження, обмеження масштабування планувальника).

2. **Gorjala B., Ghaleb T. A.** DEPosit: A Dataset of Open-Source Repositories for Data Engineering Pipelines // *2026 IEEE International Conference on Software Maintenance and Evolution (ICSME)*. 2026. P. 1228–1232. DOI: https://doi.org/10.1109/ICSME67971.2026.00148.
   - **Верифікація:** Crossref / IEEE Xplore / OpenAlex.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.1, 1.3, 1.4):** емпіричний аналіз екосистеми відкритих репозиторіїв пайплайнів даних (1952 репозиторії, 1 507 694 коміти), що охоплює артефакти Apache Airflow DAGs, Prefect flows, Luigi, Dagster та dbt і демонструє практичне поширення CI/CD та оркестрації як коду.

3. **Matskin M., Tahmasebi S., Layegh A., Payberah A. H., Thomas A., Nikolov N., Roman D.** A Survey of Big Data Pipeline Orchestration Tools from the Perspective of the DataCloud Project // *CEUR Workshop Proceedings / Zenodo*. 2021. DOI: https://doi.org/10.5281/zenodo.5910890.
   - **Верифікація:** DataCite / Zenodo record 5910890 / OpenAlex.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.2, 1.4):** система критеріїв порівняння оркестраторів Big Data пайплайнів (повторне використання компонентів, механізми передавання даних між кроками, розділення відповідальності між описом графа та виконанням).

4. **Nagpal M.** A reproducible benchmark harness for comparing workflow orchestration engines: Temporal, Conductor, and Apache Airflow // *SoftwareX*. 2026. Vol. 35. Art. 102998. DOI: https://doi.org/10.1016/j.softx.2026.102998.
   - **Верифікація:** Crossref / Elsevier SoftwareX / OpenAlex.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.4; Розділ 3, підрозд. 3.1, 3.4):** методологія відтворюваного бенчмаркінгу оркестраторів у зафіксованому Docker Compose + PostgreSQL середовищі (латентність планування, послідовні ланцюги, повтори при збоях) для обґрунтування власного міні-бенчмарку Airflow vs Prefect/Luigi.

5. **Böther M., Robroek T., Gsteiger V., Holzinger R., Ma X., Tözün P., Klimovic A.** Modyn: Data-Centric Machine Learning Pipeline Orchestration // *Proceedings of the ACM on Management of Data*. 2025. Vol. 3, No. 1. P. 1–30. DOI: https://doi.org/10.1145/3709705.
   - **Верифікація:** Crossref / ACM SIGMOD 2025 / OpenAlex.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.5; Розділ 2, підрозд. 2.3):** принципи data-centric оркестрації ML-пайплайнів для зростаючих наборів даних, політики регулярного перенавчання моделей та узгодження ETL-шару з ML-тренуванням.

6. **Tu D., He Y., Cui W., Ge S., Zhang H., Han S., Zhang D., Chaudhuri S.** Auto-Validate by-History: Auto-Program Data Quality Constraints to Validate Recurring Data Pipelines // *Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*. 2023. P. 4991–5003. DOI: https://doi.org/10.1145/3580305.3599776 *(Препринт: arXiv:2306.02421)*.
   - **Верифікація:** Crossref / ACM SIGKDD 2023 / arXiv.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.2, 1.5; Розділ 2, підрозд. 2.5):** обґрунтування обов’язкового етапу автоматизованої валідації якості даних (перевірки схеми та дрейфу даних) у регулярних ETL/ML-пайплайнах перед завантаженням у `silver` та `gold`.

7. **Kreuzberger D., Kühl N., Hirschl S.** Machine Learning Operations (MLOps): Overview, Definition, and Architecture // *IEEE Access*. 2023. Vol. 11. P. 31866–31879. DOI: https://doi.org/10.1109/ACCESS.2023.3262138.
   - **Верифікація:** Crossref / IEEE Xplore / OpenAlex.
   - **Нотатки щодо використання (Розділ 1, підрозд. 1.5; Розділ 2, підрозд. 2.3):** еталонна архітектура MLOps (компоненти CI/CD/CT, оркестрація конвеєра ознак, трекінг експериментів, Model Registry та автоматизований batch inference).

---

## Блок 2. Прогнозування затримок авіарейсів методами ML та кластеризація маршрутів/аеропортів (4 рецензовані статті, 2021–2026)

8. **Güvercin M., Ferhatosmanoğlu N., Gedik B.** Forecasting Flight Delays Using Clustered Models Based on Airport Networks // *IEEE Transactions on Intelligent Transportation Systems*. 2021. Vol. 22, No. 5. P. 3179–3189. DOI: https://doi.org/10.1109/TITS.2020.2990960.
   - **Верифікація:** Crossref / IEEE T-ITS / OpenAlex.
   - **Нотатки щодо використання (Розділ 2, підрозд. 2.1, 2.2, 2.4; Розділ 3, підрозд. 3.3):** обґрунтування задачі кластеризації аеропортів і маршрутів (`gold.dim_route_clusters`) з урахуванням мережевого поширення затримок (delay propagation) та операційної схожості вузлів.

9. **Wu Y., Mei G., Shao K.** Revealing influence of meteorological conditions and flight factors on delays using XGBoost // *Journal of Computational Mathematics and Data Science*. 2022. Vol. 3. Art. 100030. DOI: https://doi.org/10.1016/j.jcmds.2022.100030.
   - **Верифікація:** Crossref / Elsevier JCMDS / OpenAlex.
   - **Нотатки щодо використання (Розділ 2, підрозд. 2.1, 2.5; Розділ 3, підрозд. 3.3, 3.4):** методологія побудови ознак (часові, перевізник, аеропорти вильоту/прильоту), застосування градієнтного бустингу XGBoost і доведення обмеженого впливу поодиноких чинників порівняно з комбінованими операційними ознаками.

10. **Dai M.** A hybrid machine learning-based model for predicting flight delay through aviation big data // *Scientific Reports*. 2024. Vol. 14, No. 1. Art. 4603. DOI: https://doi.org/10.1038/s41598-024-55217-z.
    - **Верифікація:** Crossref / Nature Portfolio Scientific Reports / OpenAlex.
    - **Нотатки щодо використання (Розділ 2, підрозд. 2.2, 2.5; Розділ 3, підрозд. 3.3, 3.4):** підходи до відбору інформативних ознак, кластеризації великих масивів авіаданих та побудови ансамблевих ML-моделей для прогнозування затримок рейсів.

11. **Akbar M. C., Nasution D., Abimanyu Y.** Improvement of a LightGBM-based machine learning flight delay prediction model through knowledge distillation and metaheuristic optimization under operational uncertainty // *Eastern-European Journal of Enterprise Technologies*. 2026. Vol. 5, No. 3 (143). P. 6–15. DOI: https://doi.org/10.15587/1729-4061.2026.369103.
    - **Верифікація:** Crossref / Східно-Європейський журнал передових технологій (Scopus) / OpenAlex.
    - **Нотатки щодо використання (Розділ 2, підрозд. 2.2; Розділ 3, підрозд. 3.3, 3.4):** обґрунтування вибору LightGBM для табличних авіаданих за умов операційної невизначеності, дисбалансу класів та оптимізації гіперпараметрів.

---

## Блок 3. Авторитетні технічні книги та офіційні специфікації (4 джерела, 2022–2026)

12. **Reis J., Housley M.** Fundamentals of Data Engineering: Plan and Build Robust Data Systems. Sebastopol, CA : O’Reilly Media, 2022. 446 p. ISBN 978-1-098-10830-4.
    - **Верифікація:** OpenLibrary / O’Reilly Media (ISBN 9781098108304).
    - **Нотатки щодо використання (Розділ 1, підрозд. 1.1, 1.2; Розділ 2, підрозд. 2.3, 2.4):** життєвий цикл інженерії даних (ingestion, storage, transformation, serving), ідемпотентність, бекфілінг, багатошарова Medallion-архітектура (Bronze/Silver/Gold) та розмірне моделювання за Кімбалом (схема «Зірка»).

13. **Apache Airflow Documentation (Release 2.10.5)** / The Apache Software Foundation. 2025. URL: https://airflow.apache.org/docs/apache-airflow/2.10.5/ (дата звернення: 07.12.2026).
    - **Верифікація:** прямий HTTP 200 запит до офіційної документації Apache Airflow 2.10.5.
    - **Нотатки щодо використання (Розділ 1, підрозд. 1.3, 1.4; Розділ 2, підрозд. 2.5; Розділ 3, підрозд. 3.1, 3.6):** архітектура Airflow 2.10.5 (Scheduler, Webserver, Metadata DB, LocalExecutor), TaskFlow API (`@dag`, `@task`), XCom, механізми повторів, catchup та бекфілінгу.

14. **Prefect 3 Documentation** / Prefect Technologies, Inc. 2026. URL: https://www.prefect.io/docs/v3/get-started (дата звернення: 07.12.2026).
    - **Верифікація:** прямий HTTP 200 запит до офіційної документації Prefect 3.
    - **Нотатки щодо використання (Розділ 1, підрозд. 1.3, 1.4; Розділ 3, підрозд. 3.4):** динамічна оркестрація в Prefect (`@flow`, `@task`, гібридна модель виконання, кешування та обробка збоїв), а також технічна база для дублюючого бенчмарк-скрипту `bronze -> silver`.

15. **MLflow Documentation** / LF Projects, LLC (The Linux Foundation). 2026. URL: https://mlflow.org/docs/latest/ (дата звернення: 07.12.2026).
    - **Верифікація:** прямий HTTP 200 запит до офіційної документації MLflow.
    - **Нотатки щодо використання (Розділ 1, підрозд. 1.5; Розділ 2, підрозд. 2.3; Розділ 3, підрозд. 3.3, 3.6):** трекінг експериментів, логування параметрів/метрик/артефактів та версіонування моделей у MLflow Model Registry.

---

## Примітка (додаткові верифіковані кандидати для можливої заміни на Контрольній точці 1)
У межах підготовки також верифіковано два резервні джерела, які за потреби можуть замінити будь-яку позицію зі списку вище:
- **Luigi 3.8.1 Official Documentation** / Spotify AB. URL: https://luigi.readthedocs.io/en/stable/ (верифіковано HTTP 200).
- **Woźniak A. P., Milczarek M., Woźniak J.** MLOps Components, Tools, Process, and Metrics: A Systematic Literature Review // *IEEE Access*. 2025. Vol. 13. P. 22166–22175. DOI: https://doi.org/10.1109/ACCESS.2025.3534990 (верифіковано через Crossref).
