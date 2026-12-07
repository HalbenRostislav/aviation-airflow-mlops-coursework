CREATE TABLE IF NOT EXISTS gold.dim_airline (
    airline_sk SERIAL PRIMARY KEY,
    carrier_code TEXT UNIQUE NOT NULL,
    airline_name TEXT NOT NULL,
    total_flights INTEGER NOT NULL,
    avg_dep_delay DOUBLE PRECISION NOT NULL,
    avg_arr_delay DOUBLE PRECISION NOT NULL,
    delay_rate_15m DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_airport (
    airport_sk SERIAL PRIMARY KEY,
    iata_code TEXT UNIQUE NOT NULL,
    airport_name TEXT NOT NULL,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    altitude_ft DOUBLE PRECISION,
    tz_offset DOUBLE PRECISION,
    is_nyc_hub BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_date (
    date_sk INTEGER PRIMARY KEY,
    flight_date DATE UNIQUE NOT NULL,
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    day INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    day_name TEXT NOT NULL,
    is_weekend BOOLEAN NOT NULL,
    season TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_route_clusters (
    route_cluster_sk SERIAL PRIMARY KEY,
    route_code TEXT UNIQUE NOT NULL,
    origin_iata TEXT NOT NULL,
    dest_iata TEXT NOT NULL,
    total_flights INTEGER NOT NULL,
    avg_distance DOUBLE PRECISION NOT NULL,
    avg_arr_delay DOUBLE PRECISION NOT NULL,
    delay_rate_15m DOUBLE PRECISION NOT NULL,
    delay_std DOUBLE PRECISION NOT NULL,
    pct_bad_weather DOUBLE PRECISION NOT NULL,
    cluster_id INTEGER NOT NULL,
    cluster_label TEXT NOT NULL,
    silhouette_sample DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.fact_flights (
    flight_sk BIGSERIAL PRIMARY KEY,
    flight_key TEXT UNIQUE NOT NULL,
    date_sk INTEGER NOT NULL REFERENCES gold.dim_date(date_sk),
    airline_sk INTEGER NOT NULL REFERENCES gold.dim_airline(airline_sk),
    origin_airport_sk INTEGER NOT NULL REFERENCES gold.dim_airport(airport_sk),
    dest_airport_sk INTEGER NOT NULL REFERENCES gold.dim_airport(airport_sk),
    route_code TEXT NOT NULL,
    flight_number INTEGER NOT NULL,
    tailnum TEXT NOT NULL,
    sched_dep_time INTEGER NOT NULL,
    sched_dep_hour INTEGER NOT NULL,
    sched_arr_time INTEGER NOT NULL,
    dep_delay_min DOUBLE PRECISION NOT NULL,
    arr_delay_min DOUBLE PRECISION NOT NULL,
    air_time_min DOUBLE PRECISION NOT NULL,
    distance_miles DOUBLE PRECISION NOT NULL,
    temp_f DOUBLE PRECISION NOT NULL,
    dewp_f DOUBLE PRECISION NOT NULL,
    humid_pct DOUBLE PRECISION NOT NULL,
    wind_speed_mph DOUBLE PRECISION NOT NULL,
    precip_in DOUBLE PRECISION NOT NULL,
    visib_miles DOUBLE PRECISION NOT NULL,
    pressure_mb DOUBLE PRECISION NOT NULL,
    is_delayed_15m SMALLINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_flights_date ON gold.fact_flights(date_sk);
CREATE INDEX IF NOT EXISTS idx_fact_flights_airline ON gold.fact_flights(airline_sk);
CREATE INDEX IF NOT EXISTS idx_fact_flights_origin ON gold.fact_flights(origin_airport_sk);
CREATE INDEX IF NOT EXISTS idx_fact_flights_dest ON gold.fact_flights(dest_airport_sk);
CREATE INDEX IF NOT EXISTS idx_fact_flights_route ON gold.fact_flights(route_code);
CREATE INDEX IF NOT EXISTS idx_fact_flights_delayed ON gold.fact_flights(is_delayed_15m);

CREATE TABLE IF NOT EXISTS gold.ml_flight_predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    flight_sk BIGINT NOT NULL REFERENCES gold.fact_flights(flight_sk),
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_prob DOUBLE PRECISION NOT NULL,
    predicted_delay_15m SMALLINT NOT NULL,
    actual_delay_15m SMALLINT NOT NULL,
    risk_tier TEXT NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
