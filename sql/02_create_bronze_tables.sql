CREATE TABLE IF NOT EXISTS bronze.raw_flights (
    year INTEGER,
    month INTEGER,
    day INTEGER,
    dep_time DOUBLE PRECISION,
    sched_dep_time INTEGER,
    dep_delay DOUBLE PRECISION,
    arr_time DOUBLE PRECISION,
    sched_arr_time INTEGER,
    arr_delay DOUBLE PRECISION,
    carrier TEXT,
    flight INTEGER,
    tailnum TEXT,
    origin TEXT,
    dest TEXT,
    air_time DOUBLE PRECISION,
    distance DOUBLE PRECISION,
    hour DOUBLE PRECISION,
    minute DOUBLE PRECISION,
    time_hour TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze.raw_weather (
    origin TEXT,
    year INTEGER,
    month INTEGER,
    day INTEGER,
    hour INTEGER,
    temp DOUBLE PRECISION,
    dewp DOUBLE PRECISION,
    humid DOUBLE PRECISION,
    wind_dir DOUBLE PRECISION,
    wind_speed DOUBLE PRECISION,
    wind_gust DOUBLE PRECISION,
    precip DOUBLE PRECISION,
    pressure DOUBLE PRECISION,
    visib DOUBLE PRECISION,
    time_hour TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze.raw_airlines (
    carrier TEXT,
    name TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze.raw_airports (
    faa TEXT,
    name TEXT,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    alt DOUBLE PRECISION,
    tz DOUBLE PRECISION,
    dst TEXT,
    tzone TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze.raw_planes (
    tailnum TEXT,
    year DOUBLE PRECISION,
    type TEXT,
    manufacturer TEXT,
    model TEXT,
    engines INTEGER,
    seats INTEGER,
    speed DOUBLE PRECISION,
    engine TEXT,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
