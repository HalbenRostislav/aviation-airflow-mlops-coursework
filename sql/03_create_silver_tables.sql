CREATE TABLE IF NOT EXISTS silver.flights_clean (
    flight_key TEXT PRIMARY KEY,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    day INTEGER NOT NULL,
    flight_date DATE NOT NULL,
    dep_time INTEGER NOT NULL,
    sched_dep_time INTEGER NOT NULL,
    dep_delay DOUBLE PRECISION NOT NULL,
    arr_time INTEGER NOT NULL,
    sched_arr_time INTEGER NOT NULL,
    arr_delay DOUBLE PRECISION NOT NULL,
    carrier TEXT NOT NULL,
    flight INTEGER NOT NULL,
    tailnum TEXT NOT NULL,
    origin TEXT NOT NULL,
    dest TEXT NOT NULL,
    air_time DOUBLE PRECISION NOT NULL,
    distance DOUBLE PRECISION NOT NULL,
    hour INTEGER NOT NULL,
    minute INTEGER NOT NULL,
    cleaned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS silver.weather_clean (
    origin TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    day INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    temp DOUBLE PRECISION NOT NULL,
    dewp DOUBLE PRECISION NOT NULL,
    humid DOUBLE PRECISION NOT NULL,
    wind_dir DOUBLE PRECISION,
    wind_speed DOUBLE PRECISION NOT NULL,
    precip DOUBLE PRECISION NOT NULL,
    pressure DOUBLE PRECISION NOT NULL,
    visib DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (origin, year, month, day, hour)
);

CREATE TABLE IF NOT EXISTS silver.airlines_clean (
    carrier TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS silver.airports_clean (
    faa TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    alt DOUBLE PRECISION,
    tz DOUBLE PRECISION,
    dst TEXT,
    tzone TEXT
);

CREATE TABLE IF NOT EXISTS silver.planes_clean (
    tailnum TEXT PRIMARY KEY,
    year INTEGER,
    type TEXT,
    manufacturer TEXT,
    model TEXT,
    engines INTEGER,
    seats INTEGER,
    engine TEXT
);
