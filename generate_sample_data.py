"""
generate_sample_data.py
-----------------------
Creates SYNTHETIC (fake) daily sea-surface temperature data for several
coral-reef regions of India, plus a small table of bleaching events.

IMPORTANT: This is only for building and testing the app.
Replace it with real satellite data (INCOIS / NOAA Coral Reef Watch) later.
All coordinates are APPROXIMATE and must be verified before real use.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------- Settings ----------
START_DATE = "2005-01-01"
END_DATE = "2023-12-31"
RANDOM_SEED = 42

# region -> {location: (latitude, longitude)}   (approximate, to be verified)
REGIONS = {
    "Gulf of Mannar": {
        "Mandapam": (9.28, 79.12),
        "Keezhakarai": (9.23, 78.78),
        "Vembar": (9.08, 78.38),
        "Tuticorin": (8.80, 78.20),
    },
    "Palk Bay": {
        "Rameswaram": (9.29, 79.31),
        "Thondi": (9.74, 79.01),
    },
    "Lakshadweep": {
        "Kavaratti": (10.57, 72.64),
        "Agatti": (10.86, 72.19),
    },
    "Andaman Islands": {
        "Port Blair": (11.62, 92.73),
        "Havelock": (11.97, 93.00),
    },
}

# Fake warming events: year -> (start date, end date, base extra warming in deg C)
WARMING_EVENTS = {
    2010: ("2010-04-15", "2010-06-30", 1.5),
    2016: ("2016-04-10", "2016-06-25", 1.7),
}

# Each region reacts a little differently to the fake events (just for testing)
REGION_EVENT_SCALE = {
    "Gulf of Mannar": 1.00,
    "Palk Bay": 0.95,
    "Lakshadweep": 0.85,
    "Andaman Islands": 1.05,
}

# Small offset per location so the charts are not identical
LOCATION_OFFSET = {
    "Mandapam": 0.10,
    "Keezhakarai": 0.00,
    "Vembar": -0.05,
    "Tuticorin": -0.10,
    "Rameswaram": 0.05,
    "Thondi": 0.00,
    "Kavaratti": 0.15,
    "Agatti": 0.10,
    "Port Blair": -0.05,
    "Havelock": 0.00,
}


def make_seasonal_cycle(dates):
    """Typical yearly SST pattern: warmest around April-May, second peak in autumn."""
    day_of_year = dates.day_of_year.values
    annual = 1.3 * np.cos(2 * np.pi * (day_of_year - 120) / 365.25)
    semi_annual = 0.4 * np.cos(4 * np.pi * (day_of_year - 290) / 365.25)
    return 28.5 + annual + semi_annual


def make_event_boost(dates, scale):
    """Extra warming during the fake 2010 and 2016 events (smooth rise and fall)."""
    boost = np.zeros(len(dates))
    for year, (start, end, extra) in WARMING_EVENTS.items():
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        inside = (dates >= start) & (dates <= end)
        if inside.sum() == 0:
            continue
        length = inside.sum()
        shape = np.sin(np.linspace(0, np.pi, length))  # 0 -> 1 -> 0
        boost[inside] = extra * scale * shape
    return boost


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    seasonal = make_seasonal_cycle(dates)

    rows = []
    for region, places in REGIONS.items():
        event_boost = make_event_boost(dates, REGION_EVENT_SCALE[region])

        for name, (lat, lon) in places.items():
            # Slowly changing random weather-like noise
            noise = rng.normal(0, 0.15, len(dates))
            noise = pd.Series(noise).rolling(5, min_periods=1).mean().values

            sst = seasonal + event_boost + LOCATION_OFFSET[name] + noise

            df = pd.DataFrame(
                {
                    "date": dates,
                    "region": region,
                    "location": name,
                    "latitude": lat,
                    "longitude": lon,
                    "sst_c": np.round(sst, 3),
                }
            )
            rows.append(df)

    data = pd.concat(rows, ignore_index=True)

    # Make a few values missing on purpose, to test missing-data handling
    missing_index = rng.choice(data.index, size=int(len(data) * 0.005), replace=False)
    data.loc[missing_index, "sst_c"] = np.nan

    # Bleaching events table (PLACEHOLDER dates - verify from published sources)
    events = pd.DataFrame(
        {
            "event_year": [2010, 2016],
            "start_date": ["2010-05-01", "2016-05-01"],
            "end_date": ["2010-06-30", "2016-06-30"],
            "source_note": [
                "Placeholder - verify with published reports",
                "Placeholder - verify with published reports",
            ],
        }
    )

    raw_folder = Path("data") / "raw"
    raw_folder.mkdir(parents=True, exist_ok=True)

    data.to_csv(raw_folder / "sample_sst.csv", index=False)
    events.to_csv(raw_folder / "bleaching_events.csv", index=False)

    print("Done!")
    print(f"Rows created: {len(data)}")
    print(f"Regions: {list(REGIONS.keys())}")
    print(f"Locations: {data['location'].nunique()}")
    print(f"Date range: {dates.min().date()} to {dates.max().date()}")
    print(f"Missing SST values: {int(data['sst_c'].isna().sum())}")
    print("Saved: data/raw/sample_sst.csv and data/raw/bleaching_events.csv")


if __name__ == "__main__":
    main()