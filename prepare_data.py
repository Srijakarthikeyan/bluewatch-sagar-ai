"""
prepare_data.py
----------------
Loads the raw SST data, cleans it, and calculates:
  - MMM      : Maximum Monthly Mean (baseline from a reference period)
  - HotSpot  : SST minus MMM
  - DHW      : Degree Heating Weeks (sum of HotSpots >= 1 C over 84 days / 7)
  - Alert level (NOAA Coral Reef Watch style)

Input : data/raw/sample_sst.csv
Output: data/processed/sst_with_indicators.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------- Settings ----------
RAW_FILE = Path("data") / "raw" / "sample_sst.csv"
OUT_FOLDER = Path("data") / "processed"
OUT_FILE = OUT_FOLDER / "sst_with_indicators.csv"

# Years used to calculate the baseline (MMM). Must NOT include bleaching years.
BASELINE_START = 2005
BASELINE_END = 2009

MAX_GAP_DAYS = 5        # fill missing values only if the gap is this short
HOTSPOT_MIN = 1.0       # only HotSpots >= 1 C count towards DHW
DHW_WINDOW_DAYS = 84    # 12 weeks


def load_raw_data():
    """Read the CSV and make sure dates and numbers have the right types."""
    df = pd.read_csv(RAW_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["sst_c"] = pd.to_numeric(df["sst_c"], errors="coerce")
    df = df.sort_values(["location", "date"]).reset_index(drop=True)
    return df


def fill_small_gaps(df):
    """Fill short gaps by interpolation; leave long gaps as missing."""
    df = df.copy()
    df["sst_was_missing"] = df["sst_c"].isna()

    filled_parts = []
    for name, part in df.groupby("location"):
        part = part.sort_values("date").copy()
        part["sst_c"] = part["sst_c"].interpolate(
            method="linear", limit=MAX_GAP_DAYS, limit_area="inside"
        )
        filled_parts.append(part)

    result = pd.concat(filled_parts, ignore_index=True)

    total_missing = int(result["sst_was_missing"].sum())
    still_missing = int(result["sst_c"].isna().sum())
    print(f"Missing SST values found : {total_missing}")
    print(f"Filled (short gaps)      : {total_missing - still_missing}")
    print(f"Still missing (long gaps): {still_missing}")
    return result


def calculate_mmm(df):
    """MMM = the warmest monthly-average SST, using the baseline years only."""
    base = df[(df["date"].dt.year >= BASELINE_START) & (df["date"].dt.year <= BASELINE_END)]
    monthly_means = base.groupby(["location", base["date"].dt.month])["sst_c"].mean()
    mmm = monthly_means.groupby("location").max()
    return mmm


def alert_level(hotspot, dhw):
    """NOAA Coral Reef Watch style categories (basic version)."""
    if pd.isna(hotspot) or pd.isna(dhw):
        return "No data"
    if hotspot <= 0:
        return "No Stress"
    if hotspot < 1:
        return "Watch"
    if dhw < 4:
        return "Warning"
    if dhw < 8:
        return "Alert Level 1"
    return "Alert Level 2"


def add_indicators(df, mmm):
    """Add MMM, HotSpot, DHW and alert level for every location."""
    parts = []
    for name, part in df.groupby("location"):
        part = part.sort_values("date").copy()

        part["mmm_c"] = mmm[name]
        part["hotspot_c"] = part["sst_c"] - part["mmm_c"]

        # Only HotSpots of 1 C or more are counted
        counted = part["hotspot_c"].where(part["hotspot_c"] >= HOTSPOT_MIN, 0.0)
        part["dhw_c_weeks"] = counted.rolling(DHW_WINDOW_DAYS, min_periods=1).sum() / 7.0

        parts.append(part)

    result = pd.concat(parts, ignore_index=True)
    result["alert_level"] = [
        alert_level(h, d) for h, d in zip(result["hotspot_c"], result["dhw_c_weeks"])
    ]

    for col in ["mmm_c", "hotspot_c", "dhw_c_weeks"]:
        result[col] = result[col].round(3)
    return result


def print_summary(df):
    """Quick check: highest DHW per location for a few years."""
    print("\nMaximum DHW (C-weeks) per location:")
    df = df.copy()
    df["year"] = df["date"].dt.year
    table = df[df["year"].isin([2008, 2010, 2013, 2016, 2020])].pivot_table(
        index="location", columns="year", values="dhw_c_weeks", aggfunc="max"
    )
    print(table.round(2).to_string())


def main():
    print("Loading raw data...")
    df = load_raw_data()

    print("\nCleaning missing values...")
    df = fill_small_gaps(df)

    print("\nCalculating MMM (baseline)...")
    mmm = calculate_mmm(df)
    print(mmm.round(3).to_string())

    print("\nCalculating HotSpot, DHW and alert levels...")
    df = add_indicators(df, mmm)

    OUT_FOLDER.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved: {OUT_FILE}")

    print_summary(df)


if __name__ == "__main__":
    main()