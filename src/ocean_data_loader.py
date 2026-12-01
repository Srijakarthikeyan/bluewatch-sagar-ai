"""
src/ocean_data_loader.py
------------------------
Fetches real-time / recent ocean physics (SST + surface current vectors uo, vo)
from Copernicus Marine Service (GLOBAL_ANALYSISFORECAST_PHY_001_024) for the
Tamil Nadu coast, with an automatic offline/synthetic physics grid fallback.
"""

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import xarray as xr

from src.tn_maritime_geo import BBOX

CACHE_FILE = Path("data") / "ocean_grid_cache.nc"


def fetch_copernicus_grid(target_date: str | None = None) -> xr.Dataset:
    """
    Pulls a 2D surface slice (depth ~ 0.49m) of:
      - thetao : Sea Surface Temperature (deg C)
      - uo     : Eastward sea water velocity (m/s)
      - vo     : Northward sea water velocity (m/s)
    from Copernicus Marine Service using `copernicusmarine.open_dataset`.
    """
    import copernicusmarine

    if target_date is None:
        target_date = (datetime.utcnow() - timedelta(days=1)).strftime("%Y-%m-%d")

    ds = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m",
        variables=["thetao", "uo", "vo"],
        minimum_longitude=BBOX["min_lon"],
        maximum_longitude=BBOX["max_lon"],
        minimum_latitude=BBOX["min_lat"],
        maximum_latitude=BBOX["max_lat"],
        minimum_depth=0.0,
        maximum_depth=1.0,
        start_datetime=f"{target_date}T00:00:00",
        end_datetime=f"{target_date}T23:59:59",
    )

    # Select first time step and surface depth layer, then load into memory
    surface = ds.isel(time=0, depth=0).load()
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    surface.to_netcdf(CACHE_FILE)
    return surface


def build_fallback_ocean_grid() -> xr.Dataset:
    """
    Generates a physically realistic 0.083-degree (~9 km) 2D ocean physics grid
    for the Tamil Nadu coast (East India Coastal Current + thermal fronts)
    when offline or before Copernicus credentials are configured.
    """
    lats = np.arange(BBOX["min_lat"], BBOX["max_lat"], 0.083)
    lons = np.arange(BBOX["min_lon"], BBOX["max_lon"], 0.083)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Approximate Tamil Nadu coastline longitude as a function of latitude
    # (South tip ~78.1E at 8.2N curving northeast to ~80.3E at 13.3N)
    coast_lon = 78.1 + 0.43 * (lat_grid - 8.2)
    # Create a land mask (True = land, False = ocean), plus Sri Lanka landmass in SE
    is_tn_land = lon_grid < coast_lon
    is_sl_land = (lat_grid < 9.8) & (lon_grid > 79.85 + 0.15 * (9.8 - lat_grid))
    land_mask = is_tn_land | is_sl_land

    # Realistic Northeast Monsoon (Nov-Jan) southward East India Coastal Current (EICC)
    # Speed ~ 0.35 to 0.75 m/s flowing SSW parallel to the coast
    dist_offshore = np.maximum(lon_grid - coast_lon, 0.0)
    jet_profile = np.exp(-((dist_offshore - 0.35) ** 2) / 0.18)

    uo = -0.22 * jet_profile + 0.05 * np.sin(lat_grid * 3.0)
    vo = -0.55 * jet_profile + 0.06 * np.cos(lon_grid * 4.0)

    # SST field with a realistic coastal upwelling thermal front (prime fishing zone!)
    thetao = (
        28.4
        - 0.65 * np.exp(-((dist_offshore - 0.45) ** 2) / 0.08)
        + 0.25 * np.sin(lat_grid * 2.2)
    )

    # Mask land cells with NaN (just like real Copernicus NetCDF datasets)
    thetao = np.where(land_mask, np.nan, thetao)
    uo = np.where(land_mask, np.nan, uo)
    vo = np.where(land_mask, np.nan, vo)

    ds = xr.Dataset(
        data_vars={
            "thetao": (("latitude", "longitude"), np.round(thetao, 3)),
            "uo": (("latitude", "longitude"), np.round(uo, 3)),
            "vo": (("latitude", "longitude"), np.round(vo, 3)),
        },
        coords={"latitude": lats, "longitude": lons},
        attrs={"source": "BlueWatch Physics Fallback Grid (0.083 deg)"},
    )
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(CACHE_FILE)
    return ds


def load_ocean_grid(use_live_api: bool = False) -> tuple[xr.Dataset, str]:
    """
    Main entry point for Streamlit:
    1. If `use_live_api=True`, attempts Copernicus Marine live fetch.
    2. Otherwise loads `data/ocean_grid_cache.nc` if present.
    3. Falls back to generating the realistic 0.083-deg physics grid.
    Returns (xarray.Dataset, status_message).
    """
    if use_live_api:
        try:
            ds = fetch_copernicus_grid()
            return ds, "Live Copernicus Marine Service (0.083° Global Physics)"
        except Exception as exc:
            if CACHE_FILE.exists():
                return xr.open_dataset(CACHE_FILE), f"Cached NetCDF Grid (API fallback: {exc})"
            ds = build_fallback_ocean_grid()
            return ds, f"Simulated Coastal Physics Grid (Run `copernicusmarine login` for live feed)"

    if CACHE_FILE.exists():
        return xr.open_dataset(CACHE_FILE), "Local Cached Ocean Grid (data/ocean_grid_cache.nc)"

    ds = build_fallback_ocean_grid()
    return ds, "Simulated Coastal Physics Grid (0.083° EICC + Thermal Front)"