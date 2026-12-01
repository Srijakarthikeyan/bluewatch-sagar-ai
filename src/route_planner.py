"""
src/route_planner.py
--------------------
AI & Algorithmic Maritime Navigation Core for BlueWatch 2.0 (Sagar-AI):
1. Spatial SST Gradient (Thermal Front) Potential Fishing Zone (PFZ) Scorer
2. Current-Aware A* Pathfinding with IMBL Maritime Geofencing
3. 6-Hour Lagrangian Drift Trajectory Predictor for Engine-Stalled Vessels
"""

import heapq
import numpy as np
import xarray as xr

from src.tn_maritime_geo import distance_to_imbl_km


def compute_pfz_hotspots(ds: xr.Dataset, top_k: int = 5) -> tuple[np.ndarray, list[dict]]:
    """
    Identifies high-probability Potential Fishing Zones (PFZs) on the Indian side
    of the IMBL using spatial Sea Surface Temperature gradients (|grad(SST)|),
    which indicate nutrient-rich oceanic thermal fronts.
    """
    sst = ds["thetao"].values
    lats = ds["latitude"].values
    lons = ds["longitude"].values

    # Fill NaNs temporarily for gradient computation, then re-mask land
    land_mask = np.isnan(sst)
    sst_filled = np.where(land_mask, np.nanmean(sst), sst)

    d_sst_lat, d_sst_lon = np.gradient(sst_filled)
    grad_mag = np.hypot(d_sst_lat, d_sst_lon)
    grad_mag = np.where(land_mask, 0.0, grad_mag)

    # Normalize PFZ score to 0 - 100 scale
    max_grad = np.nanmax(grad_mag) if np.nanmax(grad_mag) > 0 else 1.0
    pfz_score = (grad_mag / max_grad) * 100.0

    # Zero out cells near/on land or within 4 km of / east of the IMBL
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            if land_mask[i, j]:
                pfz_score[i, j] = 0.0
                continue
            # Exclude cells whose immediate neighbors are land (avoid shallow surf zone)
            i_min, i_max = max(0, i - 1), min(len(lats), i + 2)
            j_min, j_max = max(0, j - 1), min(len(lons), j + 2)
            if np.any(land_mask[i_min:i_max, j_min:j_max]):
                pfz_score[i, j] *= 0.25

            imbl_dist = distance_to_imbl_km(float(lat), float(lon))
            if imbl_dist < 4.0:
                pfz_score[i, j] = 0.0

    # Pick top_k spatially distinct hotspots
    flat_indices = np.argsort(pfz_score.ravel())[::-1]
    hotspots = []
    for idx in flat_indices:
        i, j = divmod(int(idx), len(lons))
        score = float(pfz_score[i, j])
        if score <= 5.0:
            break
        lat, lon = float(lats[i]), float(lons[j])
        # Keep hotspots at least ~25 km apart
        if any(np.hypot(lat - h["lat"], lon - h["lon"]) < 0.22 for h in hotspots):
            continue
        hotspots.append({
            "rank": len(hotspots) + 1,
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "pfz_score": round(score, 1),
            "sst_c": round(float(sst[i, j]), 2),
            "imbl_buffer_km": round(distance_to_imbl_km(lat, lon), 1),
        })
        if len(hotspots) >= top_k:
            break

    return pfz_score, hotspots


def _nearest_water_cell(
    lat: float, lon: float, lats: np.ndarray, lons: np.ndarray, navigable: np.ndarray
) -> tuple[int, int]:
    """Finds the closest navigable ocean grid cell (r, c) to a harbour or target."""
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    dist_sq = (lat_grid - lat) ** 2 + (lon_grid - lon) ** 2
    dist_sq = np.where(navigable, dist_sq, np.inf)
    r, c = np.unravel_index(int(np.argmin(dist_sq)), dist_sq.shape)
    return int(r), int(c)


def plan_current_aware_route(
    ds: xr.Dataset,
    start_lat: float,
    start_lon: float,
    goal_lat: float,
    goal_lon: float,
    boat_speed_mps: float = 4.5,   # ~8.7 knots typical mechanized fishing boat
    imbl_buffer_km: float = 3.0,   # Stay at least 3 km inside Indian waters
) -> dict:
    """
    Runs Current-Aware A* search across the 2D ocean velocity field (uo, vo).
    Minimizes transit time & fuel burn by riding favorable currents while
    strictly blocking land cells and the IMBL geofence buffer.
    """
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    uo = ds["uo"].values
    vo = ds["vo"].values
    n_rows, n_cols = len(lats), len(lons)

    # Build navigability mask (water AND safely on Indian side of IMBL)
    navigable = ~np.isnan(uo) & ~np.isnan(vo)
    for r in range(n_rows):
        for c in range(n_cols):
            if navigable[r, c]:
                if distance_to_imbl_km(float(lats[r]), float(lons[c])) < imbl_buffer_km:
                    navigable[r, c] = False

    start_rc = _nearest_water_cell(start_lat, start_lon, lats, lons, navigable)
    goal_rc = _nearest_water_cell(goal_lat, goal_lon, lats, lons, navigable)

    # 8-connected grid neighbors (dr, dc)
    neighbors = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    def cell_distance_m(r1: int, c1: int, r2: int, c2: int) -> float:
        dlat_m = (lats[r2] - lats[r1]) * 111000.0
        mean_lat_rad = np.radians(0.5 * (lats[r1] + lats[r2]))
        dlon_m = (lons[c2] - lons[c1]) * 111000.0 * np.cos(mean_lat_rad)
        return float(np.hypot(dlat_m, dlon_m))

    # A* priority queue: (f_score_seconds, g_score_seconds, (r, c))
    open_heap = [(0.0, 0.0, start_rc)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {start_rc: 0.0}
    max_speed = boat_speed_mps + 1.5  # Admissible heuristic upper bound

    found = False
    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current == goal_rc:
            found = True
            break
        if current_g > g_score.get(current, float("inf")):
            continue

        cr, cc = current
        for dr, dc in neighbors:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < n_rows and 0 <= nc < n_cols):
                continue
            if not navigable[nr, nc]:
                continue

            dist_m = cell_distance_m(cr, cc, nr, nc)
            # Unit heading vector from current cell to neighbor cell
            dlat_m = (lats[nr] - lats[cr]) * 111000.0
            dlon_m = (lons[nc] - lons[cc]) * 111000.0 * np.cos(np.radians(lats[cr]))
            ux, uy = dlon_m / dist_m, dlat_m / dist_m

            # Average ocean current vector along edge projected onto boat heading
            cur_u = 0.5 * (float(uo[cr, cc]) + float(uo[nr, nc]))
            cur_v = 0.5 * (float(vo[cr, cc]) + float(vo[nr, nc]))
            along_current = cur_u * ux + cur_v * uy

            # Effective ground speed (clamped to prevent zero/negative division)
            effective_speed = max(boat_speed_mps + along_current, 1.2)
            edge_time_sec = dist_m / effective_speed

            tentative_g = current_g + edge_time_sec
            if tentative_g < g_score.get((nr, nc), float("inf")):
                came_from[(nr, nc)] = current
                g_score[(nr, nc)] = tentative_g
                h_sec = cell_distance_m(nr, nc, goal_rc[0], goal_rc[1]) / max_speed
                heapq.heappush(open_heap, (tentative_g + h_sec, tentative_g, (nr, nc)))

    if not found:
        return {"success": False, "message": "No safe navigable route found inside IMBL buffer."}

    # Reconstruct path
    path_cells = [goal_rc]
    while path_cells[-1] in came_from:
        path_cells.append(came_from[path_cells[-1]])
    path_cells.reverse()

    waypoints = [(start_lat, start_lon)] + [
        (float(lats[r]), float(lons[c])) for r, c in path_cells
    ]

    # Compute total distance, transit hours, and fuel savings vs still-water baseline
    total_dist_km = sum(
        cell_distance_m(path_cells[i][0], path_cells[i][1], path_cells[i + 1][0], path_cells[i + 1][1]) / 1000.0
        for i in range(len(path_cells) - 1)
    )
    optimal_hours = g_score[goal_rc] / 3600.0
    baseline_hours = (total_dist_km * 1000.0 / boat_speed_mps) / 3600.0
    fuel_saved_pct = max(0.0, ((baseline_hours - optimal_hours) / max(baseline_hours, 1e-6)) * 100.0)
    min_imbl_margin = min(distance_to_imbl_km(lat, lon) for lat, lon in waypoints)

    return {
        "success": True,
        "waypoints": waypoints,
        "distance_km": round(total_dist_km, 2),
        "eta_hours": round(optimal_hours, 2),
        "fuel_saved_pct": round(fuel_saved_pct, 1),
        "min_imbl_margin_km": round(min_imbl_margin, 2),
    }


def simulate_engine_stall_drift(
    ds: xr.Dataset,
    start_lat: float,
    start_lon: float,
    hours: int = 6,
    step_minutes: int = 30,
) -> dict:
    """
    Lagrangian particle drift predictor: simulates where an engine-disabled boat
    will drift over `hours` based on local surface currents (uo, vo).
    Flags whether the boat is predicted to cross the IMBL.
    """
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    uo = ds["uo"].values
    vo = ds["vo"].values

    lat, lon = start_lat, start_lon
    dt_sec = step_minutes * 60.0
    steps = int((hours * 60) / step_minutes)

    trajectory = [{"hour": 0.0, "lat": lat, "lon": lon, "imbl_km": round(distance_to_imbl_km(lat, lon), 2)}]
    crosses_imbl = False
    crossing_hour = None

    for step in range(1, steps + 1):
        r = int(np.argmin(np.abs(lats - lat)))
        c = int(np.argmin(np.abs(lons - lon)))
        u_val = float(uo[r, c]) if not np.isnan(uo[r, c]) else 0.0
        v_val = float(vo[r, c]) if not np.isnan(vo[r, c]) else 0.0

        # Euler integration: convert meters displaced into degrees lat/lon
        dlat = (v_val * dt_sec) / 111000.0
        dlon = (u_val * dt_sec) / (111000.0 * np.cos(np.radians(lat)))
        lat += dlat
        lon += dlon

        imbl_dist = distance_to_imbl_km(lat, lon)
        elapsed_hr = round((step * step_minutes) / 60.0, 2)
        trajectory.append({
            "hour": elapsed_hr,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "imbl_km": round(imbl_dist, 2),
        })
        if imbl_dist <= 0.0 and not crosses_imbl:
            crosses_imbl = True
            crossing_hour = elapsed_hr

    return {
        "trajectory": trajectory,
        "crosses_imbl": crosses_imbl,
        "crossing_hour": crossing_hour,
        "final_imbl_margin_km": trajectory[-1]["imbl_km"],
    }