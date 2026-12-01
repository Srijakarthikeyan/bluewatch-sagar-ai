"""
src/tn_maritime_geo.py
----------------------
Geospatial definitions for the Tamil Nadu coast, Palk Bay, and Gulf of Mannar:
- Ocean grid bounding box (8.0 N to 13.5 N, 78.0 E to 81.0 E)
- Major Tamil Nadu fishing harbours
- Approximate International Maritime Boundary Line (IMBL) coordinates
  (India - Sri Lanka 1974 & 1976 Maritime Boundary Agreements)
"""

import numpy as np

# Spatial bounding box covering Gulf of Mannar, Palk Bay, and Coromandel Coast
BBOX = {
    "min_lat": 8.2,
    "max_lat": 13.3,
    "min_lon": 78.0,
    "max_lon": 81.2,
}

# Major Tamil Nadu fishing harbours: name -> (lat, lon)
TN_HARBOURS = {
    "Kasimedu (Chennai)": (13.124, 80.296),
    "Cuddalore": (11.714, 79.776),
    "Nagapattinam": (10.763, 79.849),
    "Thondi (Palk Bay)": (9.742, 79.018),
    "Mandapam (North/South)": (9.280, 79.125),
    "Rameswaram": (9.288, 79.317),
    "Tuticorin (Thoothukudi)": (8.795, 78.158),
}

# Approximate India - Sri Lanka IMBL polyline [(lat, lon), ...]
# Used for maritime geofencing and drift boundary warnings
IMBL_COORDINATES = [
    (10.083, 80.050),  # Northern Palk Strait entry
    (9.950, 79.583),   # Palk Bay North
    (9.667, 79.378),   # Palk Bay Central
    (9.367, 79.378),   # North of Katchatheevu / Rameswaram
    (9.217, 79.317),   # Adam's Bridge / Dhanushkodi channel
    (9.100, 79.533),   # Gulf of Mannar North
    (8.883, 79.483),   # Gulf of Mannar Central
    (8.667, 79.300),   # Gulf of Mannar South
    (8.367, 79.067),   # Off Tuticorin deep water
]


def distance_to_imbl_km(lat: float, lon: float) -> float:
    """
    Compute approximate minimum distance (in km) from a boat's (lat, lon)
    to the nearest segment of the IMBL polyline.
    Positive = Indian side (west of IMBL); Negative = crossed east of IMBL.
    """
    # Convert degrees to local approximate km (1 deg lat ~ 111 km, 1 deg lon ~ 109 km at 10N)
    km_per_lat = 111.0
    km_per_lon = 111.0 * np.cos(np.radians(lat))

    px, py = lon * km_per_lon, lat * km_per_lat
    min_dist = float("inf")
    is_east_of_line = False

    for i in range(len(IMBL_COORDINATES) - 1):
        lat1, lon1 = IMBL_COORDINATES[i]
        lat2, lon2 = IMBL_COORDINATES[i + 1]

        ax, ay = lon1 * km_per_lon, lat1 * km_per_lat
        bx, by = lon2 * km_per_lon, lat2 * km_per_lat

        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        ab_len_sq = abx * abx + aby * aby

        t = np.clip((apx * abx + apy * aby) / max(ab_len_sq, 1e-9), 0.0, 1.0)
        closest_x = ax + t * abx
        closest_y = ay + t * aby

        dist = np.hypot(px - closest_x, py - closest_y)
        if dist < min_dist:
            min_dist = dist
            # Check if boat is east (Sri Lankan side) of the nearest boundary point
            is_east_of_line = px > closest_x

    return -min_dist if is_east_of_line else min_dist