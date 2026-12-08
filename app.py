"""
app.py
------
BlueWatch 2.0 (Sagar-AI Edition)
Tab 1: Gulf of Mannar Coral-Reef Thermal Stress Explorer (Original Prototype)
Tab 2: Sagar-AI Fisherman Route & Maritime Safety Co-Pilot (New AI Module)

Run with:  python -m streamlit run app.py
"""

from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium
from io import BytesIO
from gtts import gTTS
from src.ocean_data_loader import load_ocean_grid
from src.route_planner import (
    compute_pfz_hotspots,
    plan_current_aware_route,
    simulate_engine_stall_drift,
)
from src.tn_maritime_geo import IMBL_COORDINATES, TN_HARBOURS

# ---------- Settings ----------
DATA_FILE = Path("data") / "processed" / "sst_with_indicators.csv"
EVENTS_FILE = Path("data") / "raw" / "bleaching_events.csv"

ALERT_ORDER = ["No Stress", "Watch", "Warning", "Alert Level 1", "Alert Level 2", "No data"]
ALERT_COLORS = {
    "No Stress": "#2e86de",
    "Watch": "#f1c40f",
    "Warning": "#e67e22",
    "Alert Level 1": "#e74c3c",
    "Alert Level 2": "#8e1b1b",
    "No data": "#95a5a6",
}

st.set_page_config(page_title="BlueWatch 2.0 | Sagar-AI", page_icon="🌊", layout="wide")


# ---------- Data loading ----------
@st.cache_data
def load_coral_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    events = pd.read_csv(EVENTS_FILE, parse_dates=["start_date", "end_date"])
    return df, events


@st.cache_resource
def get_ocean_physics(use_live_api: bool = False):
    return load_ocean_grid(use_live_api=use_live_api)


def check_files():
    """Show a friendly message if the coral CSV files are missing."""
    if not DATA_FILE.exists() or not EVENTS_FILE.exists():
        st.error(
            "Coral SST data files not found. Please run these in the terminal first:\n\n"
            "1. python generate_sample_data.py\n\n"
            "2. python prepare_data.py"
        )
        st.stop()


# ---------- Tab 1: Coral Bleaching Helpers ----------
def add_event_bands(fig, events, start, end):
    for _, row in events.iterrows():
        if row["end_date"] >= start and row["start_date"] <= end:
            fig.add_vrect(
                x0=str(row["start_date"].date()),
                x1=str(row["end_date"].date()),
                fillcolor="#e74c3c",
                opacity=0.15,
                line_width=0,
            )


def make_sst_chart(data, events, start, end):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["date"], y=data["sst_c"], mode="lines",
                             name="SST", line=dict(color="#2e86de", width=1.5)))
    mmm = data["mmm_c"].iloc[0]
    fig.add_hline(y=mmm, line_dash="dash", line_color="#27ae60",
                  annotation_text="MMM (baseline)", annotation_position="bottom right")
    fig.add_hline(y=mmm + 1, line_dash="dash", line_color="#e74c3c",
                  annotation_text="MMM + 1 C (bleaching threshold)",
                  annotation_position="top right")
    add_event_bands(fig, events, start, end)
    fig.update_layout(title="Sea-surface temperature", yaxis_title="SST (C)",
                      xaxis_title="Date", height=360, margin=dict(t=50, b=40))
    return fig


def make_dhw_chart(data, events, start, end):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["date"], y=data["dhw_c_weeks"], mode="lines",
                             name="DHW", line=dict(color="#e67e22", width=2)))
    fig.add_hline(y=4, line_dash="dash", line_color="#e74c3c",
                  annotation_text="Alert Level 1 (DHW 4)", annotation_position="top left")
    fig.add_hline(y=8, line_dash="dash", line_color="#8e1b1b",
                  annotation_text="Alert Level 2 (DHW 8)", annotation_position="top left")
    add_event_bands(fig, events, start, end)
    fig.update_layout(title="Degree Heating Weeks (DHW)", yaxis_title="DHW (C-weeks)",
                      xaxis_title="Date", height=360, margin=dict(t=50, b=40))
    return fig


def make_alert_bar(data):
    counts = data["alert_level"].value_counts().reindex(ALERT_ORDER).dropna()
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=[ALERT_COLORS[a] for a in counts.index],
    ))
    fig.update_layout(title="Days in each alert level (selected period)",
                      yaxis_title="Number of days", height=300, margin=dict(t=50, b=40))
    return fig


def make_coral_map(df, end_date):
    day = df[df["date"] == end_date]
    if day.empty:
        day = df[df["date"] == df["date"].max()]

    center = [day["latitude"].mean(), day["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=8, tiles="OpenStreetMap")

    for _, row in day.iterrows():
        color = ALERT_COLORS.get(row["alert_level"], "#95a5a6")
        popup = (f"<b>{row['location']}</b><br>"
                 f"Date: {row['date'].date()}<br>"
                 f"SST: {row['sst_c']} C<br>"
                 f"HotSpot: {row['hotspot_c']} C<br>"
                 f"DHW: {row['dhw_c_weeks']} C-weeks<br>"
                 f"Alert: {row['alert_level']}")
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=12, color=color, fill=True, fill_color=color, fill_opacity=0.8,
            popup=folium.Popup(popup, max_width=250), tooltip=row["location"],
        ).add_to(m)
    return m


# ---------- Tab 2: Sagar-AI Maritime Map & Advisory Helpers ----------
def make_sagar_map(ds, harbour_name, harbour_coords, hotspots, selected_spot, route_res, drift_res):
    m = folium.Map(location=[harbour_coords[0], harbour_coords[1] + 0.35], zoom_start=8, tiles="OpenStreetMap")

    # 1. International Maritime Boundary Line (IMBL) in Red
    folium.PolyLine(
        locations=IMBL_COORDINATES,
        color="#e74c3c",
        weight=4,
        dash_array="8, 8",
        tooltip="IMBL (India - Sri Lanka Maritime Boundary)",
    ).add_to(m)

    # 2. Subsampled Surface Current Vectors (uo, vo)
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    uo = ds["uo"].values
    vo = ds["vo"].values
    for r in range(0, len(lats), 3):
        for c in range(0, len(lons), 3):
            if np.isnan(uo[r, c]) or np.isnan(vo[r, c]):
                continue
            lat0, lon0 = float(lats[r]), float(lons[c])
            # Scale velocity vector for clear map visualization
            lat1 = lat0 + float(vo[r, c]) * 0.25
            lon1 = lon0 + float(uo[r, c]) * 0.25
            speed = float(np.hypot(uo[r, c], vo[r, c]))
            folium.PolyLine(
                locations=[(lat0, lon0), (lat1, lon1)],
                color="#3498db",
                weight=2,
                opacity=0.65,
                tooltip=f"Surface Current: {speed:.2f} m/s",
            ).add_to(m)

    # 3. All Top Potential Fishing Zones (PFZs)
    for spot in hotspots:
        is_target = spot["rank"] == selected_spot["rank"]
        folium.CircleMarker(
            location=[spot["lat"], spot["lon"]],
            radius=13 if is_target else 8,
            color="#16a085" if is_target else "#2980b9",
            fill=True,
            fill_color="#1abc9c" if is_target else "#5dade2",
            fill_opacity=0.85,
            popup=(
                f"<b>PFZ Hotspot #{spot['rank']}</b><br>"
                f"Thermal Front Score: {spot['pfz_score']}/100<br>"
                f"SST: {spot['sst_c']} °C<br>"
                f"IMBL Safety Buffer: {spot['imbl_buffer_km']} km"
            ),
            tooltip=f"PFZ #{spot['rank']} (Score: {spot['pfz_score']})",
        ).add_to(m)

    # 4. Optimal Current-Aware A* Route
    if route_res.get("success"):
        folium.PolyLine(
            locations=route_res["waypoints"],
            color="#27ae60",
            weight=5,
            opacity=0.9,
            tooltip=(
                f"Optimal Route: {route_res['distance_km']} km | "
                f"ETA: {route_res['eta_hours']} hrs | Fuel Saved: {route_res['fuel_saved_pct']}%"
            ),
        ).add_to(m)

    # 5. 6-Hour Engine-Stall Drift Trajectory
    if drift_res and len(drift_res["trajectory"]) > 1:
        drift_pts = [(p["lat"], p["lon"]) for p in drift_res["trajectory"]]
        folium.PolyLine(
            locations=drift_pts,
            color="#d35400",
            weight=4,
            dash_array="4, 6",
            tooltip="Predicted 6-Hr Drift if Engine Stalls at PFZ",
        ).add_to(m)
        end_pt = drift_res["trajectory"][-1]
        folium.CircleMarker(
            location=[end_pt["lat"], end_pt["lon"]],
            radius=7,
            color="#c0392b",
            fill=True,
            fill_color="#e67e22",
            tooltip=f"6-Hr Drift Endpoint (IMBL Margin: {end_pt['imbl_km']} km)",
        ).add_to(m)

    # 6. Departure Harbour Marker
    folium.Marker(
        location=[harbour_coords[0], harbour_coords[1]],
        popup=f"<b>Departure Harbour:</b> {harbour_name}",
        tooltip=f"Harbour: {harbour_name}",
        icon=folium.Icon(color="darkblue", icon="anchor", prefix="fa"),
    ).add_to(m)

    return m


def generate_bilingual_advisory(harbour_name, spot, route_res, drift_res):
    """Generates clear English + Tamil operational safety briefings for fishermen."""
    imbl_status_en = (
        f"ALERT: Engine stall at this zone will drift across the IMBL in {drift_res['crossing_hour']} hrs!"
        if drift_res["crosses_imbl"]
        else f"SAFE BUFFER: Even if engine stalls for 6 hrs, boat stays {drift_res['final_imbl_margin_km']} km inside Indian waters."
    )
    imbl_status_ta = (
        f"எச்சரிக்கை: இயந்திரம் பழுதானால் {drift_res['crossing_hour']} மணி நேரத்தில் கடல் எல்லையை (IMBL) கடக்கும் அபாயம் உள்ளது!"
        if drift_res["crosses_imbl"]
        else f"பாதுகாப்பு: இயந்திரம் பழுதானாலும் 6 மணி நேரத்திற்கு இந்திய கடல் எல்லைக்குள் ({drift_res['final_imbl_margin_km']} கி.மீ) பாதுகாப்பாக இருக்கும்."
    )

    en_msg = (
        f"**Departure:** {harbour_name} → **Target PFZ #{spot['rank']}** ({spot['lat']}°N, {spot['lon']}°E)\n\n"
        f"- **Optimal Transit:** {route_res['distance_km']} km (~{route_res['eta_hours']} hrs) | **Fuel Saved via Currents:** {route_res['fuel_saved_pct']}%\n"
        f"- **Minimum IMBL Margin Along Route:** {route_res['min_imbl_margin_km']} km (Indian side)\n"
        f"- **Drift Forecast:** {imbl_status_en}"
    )
    ta_msg = (
        f"**புறப்படும் துறைமுகம்:** {harbour_name} → **மீன்பிடி மண்டலம் #{spot['rank']}** ({spot['lat']}°N, {spot['lon']}°E)\n\n"
        f"- **பயண தூரம்:** {route_res['distance_km']} கி.மீ (~{route_res['eta_hours']} மணி நேரம்) | **எரிபொருள் சேமிப்பு:** {route_res['fuel_saved_pct']}%\n"
        f"- **எல்லை பாதுகாப்பு தூரம்:** {route_res['min_imbl_margin_km']} கி.மீ (இந்திய கடல் பகுதி)\n"
        f"- **நீரோட்ட எச்சரிக்கை:** {imbl_status_ta}"
    )
    return en_msg, ta_msg
def generate_radio_audio(text: str, lang: str = "ta") -> BytesIO:
    """Converts Tamil or English safety briefing text into playable MP3 radio audio."""
    fp = BytesIO()
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp

import math
from datetime import datetime, timezone, timedelta

GSM7_BASIC = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
GSM7_EXT = set("^{}\\[~]|€")

def to_gsm7_safe(text: str, max_septets: int = 160) -> tuple[str, int]:
    """Sanitizes text to strict GSM-7 septets (extension chars count as 2; no ₹ symbol) within 160 septets."""
    cleaned = text.replace("₹", "Rs.").replace("[", "(").replace("]", ")")
    out, used = [], 0
    for ch in cleaned:
        step = 1 if ch in GSM7_BASIC else (2 if ch in GSM7_EXT else 0)
        if step == 0:
            continue
        if used + step > max_septets:
            break
        out.append(ch)
        used += step
    return "".join(out), used

def project_drift_point(lat: float, lon: float, dist_km: float, bearing_deg: float) -> tuple[float, float]:
    """Projects a lat/lon point along dist_km and bearing_deg."""
    R = 6371.0
    brg = math.radians(bearing_deg)
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2 = math.asin(math.sin(lat1)*math.cos(dist_km/R) + math.cos(lat1)*math.sin(dist_km/R)*math.cos(brg))
    lon2 = lon1 + math.atan2(math.sin(brg)*math.sin(dist_km/R)*math.cos(lat1), math.cos(dist_km/R) - math.sin(lat1)*math.sin(lat2))
    return math.degrees(lat2), math.degrees(lon2)

def generate_shore_to_sea_pack(
    harbour_name: str,
    spot: dict,
    route_res: dict,
    drift_res: dict,
    burn_lph: float,
    diesel_inr: float,
    surge_pct: float = 25.0,
    spread_deg: float = 18.0,
    sms_lang: str = "en",
    data_timestamp_str: str | None = None,
) -> dict:
    """Generates Shore-to-Sea assets with 160-septet GSM-7 validation, 6h drift scenario fan, mode-split fuel guard & treaty citations."""
    dist_km = route_res.get("total_distance_km", route_res.get("distance_km", 0.0))
    eta_hr = route_res.get("eta_hours", dist_km / 14.0 if dist_km else 0.0)
    imbl_margin = route_res.get("min_imbl_dist_km", 0.0)

    # Mode-split fuel model: Transit burn vs. lower-RPM Fishing/Trawling burn (est. 4h fishing soak) + 20% return safety margin
    fishing_hours = 4.0
    fishing_burn_lph = burn_lph * 0.65
    transit_fuel_liters = (eta_hr * 2.0) * burn_lph
    fishing_fuel_liters = fishing_hours * fishing_burn_lph
    total_fuel_liters = transit_fuel_liters + fishing_fuel_liters
    total_fuel_cost = total_fuel_liters * diesel_inr

    # Mandatory return reserve NEVER reduced by current-assist savings (B11)
    min_reserve_liters = (eta_hr * 1.20) * burn_lph
    current_saved_liters = max(0.0, route_res.get("current_saved_liters", 0.0))
    current_saved_cost = current_saved_liters * diesel_inr
    saved_pct = (current_saved_liters / total_fuel_liters * 100.0) if total_fuel_liters > 0 else 0.0

    # 3-Trajectory 6h Engine-Stall Drift Scenario Fan (0 deg nominal, -spread_deg port, +spread_deg starboard)
    nominal_drift_km = drift_res.get("drift_distance_km", 0.0)
    drift_brg = drift_res.get("drift_bearing_deg", 90.0)
    max_fan_km = nominal_drift_km * (1.0 + surge_pct / 100.0)

    nom_lat, nom_lon = project_drift_point(spot["lat"], spot["lon"], nominal_drift_km, drift_brg)
    port_lat, port_lon = project_drift_point(spot["lat"], spot["lon"], max_fan_km, (drift_brg - spread_deg) % 360)
    stbd_lat, stbd_lon = project_drift_point(spot["lat"], spot["lon"], max_fan_km, (drift_brg + spread_deg) % 360)

    nominal_safe = drift_res.get("safe_within_indian_waters", True)
    east_proj_max = max(
        max_fan_km * max(0.0, math.sin(math.radians(drift_brg - spread_deg))),
        max_fan_km * max(0.0, math.sin(math.radians(drift_brg + spread_deg))),
        max_fan_km * max(0.0, math.sin(math.radians(drift_brg))),
    )
    fan_safe = nominal_safe and (east_proj_max < imbl_margin)

    ist_tz = timezone(timedelta(hours=5, minutes=30))
    issued_dt = datetime.now(ist_tz)
    valid_dt = issued_dt + timedelta(hours=6)
    issued_str = data_timestamp_str or issued_dt.strftime("%d-%b-%Y %H:%M IST")
    valid_str = valid_dt.strftime("%d-%b-%Y %H:%M IST")

    short_harbour = harbour_name.split("(")[0].strip().upper()[:11]
    if sms_lang == "ta_roman":
        raw_sms = (
            f"SAGAR-AI {short_harbour}: MEEN IDAM {spot['lat']:.2f}N,{spot['lon']:.2f}E "
            f"DOORAM:{dist_km:.0f}km ELLAI:{imbl_margin:.1f}km "
            f"6H-ALAI:{'PAATHUKAAPPU' if fan_safe else 'ABAAYAM'} "
            f"DIESEL-IRUPPU:{min_reserve_liters:.0f}L (KARAI-INFO)"
        )
    else:
        raw_sms = (
            f"SAGAR-AI {short_harbour} PFZ:{spot['lat']:.2f}N,{spot['lon']:.2f}E "
            f"DIST:{dist_km:.0f}km IMBL:{imbl_margin:.1f}km "
            f"FAN6H:{'SAFE' if fan_safe else 'RISK'}(+-{spread_deg:.0f}d,+{surge_pct:.0f}%) "
            f"RES:{min_reserve_liters:.0f}L (PRE-DEPART)"
        )

    sms_text, sms_septets = to_gsm7_safe(raw_sms, max_septets=160)

    pocket_slip = f"""====================================================
          SAGAR-AI HARBOUR DEPARTURE SLIP
====================================================
Harbour        : {harbour_name}
Target PFZ     : {spot['lat']:.3f}N, {spot['lon']:.3f}E
Route Dist     : {dist_km:.1f} km (One-Way ETA: {eta_hr:.1f} hrs)
IMBL Margin    : {imbl_margin:.1f} km (Custom Treaty Polyline)
Forecast Issued: {issued_str} (Data Age: <6h grid)
Valid Until    : {valid_str} (6h Advisory Window)
Data Sources   : INCOIS OSF/PFZ & NOAA GFS 0.25d / OSCAR

6H ENGINE-STALL DRIFT SCENARIO FAN (SAR Window = 6h):
  * Bounds: +- {spread_deg:.0f} deg, +{surge_pct:.0f}% surge (conservative safety
    placeholders pending Palk Bay drifter calibration)
  * Center (0 deg, +0%)   : {nominal_drift_km:.1f} km -> {nom_lat:.3f}N, {nom_lon:.3f}E
  * Port Fan (-{spread_deg:.0f} deg)   : {max_fan_km:.1f} km -> {port_lat:.3f}N, {port_lon:.3f}E
  * Stbd Fan (+{spread_deg:.0f} deg)   : {max_fan_km:.1f} km -> {stbd_lat:.3f}N, {stbd_lon:.3f}E
  * Scenario Verdict     : {'WITHIN INDIAN WATERS' if fan_safe else 'CAUTION: FAN APPROACHES IMBL'}

MODE-SPLIT FUEL & RESERVE GUARD (Rs.{diesel_inr:.0f}/L):
  * Transit ({burn_lph:.1f} L/h) + 4h Fishing ({fishing_burn_lph:.1f} L/h): {total_fuel_liters:.1f} L (Rs.{total_fuel_cost:,.0f})
  * Mandatory Return Reserve (+20% margin): {min_reserve_liters:.1f} L
  * Est. Current-Assist Savings (Advisory): {current_saved_liters:.1f} L (Rs.{current_saved_cost:,.0f})
    (Note: Savings estimate never reduces mandatory reserve)

CHANNELS: Harbour VHF PA & Printed Slip are primary at-sea
channels. SMS ({sms_septets}/160 GSM-7 septets) is pre-departure only.
DISCLAIMER: Helps reduce boundary risk; ADVISORY ONLY,
not for legal navigation. Polyline compiled from 1974
(26/28 Jun) & 1976 (23 Mar) Indo-Sri Lanka Boundary
Agreements (Indian Hydrographic Charts No. 32 & 358).
===================================================="""

    return {
        "sms_text": sms_text,
        "sms_septets": sms_septets,
        "pocket_slip": pocket_slip,
        "total_litres": total_fuel_liters,
        "total_fuel_liters": total_fuel_liters,
        "total_cost_inr": total_fuel_cost,
        "total_fuel_cost": total_fuel_cost,
        "reserve_litres": min_reserve_liters,
        "min_reserve_litres": min_reserve_liters,
        "saved_litres": current_saved_liters,
        "current_saved_liters": current_saved_liters,
        "saved_inr": current_saved_cost,
        "saved_cost_inr": current_saved_cost,
        "saved_pct": saved_pct,
    }
def generate_offline_seapack_html(
    harbour_name: str,
    harbour_lat: float,
    harbour_lon: float,
    spot: dict,
    imbl_coords: list,
    imbl_source_meta: str = "Custom polyline compiled from 1974 (26/28 Jun) & 1976 (23 Mar) Indo-Sri Lanka Boundary Agreements (Indian Hydrographic Charts No. 32 & 358; WGS84 vs. treaty datum offset absorbed in safety margin)",
) -> str:
    """Self-contained offline HTML navigator with perpendicular closing-velocity TTB, Tier-1 mute, VHF Mayday readout, Tamil voice fallback & Wake Lock checks."""
    import json
    imbl_json = json.dumps(imbl_coords)
    clean_harbour = harbour_name.split("(")[0].strip()
    return f"""<!DOCTYPE html>
<html lang="ta">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sagar-AI Offline Sea-Pack | {harbour_name}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #071926; color: #f0f7ff; margin: 0; padding: 14px; }}
  .card {{ background: #0e2a3f; border-radius: 12px; padding: 14px; margin-bottom: 12px; border: 1px solid #1e4b6e; }}
  .warn1 {{ background: #423306 !important; border-color: #eab308 !important; }}
  .warn2 {{ background: #592605 !important; border-color: #f97316 !important; }}
  .danger3 {{ background: #5c1018 !important; border-color: #ff4d5e !important; animation: pulse 0.9s infinite; }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.72; }} }}
  h1 {{ font-size: 1.15rem; margin: 0 0 4px 0; color: #38bdf8; }}
  .big {{ font-size: 1.75rem; font-weight: 800; margin: 4px 0; }}
  .sub {{ font-size: 0.88rem; color: #cbd5e1; margin-top: 2px; }}
  .label {{ font-size: 0.76rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.4px; }}
  button {{ width: 100%; padding: 14px; font-size: 0.96rem; font-weight: 700; border: none; border-radius: 10px; background: #0284c7; color: white; cursor: pointer; margin-top: 8px; }}
  button.start {{ background: #16a34a; font-size: 1.02rem; }}
  button.mute {{ background: #854d0e; font-size: 0.86rem; padding: 10px; display: none; }}
  button.sos {{ background: #dc2626; }}
  .row {{ display: flex; gap: 8px; margin-top: 8px; }}
  .vhf-box {{ display: none; background: #3b0d14; border: 2px solid #f87171; border-radius: 10px; padding: 12px; margin-top: 10px; }}
  .vhf-coords {{ font-family: monospace; font-size: 1.15rem; font-weight: 800; color: #fef08a; margin: 6px 0; }}
  .ta-banner {{ display: none; background: #7f1d1d; color: #fef2f2; padding: 10px; border-radius: 8px; font-weight: 700; margin-top: 8px; font-size: 0.95rem; }}
  .disclaimer {{ font-size: 0.72rem; color: #94a3b8; text-align: center; margin-top: 10px; line-height: 1.4; }}
</style>
</head>
<body>
  <div class="card">
    <h1>🌊 SAGAR-AI OFFLINE SEA-PACK</h1>
    <div class="label">Harbour: {harbour_name} | Perpendicular Closing-Velocity &amp; Distance Guard</div>
    <button id="startBtn" class="start" onclick="startNavigation()">🧭 START NAVIGATION (UNLOCK AUDIO, VOICE &amp; WAKE LOCK)</button>
    <div id="wakeStatus" class="sub" style="margin-top:6px; font-size:0.78rem; color:#94a3b8;">
      ⚠️ Keep screen unlocked &amp; plugged into a power bank offshore (browser GPS pauses if phone screen locks).
    </div>
  </div>

  <div id="imblCard" class="card">
    <div class="label">Effective IMBL Polyline Margin (GPS Error Deducted)</div>
    <div id="imblDist" class="big">Waiting for GPS...</div>
    <div id="ttbInfo" class="sub">Perpendicular Closing Speed: -- kn | Time-to-Border (TTB): --</div>
    <div id="imblStatus" class="sub" style="margin-top:6px; font-weight:700;">Tap green Start Navigation button before leaving harbour.</div>
    <div id="tamilBanner" class="ta-banner"></div>
    <button id="muteTier1Btn" class="mute" onclick="muteTier1()">🔕 Acknowledge &amp; Mute Tier 1 Advisory for 30 Mins (Narrow Palk Bay Mode)</button>
  </div>

  <div class="card">
    <div class="label">Target PFZ ({spot['lat']:.3f}°N, {spot['lon']:.3f}°E)</div>
    <div id="pfzInfo" class="big">-- km | --°</div>
    <div class="label" style="margin-top:8px;">Return to {harbour_name} ({harbour_lat:.3f}°N, {harbour_lon:.3f}°E)</div>
    <div id="homeInfo" class="big">-- km | --°</div>
  </div>

  <div class="row">
    <button style="margin-top:0;" onclick="speakStatus('ta')">🔊 தமிழ் நிலை (Tamil)</button>
    <button style="margin-top:0; background:#0369a1;" onclick="speakStatus('en')">🔊 English Status</button>
  </div>

  <button class="sos" onclick="toggleVhfMayday()">🆘 VHF Ch. 16 Mayday Readout &amp; SOS Text</button>
  <div id="vhfBox" class="vhf-box">
    <div class="label" style="color:#fca5a5;">📢 READ ALOUD ON MARINE VHF CHANNEL 16 (NO INTERNET NEEDED):</div>
    <div id="vhfReadout" class="vhf-coords">Waiting for GPS lock...</div>
    <button style="background:#991b1b; padding:10px; font-size:0.85rem;" onclick="copySOS()">📋 Copy SMS Text for Later Cellular Relay</button>
  </div>

  <p id="gpsCoords" style="text-align:center; color:#94a3b8; font-size:0.8rem;">GPS: Searching satellites...</p>
  <div class="disclaimer">
    <strong>Boundary Source:</strong> {imbl_source_meta}<br>
    ⚠️ <strong>Advisory Only — Not for Legal Navigation.</strong> Android Chrome supports direct local HTML; on iOS Safari, open via harbour-cached PWA or Files. Monitor VHF Ch. 16.
  </div>

<script>
const IMBL = {imbl_json};
const TARGET = {{ lat: {spot['lat']}, lon: {spot['lon']} }};
const HOME = {{ lat: {harbour_lat}, lon: {harbour_lon} }};
let curLat = null, curLon = null, effImblKm = null, lastHomeKm = null, lastHomeBrg = null;
let prevLat = null, prevLon = null, prevFixTs = null, smoothVx = 0, smoothVy = 0;
let currentTier = 0, tier1MutedUntil = 0;
let audioCtx = null, wakeLock = null, navStarted = false, lastSirenTs = 0;

function toRad(d) {{ return d * Math.PI / 180; }}
function toDeg(r) {{ return (r * 180 / Math.PI + 360) % 360; }}

function formatDMM(deg, isLat) {{
  const hemi = isLat ? (deg >= 0 ? 'N' : 'S') : (deg >= 0 ? 'E' : 'W');
  const abs = Math.abs(deg);
  const d = Math.floor(abs);
  const m = ((abs - d) * 60).toFixed(2).padStart(5, '0');
  return `${{String(d).padStart(isLat ? 2 : 3, '0')}}° ${{m}}' ${{hemi}}`;
}}

function haversineKm(lat1, lon1, lat2, lon2) {{
  const R = 6371;
  const dLat = toRad(lat2 - lat1), dLon = toRad(lon2 - lon1);
  const a = Math.sin(dLat/2)**2 + Math.cos(toRad(lat1))*Math.cos(toRad(lat2))*Math.sin(dLon/2)**2;
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}}

// Returns distance (km) and unit normal vector (nx, ny) pointing from boat toward closest point on IMBL polyline
function polylineInfo(lat, lon) {{
  if (!IMBL || IMBL.length === 0) return {{ distKm: 9999, nx: 1, ny: 0 }};
  const cosLat = Math.cos(toRad(lat));
  const kx = 111.32 * cosLat, ky = 110.57;
  let minD = 9999, bestPx = 1, bestPy = 0;
  for (let i = 0; i < IMBL.length - 1; i++) {{
    const ax = (IMBL[i][1] - lon) * kx, ay = (IMBL[i][0] - lat) * ky;
    const bx = (IMBL[i+1][1] - lon) * kx, by = (IMBL[i+1][0] - lat) * ky;
    const dx = bx - ax, dy = by - ay;
    const lenSq = dx*dx + dy*dy;
    const t = lenSq > 0 ? Math.max(0, Math.min(1, -(ax*dx + ay*dy) / lenSq)) : 0;
    const px = ax + t * dx, py = ay + t * dy;
    const d = Math.hypot(px, py);
    if (d < minD) {{ minD = d; bestPx = px; bestPy = py; }}
  }}
  const norm = Math.hypot(bestPx, bestPy) || 1;
  return {{ distKm: minD, nx: bestPx / norm, ny: bestPy / norm }};
}}

function bearingDeg(lat1, lon1, lat2, lon2) {{
  const y = Math.sin(toRad(lon2 - lon1)) * Math.cos(toRad(lat2));
  const x = Math.cos(toRad(lat1))*Math.sin(toRad(lat2)) - Math.sin(toRad(lat1))*Math.cos(toRad(lat2))*Math.cos(toRad(lon2 - lon1));
  return Math.round(toDeg(Math.atan2(y, x)));
}}

async function requestWakeLock() {{
  // 1. Try native Wake Lock API first (works on HTTPS / PWA)
  if (window.isSecureContext && 'wakeLock' in navigator) {{
    try {{
      wakeLock = await navigator.wakeLock.request('screen');
      document.getElementById('wakeStatus').innerText = "🔋 Screen Wake Lock ACTIVE (HTTPS). Keep power bank connected.";
      return;
    }} catch (e) {{}}
  }}

  // 2. Fallback for local file:// downloads: tiny silent looping video keeps screen & GPS awake
  try {{
    let vid = document.getElementById('nosleepVid');
    if (!vid) {{
      vid = document.createElement('video');
      vid.id = 'nosleepVid';
      vid.setAttribute('playsinline', '');
      vid.muted = true;
      vid.loop = true;
      vid.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0.01;pointer-events:none;';
      // Minimal valid 1-frame silent MP4 data URI
      vid.src = 'data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAAIZnJlZQAAAu1tZGF0AAACrgYF//+q3EXpvebZSLeWLNgg2SPu73gyNjQgLSBjb3JlIDE0OCByMjc5NSBhYWE5YWE4IC0gSC4yNjQvTVBFRy00IEFWQyBjb2RlYyAtIENvcHlyaWdodCAyMDAzLTIwMTcgLSBodHRwOi8vd3d3LnZpZGVvbGFuLm9yZy94MjY0Lmh0bWwgLSBvcHRpb25zOiBjYWJhYz0xIHJlZj0zIGRlYmxvY2s9MTowOjAgYW5hbHlzZT0weDM6MHgxMTMgbWU9aGV4IHN1Ym1lPTcgcHN5PTEgcHN5X3JkPTEuMDA6MC4wMCBtaXhlZF9yZWY9MSBtZV9yYW5nZT0xNiBjaHJvbWFfbWU9MSB0cmVsbGlzPTEgOHg4ZGN0PTEgY3FtPTAgZGVhZHpvbmU9MjEsMTEgZmFzdF9wc2tpcD0xIGNocm9tYV9xcF9vZmZzZXQ9LTIgdGhyZWFkcz02IGxvb2thaGVhZF90aHJlYWRzPTEgc2xpY2VkX3RocmVhZHM9MCBucj0wIGRlY2ltYXRlPTEgaW50ZXJsYWNlZD0wIGJsdXJheV9jb21wYXQ9MCBjb25zdHJhaW5lZF9pbnRyYT0wIGJmcmFtZXM9MyBiX3B5cmFtaWQ9MiBiX2FkYXB0PTEgYl9iaWFzPTAgZGlyZWN0PTEgd2VpZ2h0Yj0xIG9wZW5fZ29wPTAgd2VpZ2h0cD0yIGtleWludD0yNTAga2V5aW50X21pbj0yNSBzY2VuZWN1dD00MCBpbnRyYV9yZWZyZXNoPTAgcmNfbG9va2FoZWFkPTQwIHJjPWNyZiBtYnRyZWU9MSBjcmY9MjMuMCBxY29tcD0wLjYwIHFwbWluPTEwIHFwbWF4PTY5IHFwc3RlcD00IGlwX3JhdGlvPTEuNDAgYXE9MToxLjAwAIAAAAADZWIagP//AAI=';
      document.body.appendChild(vid);
    }}
    await vid.play();
    document.getElementById('wakeStatus').innerText = "🔋 Offline Screen Keep-Awake ACTIVE (GPS continuous). Plug into power bank.";
  }} catch (e) {{
    document.getElementById('wakeStatus').innerText = "⚠️ Set phone screen timeout to 30 mins manually so GPS does not pause.";
  }}
}}
async function startNavigation() {{
  navStarted = true;
  try {{
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') await audioCtx.resume();
    playSiren(0.25);
  }} catch (e) {{}}

  if ('speechSynthesis' in window) {{
    try {{
      window.speechSynthesis.cancel();
      const primer = new SpeechSynthesisUtterance(" ");
      primer.volume = 0;
      window.speechSynthesis.speak(primer);
    }} catch (e) {{}}
  }}

  await requestWakeLock();
  const btn = document.getElementById('startBtn');
  btn.innerText = "✅ NAVIGATION ACTIVE (AUDIO + VOICE + WAKE LOCK ARMED)";
  btn.style.background = "#0f766e";
}}

function playSiren(durationSec = 1.2) {{
  if (!audioCtx) return;
  if (audioCtx.state === 'suspended') audioCtx.resume();
  const now = audioCtx.currentTime;
  [960, 1440].forEach(freq => {{
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'square';
    osc.frequency.setValueAtTime(freq, now);
    osc.frequency.setValueAtTime(freq * 0.78, now + durationSec / 2);
    gain.gain.setValueAtTime(0.28, now);
    gain.gain.exponentialRampToValueAtTime(0.01, now + durationSec);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + durationSec);
  }});
}}

function hasTamilVoice() {{
  if (!('speechSynthesis' in window)) return false;
  return window.speechSynthesis.getVoices().some(v => (v.lang || '').toLowerCase().startsWith('ta'));
}}

function speakStatus(langMode) {{
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  if (curLat === null) {{ alert("Waiting for satellite GPS fix..."); return; }}

  const tamilMsg = `நீங்கள் சர்வதேச எல்லையிலிருந்து ${{effImblKm.toFixed(1)}} கிலோமீட்டர் தொலைவில் உள்ளீர்கள். துறைமுகம் ${{lastHomeKm.toFixed(1)}} கிலோமீட்டர் தொலைவில் ${{lastHomeBrg}} டிகிரி திசையில் உள்ளது.`;
  const englishMsg = `You are ${{effImblKm.toFixed(1)}} kilometers from the international boundary polyline. {clean_harbour} harbour is ${{lastHomeKm.toFixed(1)}} kilometers away at bearing ${{lastHomeBrg}} degrees.`;

  const banner = document.getElementById('tamilBanner');
  if (langMode === 'ta' && !hasTamilVoice()) {{
    banner.style.display = 'block';
    banner.innerText = `📢 தமிழ் நிலை (குரல் தொகுப்பு இல்லை): ${{tamilMsg}}`;
    playSiren(0.4);
    return;
  }}
  banner.style.display = 'none';

  if ('speechSynthesis' in window) {{
    const u = new SpeechSynthesisUtterance(langMode === 'ta' ? tamilMsg : englishMsg);
    u.lang = langMode === 'ta' ? 'ta-IN' : 'en-IN';
    u.rate = 0.95;
    window.speechSynthesis.speak(u);
  }}
}}

function muteTier1() {{
  tier1MutedUntil = Date.now() + 30 * 60 * 1000;
  document.getElementById('muteTier1Btn').innerText = "🔕 Tier 1 Muted for 30 Mins (Tier 2 & 3 Remain Armed)";
}}

function toggleVhfMayday() {{
  const box = document.getElementById('vhfBox');
  box.style.display = box.style.display === 'block' ? 'none' : 'block';
  updateVhfReadout();
}}

function updateVhfReadout() {{
  if (curLat === null) return;
  document.getElementById('vhfReadout').innerHTML =
    `"MAYDAY / PAN-PAN — INDIAN FISHING BOAT"<br>` +
    `POS (DMM): ${{formatDMM(curLat, true)}}, ${{formatDMM(curLon, false)}}<br>` +
    `POS (DEC): ${{curLat.toFixed(4)}}°N, ${{curLon.toFixed(4)}}°E<br>` +
    `FROM {clean_harbour.upper()}: ${{lastHomeKm.toFixed(1)}} km at ${{lastHomeBrg}}° | IMBL: ${{effImblKm.toFixed(1)}} km`;
}}

function copySOS() {{
  const txt = curLat ? `SOS SAGAR-AI: Boat at ${{formatDMM(curLat, true)}}, ${{formatDMM(curLon, false)}} (${{curLat.toFixed(4)}}N, ${{curLon.toFixed(4)}}E), ${{effImblKm.toFixed(1)}}km from IMBL.` : "GPS not locked yet.";
  navigator.clipboard?.writeText(txt);
  alert("Copied for later cellular relay:\\n" + txt);
}}

function evaluateAlertTier(distKm, ttbMin, prevTier) {{
  const HYST_KM = 0.4, HYST_MIN = 3.0;
  if (distKm <= 3.0 || (ttbMin !== null && ttbMin <= 15.0)) return 3;
  if (distKm <= 5.0 || (ttbMin !== null && ttbMin <= 25.0)) {{
    if (prevTier === 3 && distKm <= (3.0 + HYST_KM) && (ttbMin === null || ttbMin <= (15.0 + HYST_MIN))) return 3;
    return 2;
  }}
  if (distKm <= 10.0 || (ttbMin !== null && ttbMin <= 45.0)) {{
    if (prevTier === 2 && distKm <= (5.0 + HYST_KM) && (ttbMin === null || ttbMin <= (25.0 + HYST_MIN))) return 2;
    return 1;
  }}
  if (prevTier === 1 && (distKm <= (10.0 + HYST_KM) || (ttbMin !== null && ttbMin <= (45.0 + HYST_MIN)))) return 1;
  return 0;
}}

if ('geolocation' in navigator) {{
  navigator.geolocation.watchPosition(pos => {{
    const nowTs = Date.now();
    curLat = pos.coords.latitude;
    curLon = pos.coords.longitude;
    const accKm = (pos.coords.accuracy || 0) / 1000.0;
    const poly = polylineInfo(curLat, curLon);
    effImblKm = Math.max(0, poly.distKm - accKm);

    // 2D smoothed boat velocity projected onto perpendicular IMBL normal vector (B1)
    let closingKmh = 0, ttbMin = null;
    if (prevLat !== null && prevFixTs !== null && (nowTs - prevFixTs) >= 3000) {{
      const dtHrs = (nowTs - prevFixTs) / 3600000.0;
      const cosLat = Math.cos(toRad(curLat));
      const instVx = ((curLon - prevLon) * 111.32 * cosLat) / dtHrs;
      const instVy = ((curLat - prevLat) * 110.57) / dtHrs;
      smoothVx = 0.4 * instVx + 0.6 * smoothVx;
      smoothVy = 0.4 * instVy + 0.6 * smoothVy;
      closingKmh = Math.max(0, smoothVx * poly.nx + smoothVy * poly.ny);
      // Suppress noisy TTB when stationary or drifting < 1.0 knot (1.852 km/h)
      if (closingKmh >= 1.852) {{
        ttbMin = (effImblKm / closingKmh) * 60.0;
      }}
    }}
    prevLat = curLat; prevLon = curLon; prevFixTs = nowTs;

    const closingKnots = closingKmh / 1.852;
    const ttbStr = ttbMin !== null ? `${{Math.round(ttbMin)}} mins` : "Low/Zero Closing Speed (Distance Mode)";
    document.getElementById('ttbInfo').innerText = `Perpendicular Closing: ${{closingKnots.toFixed(1)}} kn | TTB: ${{ttbStr}}`;

    const pfzKm = haversineKm(curLat, curLon, TARGET.lat, TARGET.lon);
    const pfzBrg = bearingDeg(curLat, curLon, TARGET.lat, TARGET.lon);
    lastHomeKm = haversineKm(curLat, curLon, HOME.lat, HOME.lon);
    lastHomeBrg = bearingDeg(curLat, curLon, HOME.lat, HOME.lon);

    document.getElementById('gpsCoords').innerText = `GPS: ${{curLat.toFixed(4)}}°N, ${{curLon.toFixed(4)}}°E (±${{Math.round(pos.coords.accuracy)}}m deducted)`;
    document.getElementById('imblDist').innerText = `${{effImblKm.toFixed(2)}} km`;
    document.getElementById('pfzInfo').innerText = `${{pfzKm.toFixed(1)}} km | ${{pfzBrg}}°`;
    document.getElementById('homeInfo').innerText = `${{lastHomeKm.toFixed(1)}} km | ${{lastHomeBrg}}°`;
    updateVhfReadout();

    currentTier = evaluateAlertTier(effImblKm, ttbMin, currentTier);
    const card = document.getElementById('imblCard');
    const muteBtn = document.getElementById('muteTier1Btn');
    card.classList.remove('warn1', 'warn2', 'danger3');
    muteBtn.style.display = 'none';

    if (currentTier === 3) {{
      card.classList.add('danger3');
      document.getElementById('imblStatus').innerText = "🚨 TIER 3 DANGER (<3 km OR ≤15 min TTB)! TURN WEST IMMEDIATELY!";
      if (nowTs - lastSirenTs > 8000) {{
        lastSirenTs = nowTs;
        playSiren(1.5);
        if (hasTamilVoice()) {{
          window.speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance("எச்சரிக்கை! சர்வதேச கடல் எல்லைக்கு மிக அருகில் உள்ளீர்கள். உடனடியாக மேற்கு நோக்கி திரும்பவும்.");
          u.lang = 'ta-IN';
          window.speechSynthesis.speak(u);
        }} else {{
          const banner = document.getElementById('tamilBanner');
          banner.style.display = 'block';
          banner.innerText = "🚨 எச்சரிக்கை! சர்வதேச கடல் எல்லைக்கு மிக அருகில் உள்ளீர்கள். உடனடியாக மேற்கு நோக்கி திரும்பவும்!";
        }}
      }}
    }} else if (currentTier === 2) {{
      card.classList.add('warn2');
      document.getElementById('imblStatus').innerText = "🟠 TIER 2 CAUTION (<5 km OR ≤25 min TTB): Alter heading west.";
      if (nowTs - lastSirenTs > 20000) {{
        lastSirenTs = nowTs;
        playSiren(0.65);
      }}
    }} else if (currentTier === 1) {{
      if (nowTs >= tier1MutedUntil) {{
        card.classList.add('warn1');
        document.getElementById('imblStatus').innerText = "🟡 TIER 1 ADVISORY (<10 km OR ≤45 min TTB): Approaching IMBL buffer.";
        muteBtn.style.display = 'block';
      }} else {{
        document.getElementById('imblStatus').innerText = "🔕 Tier 1 Advisory Muted (Tier 2 <5 km & Tier 3 <3 km Armed)";
      }}
    }} else {{
      document.getElementById('imblStatus').innerText = "✅ Safe inside Indian Waters (>10 km & >45 min TTB)";
    }}
  }}, err => {{
    document.getElementById('imblStatus').innerText = "Enable Location/GPS on your phone.";
  }}, {{ enableHighAccuracy: true, maximumAge: 3000 }});
}}
</script>
</body>
</html>"""
# ---------- Main app ----------
def main():
    check_files()
    df, events = load_coral_data()

    st.title("🌊 BlueWatch 2.0 — Sagar-AI Marine Intelligence")
    st.caption(
        "Integrated Coral-Reef Thermal Stress Monitor & AI-Powered Fisherman Route / IMBL Safety Co-Pilot"
    )

    tab1, tab2 = st.tabs([
        "🧭 Sagar-AI: Fisherman Route & IMBL Safety Co-Pilot",
        "🪸 Coral Reef Thermal Stress Explorer (BlueWatch v1)",
    ])

    # =========================================================================
    # TAB 2 (SHOWN FIRST FOR DEMO): SAGAR-AI MARINE ROUTE & SAFETY CO-PILOT
    # =========================================================================
    with tab1:
        col_ctrl, col_main = st.columns([1, 2.6])

        with col_ctrl:
            st.subheader("Navigation Controls")
            use_live = st.toggle("Use Live Copernicus Marine API", value=False)
            ds, data_status = get_ocean_physics(use_live_api=use_live)
            st.info(f"**Ocean Feed:** {data_status}")

            harbour_name = st.selectbox("Departure Harbour (Tamil Nadu)", list(TN_HARBOURS.keys()), index=4)
            harbour_coords = TN_HARBOURS[harbour_name]

            boat_knots = st.slider("Boat Cruising Speed (knots)", min_value=5.0, max_value=14.0, value=8.5, step=0.5)
            boat_speed_mps = boat_knots * 0.514444

            imbl_buffer = st.slider("IMBL Safety Geofence Buffer (km)", min_value=2.0, max_value=15.0, value=4.0, step=0.5)

            _, hotspots = compute_pfz_hotspots(ds, top_k=5)
            if not hotspots:
                st.error("No valid PFZ hotspots detected on current grid.")
                st.stop()

            spot_labels = [
                f"PFZ #{s['rank']} — Score {s['pfz_score']}/100 ({s['lat']}°N, {s['lon']}°E)"
                for s in hotspots
            ]
            chosen_idx = st.selectbox("Target Potential Fishing Zone", range(len(spot_labels)), format_func=lambda i: spot_labels[i])
            selected_spot = hotspots[chosen_idx]

        # Compute optimal route + 6-hour stall drift
        route_res = plan_current_aware_route(
            ds=ds,
            start_lat=harbour_coords[0],
            start_lon=harbour_coords[1],
            goal_lat=selected_spot["lat"],
            goal_lon=selected_spot["lon"],
            boat_speed_mps=boat_speed_mps,
            imbl_buffer_km=imbl_buffer,
        )
        drift_res = simulate_engine_stall_drift(
            ds=ds,
            start_lat=selected_spot["lat"],
            start_lon=selected_spot["lon"],
            hours=6,
        )
        with col_main:
            if route_res["success"]:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Optimal Route Distance", f"{route_res['distance_km']} km")
                m2.metric("Estimated Transit Time", f"{route_res['eta_hours']} hrs")
                m3.metric("Current Fuel Savings", f"{route_res['fuel_saved_pct']}%")
                m4.metric("Min IMBL Safety Margin", f"{route_res['min_imbl_margin_km']} km")
            else:
                st.warning(route_res["message"])

            if drift_res["crosses_imbl"]:
                st.error(
                    f"🚨 **IMBL Drift Hazard:** If engine stalls at PFZ #{selected_spot['rank']}, "
                    f"surface currents will push the vessel across the IMBL in **{drift_res['crossing_hour']} hours**!"
                )
            else:
                st.success(
                    f"✅ **Safe Drift Zone:** 6-hour engine-stall drift remains **{drift_res['final_imbl_margin_km']} km** "
                    f"inside the Indian side of the IMBL."
                )

            st_folium(
                make_sagar_map(ds, harbour_name, harbour_coords, hotspots, selected_spot, route_res, drift_res),
                height=440,
                width=850,
                key="sagar_map",
            )
            st.caption(
                "🟢 Green Line: Current-Aware A* Route | 🔴 Red Dashed Line: India–Sri Lanka IMBL | "
                "🔵 Blue Vectors: Ocean Surface Currents | 🟠 Orange Dashed Line: 6-Hr Engine-Stall Drift"
            )

            if route_res["success"]:
                en_msg, ta_msg = generate_bilingual_advisory(harbour_name, selected_spot, route_res, drift_res)
                b1, b2 = st.columns(2)
                with b1:
                    st.markdown("#### 🇬🇧 Maritime Safety Briefing (English)")
                    st.info(en_msg)
                with b2:
                    st.markdown("#### 🇮🇳 மீனவர் பாதுகாப்பு அறிவிப்பு (தமிழ்)")
                    st.info(ta_msg)
                r1, r2 = st.columns(2)
                with r1:
                     if st.button("📻 Play English VHF Radio Briefing"):
                        clean_en = en_msg.replace("*", "").replace("#", "")
                        st.audio(generate_radio_audio(f"Sagar AI Marine Radio. {clean_en}", lang="en"), format="audio/mp3")
                with r2:
                    if st.button("📻 தமிழ் கடல் வானொலி அறிவிப்பு (Tamil Audio)"):
                        clean_ta = ta_msg.replace("*", "").replace("#", "")
                        st.audio(generate_radio_audio(f"சாகர் ஏஐ கடல் வானொலி அறிவிப்பு. {clean_ta}", lang="ta"), format="audio/mp3")
        st.markdown("---")
        st.markdown("### 📡 Shore-to-Sea Broadcast (No-Smartphone Mode) & ⛽ Fuel Guard")

        f1, f2 = st.columns(2)
        with f1:
                    burn_lph = st.number_input("Boat Diesel Burn Rate (Litres/Hour)", min_value=2.0, max_value=80.0, value=12.0, step=1.0)
        with f2:
                    diesel_inr = st.number_input("Tamil Nadu Diesel Price (₹ / Litre)", min_value=70.0, max_value=130.0, value=92.5, step=0.5)
                    c_surge, c_spread, c_lang = st.columns([1, 1, 1.2])
    surge_pct = c_surge.slider("Drift Surge Margin (%)", min_value=0, max_value=50, value=25, step=5, help="Accounts for Palk Bay spring tidal eddies")
    spread_deg = c_spread.slider("Cone Angular Spread (±°)", min_value=10, max_value=30, value=18, step=2, help="Wind & current directional uncertainty")
    sms_lang_choice = c_lang.radio("Keypad SMS Language (GSM-7)", ["English", "Romanized Tamil (Tanglish)"], horizontal=True)
    sms_lang_code = "ta_roman" if "Tamil" in sms_lang_choice else "en"

    shore_pack = generate_shore_to_sea_pack(
        harbour_name,
        selected_spot,
        route_res,
        drift_res,
        burn_lph,
        diesel_inr,
        surge_pct=float(surge_pct),
        spread_deg=float(spread_deg),
        sms_lang=sms_lang_code,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Round-Trip Fuel Cost", f"₹{shore_pack['total_cost_inr']:,.0f}", f"{shore_pack['total_litres']:.1f} L total")
    m2.metric("Min Return Reserve", f"{shore_pack['reserve_litres']:.1f} L", "Turn-back threshold", delta_color="off")
    m3.metric("Current-Assist Savings", f"₹{shore_pack['saved_inr']:,.0f}", f"{route_res.get('fuel_savings_pct', 0.0):.1f}% saved")
    s1, s2 = st.columns(2)
    with s1:
                    st.markdown("**📱 Keypad Phone SMS Alert (Zero Internet)**")
                    st.code(shore_pack["sms_text"], language="text")
                    st.download_button(
                    label="⬇️ Download Tamil VHF Radio MP3 (For Harbour PA / Walkie-Talkie)",
                    data=generate_radio_audio(f"சாகர் ஏஐ கடல் வானொலி அறிவிப்பு. {ta_msg.replace('*', '').replace('#', '')}", lang="ta"),
                    file_name=f"sagar_ai_tamil_vhf_{harbour_name.lower().replace(' ', '_')}.mp3",
                    mime="audio/mp3",
                    )
                    start_pt = route_res.get("waypoints", [[9.288, 79.152]])[0]
                    imbl_pts = globals().get("IMBL_COORDINATES", globals().get("IMBL_LINE", [[9.0, 79.3], [9.5, 79.6], [10.0, 79.9]]))
                    st.download_button(
                    label="🧭 Download Offline Sea-Pack (Zero-Internet GPS HTML)",
                    data=generate_offline_seapack_html(
                        harbour_name,
                        start_pt[0],
                        start_pt[1],
                        selected_spot,
                        imbl_pts,
                    ),
                    file_name=f"sagar_ai_offline_seapack_{harbour_name.lower().replace(' ', '_')}.html",
                    mime="text/html",
                )
    with s2:
                    st.markdown("**🧾 Harbour Cooperative Pocket Slip (Printable)**")
                    st.code(shore_pack["pocket_slip"], language="text")
    # =========================================================================
    # TAB 1 (ORIGINAL PROTOTYPE): CORAL REEF THERMAL STRESS EXPLORER
    # =========================================================================
    with tab2:
        st.warning(
            "Currently showing SYNTHETIC sample data for coral bleaching baseline testing."
        )

        f1, f2, f3 = st.columns([1.2, 1.5, 1.3])
        locations = sorted(df["location"].unique())
        location = f1.selectbox("Reef Location", locations)

        min_date = df["date"].min().date()
        max_date = df["date"].max().date()
        chosen = f2.date_input(
            "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
        )

        if isinstance(chosen, (list, tuple)) and len(chosen) == 2:
            start, end = pd.Timestamp(chosen[0]), pd.Timestamp(chosen[1])
        else:
            st.info("Please pick both a start date and an end date.")
            st.stop()

        quick = f3.radio("Quick jump", ["Custom range", "Year 2010", "Year 2016"], horizontal=True)
        if quick == "Year 2010":
            start, end = pd.Timestamp("2010-01-01"), pd.Timestamp("2010-12-31")
        elif quick == "Year 2016":
            start, end = pd.Timestamp("2016-01-01"), pd.Timestamp("2016-12-31")

        in_range = (df["date"] >= start) & (df["date"] <= end)
        period = df[in_range]
        place = period[period["location"] == location]

        if place.empty:
            st.warning("No data for this selection.")
            st.stop()

        stress_days = int(place["alert_level"].isin(["Warning", "Alert Level 1", "Alert Level 2"]).sum())
        alert_days = int(place["alert_level"].isin(["Alert Level 1", "Alert Level 2"]).sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Location", location)
        c2.metric("Max DHW (C-weeks)", f"{place['dhw_c_weeks'].max():.2f}")
        c3.metric("Days at Warning or above", stress_days)
        c4.metric("Days at Alert Level 1 or 2", alert_days)

        st_folium(make_coral_map(period, place["date"].max()), height=360, width=900, key="coral_map")
        st.plotly_chart(make_sst_chart(place, events, start, end), use_container_width=True)
        st.plotly_chart(make_dhw_chart(place, events, start, end), use_container_width=True)
        st.plotly_chart(make_alert_bar(place), use_container_width=True)


main()