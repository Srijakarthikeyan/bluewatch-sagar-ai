# 🌊 BlueWatch 2.0 — Sagar-AI Marine Intelligence & Safety Co-Pilot

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bluewatch-sagar-ai-mnkbcbwc9cevrupgpvit67.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Domain](https://img.shields.io/badge/Domain-Marine%20AI%20%26%20Geospatial%20Routing-teal)

**Live Public Application:** [https://bluewatch-sagar-ai-mnkbcbwc9cevrupgpvit67.streamlit.app](https://bluewatch-sagar-ai-mnkbcbwc9cevrupgpvit67.streamlit.app)

---

## 🎯 Problem Statement

Small-scale and mechanized fishing vessels operating out of Tamil Nadu (Gulf of Mannar, Palk Bay, and the Coromandel Coast) face three critical daily challenges:
1. **Accidental Border Crossings:** Strong surface currents and narrow maritime channels near the India–Sri Lanka **International Maritime Boundary Line (IMBL)** create high risks of inadvertent boundary drift, leading to vessel seizures and crew detentions.
2. **High Diesel Expenditure:** Fuel accounts for over 60% of trip costs when boats search blindly for fish or navigate directly against strong coastal currents.
3. **Marine Ecosystem Degradation:** Rising sea-surface temperatures (SST) trigger recurring coral bleaching across the Gulf of Mannar Biosphere Reserve, threatening long-term reef fisheries.

**BlueWatch 2.0 (Sagar-AI)** bridges satellite oceanography and algorithmic pathfinding into a unified, zero-cost decision-support dashboard with bilingual (**English & Tamil**) operational safety briefings.

---

## 🚀 Key Features

### 1. 🧭 Sagar-AI Fisherman Route & IMBL Safety Co-Pilot
* **Thermal-Front Potential Fishing Zone (PFZ) Scorer:** Computes 2D spatial Sea Surface Temperature gradients ($\vert{}\nabla \text{SST}\vert{}$) across the Bay of Bengal and Gulf of Mannar to rank high-probability upwelling/thermal-front fishing hotspots safely on the Indian side of the IMBL.
* **Current-Aware A\* Maritime Pathfinding:** Calculates the lowest-fuel transit path from 7 major Tamil Nadu harbours (*Kasimedu, Cuddalore, Nagapattinam, Thondi, Mandapam, Rameswaram, Tuticorin*) by projecting ocean current vectors $(u_o, v_o)$ onto vessel headings while treating coastlines and a configurable IMBL safety buffer as hard geofenced obstacles.
* **6-Hour Engine-Stall Drift Predictor:** Runs Euler Lagrangian particle integration over local surface currents to forecast where an engine-disabled vessel will drift over the next 6 hours and triggers early alerts if the trajectory crosses the IMBL.
* **Bilingual Safety Briefings (English + தமிழ்):** Automatically translates transit distance, ETA, fuel savings, IMBL safety margin, and drift alerts into clear operational Tamil and English advisories.

### 2. 🪸 Gulf of Mannar Coral Reef Thermal Stress Explorer (`BlueWatch v1`)
* Tracks multi-year **Sea Surface Temperature (SST)**, **Coral Bleaching HotSpots**, and **Degree Heating Weeks (DHW)** against NOAA Coral Reef Watch alert thresholds (`Watch`, `Warning`, `Alert Level 1`, `Alert Level 2`).

---

## 🏗️ System Architecture & Tech Stack

```text
bluewatch-sagar-ai/
├── app.py                      # Dual-tab Streamlit web application & Folium geospatial UI
├── requirements.txt            # Cloud deployment dependencies
├── data/
│   ├── ocean_grid_cache.nc     # Cached NetCDF 0.083° coastal ocean physics grid (thetao, uo, vo)
│   ├── processed/              # Processed SST & Degree Heating Weeks (DHW) time-series
│   └── raw/                    # Historical Gulf of Mannar bleaching event records
└── src/
    ├── tn_maritime_geo.py      # Tamil Nadu harbour coordinates, IMBL polyline & signed geofence distance
    ├── ocean_data_loader.py    # Hybrid Copernicus Marine SDK + offline synthetic coastal-physics pipeline
    └── route_planner.py        # PFZ thermal-front scorer, Current-Aware A* router & Lagrangian drift engine
