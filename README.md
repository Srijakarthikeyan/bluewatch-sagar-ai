# 🌊 Sagar-AI (BlueWatch 2.0) — Last-Mile Maritime Safety & PFZ Navigation Platform

**Sagar-AI** is an end-to-end maritime safety, fuel optimization, and Potential Fishing Zone (PFZ) navigation platform built for small-scale fishermen operating in the **Palk Bay** and **Gulf of Mannar** regions of Tamil Nadu.

Unlike conventional marine apps that fail once a vessel loses cellular coverage or assume every fisherman owns a smartphone, Sagar-AI bridges the **"last-mile" connectivity gap** with dual-mode tools for both **non-smartphone (keypad/VHF radio)** users and **offline smartphone** captains.

---

## 🚀 Key Capabilities

### 1. 📡 Shore-to-Sea Broadcast Mode (Zero-Smartphone Support)
Designed for harbour cooperatives, radio operators, and fishermen using basic feature phones:
* **160-Character Keypad SMS Alert:** Generates a compact plain-text advisory containing target PFZ coordinates, route distance, IMBL safety margin, and 6-hour drift clearance.
* **Bilingual VHF Radio Audio (Tamil & English `.mp3`):** Synthesizes spoken marine briefings using `gTTS` and exports ready-to-broadcast `.mp3` audio files for harbour PA loudspeakers and marine walkie-talkies.
* **Printable Harbour Departure Pocket Slip:** Formats a structured thermal-slip summary of waypoints, boundary margins, and fuel turn-back thresholds for captains to carry onboard.

### 2. ⛽ Asymmetric Round-Trip Fuel & Reserve Guard (₹ INR)
Protects fishermen against mid-sea fuel exhaustion caused by opposing ocean currents:
* **Round-Trip Diesel Cost & Volume:** Calculates total outbound and return diesel requirements in litres and **₹ INR** based on vessel burn rate (L/hr) and local Tamil Nadu diesel prices.
* **Mandatory Turn-Back Reserve Threshold:** Computes the minimum reserve litres required to return safely against prevailing currents.
* **Current-Assist Savings:** Quantifies fuel and cost savings achieved by riding favorable surface currents compared to straight-line routing.

### 3. 🧭 1-Click "Offline Sea-Pack" (Zero-Internet Satellite GPS)
A self-contained standalone HTML/JS navigator (`sagar_ai_offline_seapack_<harbour>.html`) downloaded at the harbour before departure:
* **100% Offline Satellite GPS:** Uses the smartphone's built-in GPS receiver (`navigator.geolocation`) to track live coordinates, distance to the **IMBL border**, and distance/compass bearing to both the **Target Fishing Zone** and **Home Harbour**—even in Airplane Mode 30+ km offshore.
* **Automatic Tamil Voice Geofence Siren:** Uses the offline Web Speech API (`speechSynthesis`) to flash a visual red alert and automatically speak an urgent Tamil warning aloud if the boat drifts within **3.0 km** of the International Maritime Boundary Line.
* **1-Tap SOS Rescue Formatter:** Copies formatted distress coordinates and IMBL proximity text to the clipboard for rapid Coast Guard or harbour relay.

### 4. 🛡️ Pre-Departure Drift & IMBL Geofence Intelligence
* **6-Hour Engine-Stall Drift Simulation:** Models passive vessel drift under surface currents and winds to verify whether a disabled boat remains safely inside Indian territorial waters.
* **IMBL Boundary Geofencing & Route Optimization:** Plots safe waypoints from Tamil Nadu harbours (Mandapam, Rameswaram, Nagapattinam, etc.) to high-probability fishing zones while maintaining a strict buffer from Sri Lankan waters.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & Dashboard** | Python, Streamlit |
| **Geospatial & Drift Modeling** | NumPy, Pandas, Haversine & Vector Drift Physics |
| **Shore-to-Sea Audio** | `gTTS` (Tamil & English Text-to-Speech MP3 Export) |
| **Offline Deep-Sea Client** | Standalone HTML5, CSS3, Vanilla JS (`navigator.geolocation` + `Web Speech API`) |
| **Deployment** | Streamlit Community Cloud |

---

## 💻 Local Setup & Run

```bash
# 1. Clone the repository
git clone [https://github.com/Srijakarthikeyan/bluewatch-sagar-ai.git](https://github.com/Srijakarthikeyan/bluewatch-sagar-ai.git)
cd bluewatch-sagar-ai

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Sagar-AI
streamlit run app.py