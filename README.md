# OralGuard: Fog-Enabled AI for Oral Lesion Screening

> **Medical Disclaimer:** OralGuard provides **AI-generated preliminary screening results only**. It is **NOT** a medical diagnosis. Never interpret a screening result as confirming or ruling out cancer. Clinical examination by a qualified healthcare professional is always required.

---

## 1. Project Introduction & Objectives

**OralGuard** is a fog-assisted, multi-device oral lesion screening system designed to run completely offline over a local Wi-Fi network. Up to four Android phones can simultaneously capture or upload oral images, submit them to a laptop acting as the local fog server, receive simplified risk-level screening results with clear patient guidance messages, and allow real-time monitoring on the laptop dashboard.

### Key Objectives
- Provide fast, preliminary AI-assisted oral lesion risk triage on a local Wi-Fi network with **zero internet dependency** during screening.
- Present **clear, patient-friendly risk levels** (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`) paired with appropriate clinical guidance messages.
- Preserve internal four-class ensemble predictions (`Normal`, `Benign`, `OPMD`, `OSCC`) while displaying the verified **Binary Risk Triage** performance (**91.89% accuracy**).
- Keep the codebase portable, reproducible on any laptop, and optionally deployable as a standalone cloud demonstration.

---

## 2. Risk-Based Screening & Binary Risk Triage

### Patient-Facing Risk Mapping
The underlying ensemble model classifies images into four categories internally, which are mapped to three patient-facing risk levels:

| Internal AI Classification | Patient-Facing Risk Level | Visual Indicator | Binary Risk Triage Group |
|---|---|---|---|
| `Normal` | **LOW RISK** | Green | LOW RISK |
| `Benign` | **LOW RISK** | Green | LOW RISK |
| `OPMD` | **MEDIUM RISK** | Amber | HIGHER RISK |
| `OSCC` | **HIGH RISK** | Red | HIGHER RISK |

### Patient-Facing Guidance Messages
- **LOW RISK (Normal):** *"Your oral screening result appears normal. Maintain good oral hygiene and continue regular dental check-ups every 6 months."*
- **LOW RISK (Benign):** *"No high-risk pattern was identified in this screening. However, if you notice persistent oral changes or discomfort, consult a dental professional."*
- **MEDIUM RISK (OPMD):** *"Your screening indicates an oral potentially malignant disorder pattern. Please consult a qualified dental professional for further clinical evaluation."*
- **HIGH RISK (OSCC):** *"Your screening indicates a potentially serious oral lesion pattern. Please seek prompt evaluation from a qualified oral cancer specialist."*

### Binary Risk Triage Performance (Ensemble Model)
Evaluated on the strictly held-out test set (*n* = 148: 74 LOW RISK, 74 HIGHER RISK) using the equal-weight 3-CNN ensemble (`MobileNetV2 + EfficientNetV2B0 + DenseNet121` with horizontal-flip TTA):

| Metric | Score |
|---|---|
| **Accuracy** | **91.89%** |
| **Precision** | **92%** |
| **Recall** | **92%** |
| **F1-score** | **92%** |

> **Important:** These metrics represent the derived **Binary Risk Triage** (`Normal + Benign → LOW RISK`, `OPMD + OSCC → HIGHER RISK`).

---

## 3. System Architecture (Local Offline Wi-Fi Fog Node)

```text
┌───────────────────┐
│  Android Phone 1  │──┐
├───────────────────┤  │
│  Android Phone 2  │──┤   Local Wi-Fi Router     ┌────────────────────────────────────┐
├───────────────────┤  ├─────────────────────────▶│       Laptop Fog Server            │
│  Android Phone 3  │──┤   (No Internet Needed)   │  FastAPI + Uvicorn (0.0.0.0:8000)  │
├───────────────────┤  │                          │                │                   │
│  Android Phone 4  │──┘                          │                ▼                   │
└───────────────────┘                             │   3-CNN Ensemble (TensorFlow)      │
          ▲                                       │   Risk Mapping & Patient Messages  │
          │    Per-session risk result            │                │                   │
          └───────────────────────────────────────┤                ▼                   │
                                                  │   Local SQLite Database (WAL)      │
                                                  │                │                   │
                                                  │                ▼                   │
                                                  │   Laptop Monitoring Dashboard      │
                                                  │   http://127.0.0.1:8000/dashboard  │
                                                  └────────────────────────────────────┘
```

- **Local screening requires NO internet connection and NO cloud dependency.**
- Every Android phone uses its own unique `Session ID` (e.g., `PHONE-01` to `PHONE-04`) so requests, results, and history remain strictly isolated.

---

## 4. Technologies Used

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Starlette threadpool
- **AI / Computer Vision:** TensorFlow / Keras (`MobileNetV2`, `EfficientNetV2B0`, `DenseNet121` equal-weight ensemble), Pillow, NumPy, scikit-learn, joblib
- **Database:** SQLite3 (WAL mode, thread-safe write locking)
- **Frontend:** Responsive HTML5 / CSS3 / Vanilla JavaScript (zero external CDN dependencies — works 100% offline)
- **Testing:** `unittest` / `pytest`, FastAPI `TestClient`
- **Containerization (optional cloud demo):** Docker (`Dockerfile`, `render.yaml`)

---

## 5. Project Structure

```text
OralGuard/
├── backend/
│   ├── __init__.py
│   ├── app.py                     # FastAPI application & REST endpoints
│   ├── database.py                # Thread-safe SQLite WAL wrapper + risk aggregation
│   ├── inference.py               # Preprocessing, ModelService & risk/message mapping
│   └── static/
│       ├── index.html             # Mobile screening UI (Android Chrome)
│       └── dashboard.html         # Laptop monitoring dashboard (Binary Risk Triage)
├── models/
│   ├── selected_model_metadata.json
│   ├── mobilenetv2/best_mobilenetv2.keras
│   ├── efficientnetv2b0/best_efficientnetv2b0.keras
│   ├── densenet121/best_densenet121.keras
│   └── random_forest/             # Baseline RF model, scaler & feature config
├── tests/
│   └── test_oralguard.py          # Unit, risk-mapping, API & 4-client concurrency tests
├── documentation/
│   └── LOCAL_FOG_DEPLOYMENT_GUIDE.md
├── notebooks/
│   └── OralGuard_Colab.ipynb
├── start_fog_server.py            # Offline local Wi-Fi fog server launcher
├── start_fog_server.bat           # One-click Windows launcher
├── requirements.txt               # Full development & training dependencies
├── requirements-deploy.txt        # Minimal serving runtime dependencies
├── Dockerfile                     # Optional cloud demo container
├── render.yaml                    # Optional Render deployment blueprint
└── .gitignore
```

*(Datasets, temporary files, uploaded test images, and local SQLite `.db` files are excluded via `.gitignore`.)*

---

## 6. Installation Requirements

- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** 3.10 or 3.11 (recommended for TensorFlow compatibility)
- **RAM:** 8 GB minimum recommended for loading the 3-CNN ensemble
- **Network:** Standard Wi-Fi router or hotspot (internet NOT required for screening)

### Setup on Any New Laptop

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/OralGuard.git
   cd OralGuard
   ```

2. **Create and activate a virtual environment:**
   - **Windows PowerShell:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies (requires internet once during setup):**
   ```bash
   pip install -r requirements-deploy.txt
   ```
   *(Or install `requirements.txt` if you also plan to run training notebooks, plotting, or `pytest`.)*

---

## 7. How to Run Locally (Offline Wi-Fi Fog Server)

### Option A — Windows One-Click Launcher
Double-click **`start_fog_server.bat`**.

### Option B — Cross-Platform Command Line
```bash
python start_fog_server.py
```

The launcher automatically detects your laptop's local Wi-Fi IPv4 address (no internet required) and prints the URLs to open:
- **4 Android Phones URL:** `http://<LAPTOP_LAN_IP>:8000/`
- **Laptop Monitoring Dashboard:** `http://127.0.0.1:8000/dashboard`
- **Health Check:** `http://<LAPTOP_LAN_IP>:8000/health`

*(Optional environment overrides: `ORALGUARD_HOST`, `ORALGUARD_PORT`, `ORALGUARD_STORE_IMAGES=true|false`.)*

---

## 8. Connecting Four Android Phones (Local Wi-Fi, Offline)

1. Connect the **laptop** and all **four Android phones** to the **same Wi-Fi router** (internet can be disconnected).
2. On Windows, if phones cannot reach the laptop, allow inbound TCP traffic on port **8000** for Private networks in Windows Defender Firewall.
3. Open **Chrome** on each Android phone and navigate to:
   ```text
   http://<LAPTOP_LAN_IP>:8000/
   ```
4. Assign a unique Session ID to each phone:
   - Phone 1: `PHONE-01`
   - Phone 2: `PHONE-02`
   - Phone 3: `PHONE-03`
   - Phone 4: `PHONE-04`
5. Tap **Camera** or **Upload**, select an oral image, and tap **Submit for Screening**.
6. Each phone receives only its own risk level (`LOW RISK`, `MEDIUM RISK`, or `HIGH RISK`), guidance message, and session history.

---

## 9. Accessing the Dashboards & API Endpoints

| URL / Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Mobile-friendly patient screening UI (Android Chrome) |
| `/dashboard` | `GET` | Laptop monitoring dashboard (Binary Risk Triage: **91.89%**, risk distribution, live records) |
| `/health` | `GET` | Server health, model load status, session/request counts |
| `/api/screen` | `POST` | Multipart upload (`file`, `session_id`) → returns risk level, guidance message & metadata |
| `/api/result/{request_id}` | `GET` | Fetch a specific result (supports strict `?session_id=` check) |
| `/api/history` | `GET` | Fetch screening history (`?session_id=&limit=`) |
| `/api/models` | `GET` | Active ensemble metadata & Binary Risk Triage performance |
| `/api/stats` | `GET` | Dashboard KPIs, risk-level distribution & recent records |
| `/docs` | `GET` | Interactive FastAPI OpenAPI documentation |

---

## 10. Running Automated Tests

```bash
python tests/test_oralguard.py
```
or with `pytest`:
```bash
pytest tests/test_oralguard.py -v
```

Tests verify preprocessing, image validation, SQLite thread safety, all four risk mappings and exact patient messages, Binary Risk Triage display rules, API endpoints, 4 concurrent client requests, and strict session isolation.

---

## 11. Optional Cloud Demonstration Deployment

> This cloud option is **separate** from the primary offline local Wi-Fi fog-server mode. It does **not** replace the local architecture.

### Option 1 — Hugging Face Spaces (Recommended Free Tier — 16 GB RAM)
1. Create a new **Docker** Space on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Connect or push this GitHub repository (including the `models/` `.keras` files).
3. Hugging Face automatically builds the included `Dockerfile` (note: set `app_port: 8000` in your Space README frontmatter or rely on `PORT` env var) and serves a public HTTPS URL.
4. Cloud mode defaults to `ORALGUARD_DEPLOYMENT_MODE=cloud_demo` and `ORALGUARD_STORE_IMAGES=false` so uploaded demo images are not retained on disk.

### Option 2 — Local Docker Run (Any Laptop / Server)
```bash
docker build -t oralguard .
docker run -p 8000:8000 oralguard
```
Open `http://localhost:8000/` (mobile UI) and `http://localhost:8000/dashboard` (monitoring dashboard).

### Option 3 — Render (`render.yaml`)
1. Push this repository to GitHub.
2. In Render, select **New → Blueprint** and choose the repository.
3. Render reads `render.yaml` and builds the `Dockerfile`. *(Note: Because the 3-CNN TensorFlow ensemble requires > 512 MB RAM, select an instance with at least 2 GB RAM.)*

---

## 12. Security & Privacy Notes

- Never submit real patient-identifiable photographs to a public cloud demo.
- Local Wi-Fi screening keeps images and SQLite records strictly on the clinic/demo laptop.
- Uploads are validated by extension, MIME type, file size limit (10 MB), and Pillow image verification.
- Stored images (when `ORALGUARD_STORE_IMAGES=true`) use random UUID filenames rather than user-supplied names.
