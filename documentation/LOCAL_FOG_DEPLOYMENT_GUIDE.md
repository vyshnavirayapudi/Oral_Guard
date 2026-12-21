# Local Laptop Fog Deployment Guide (Offline LAN)

The OralGuard FastAPI backend (`backend/`) and SQLite storage (`database/`) are intentionally decoupled from Google Colab so you can move the trained model directly onto a local laptop acting as a true offline fog node.

## Prerequisites
- Laptop running Windows, macOS, or Linux on the same Wi-Fi router as the 4 Android phones.
- Python 3.10+ with packages from `requirements.txt`.
- Trained model artifacts downloaded from `MyDrive/OralGuard/models/` (including `selected_model_metadata.json`).

## Steps

1. Copy the exported `OralGuard_Complete_Project.zip` to the laptop and extract it (for example, `C:\OralGuard`).
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Set environment variables pointing to your local folder:
   ```powershell
   $env:ORALGUARD_PROJECT_DIR="C:\OralGuard"
   $env:ORALGUARD_DEPLOYMENT_MODE="local_offline_fog_node"
   $env:ORALGUARD_STORE_IMAGES="true"
   ```
4. Launch FastAPI on the local network:
   ```bash
   uvicorn backend.app:get_default_app --factory --host 0.0.0.0 --port 8000
   ```
5. Find the laptop's local LAN IP address (`ipconfig` on Windows or `ifconfig`/`ip addr` on Linux/macOS), e.g. `192.168.1.25`.
6. Connect all 4 Android phones to the same Wi-Fi network (no internet required).
7. Open `http://192.168.1.25:8000/` on each Android Chrome browser and `http://192.168.1.25:8000/dashboard` on the laptop.
8. Assign `PHONE-01` through `PHONE-04` and screen images offline.

## Security Hardening for Local LAN
- Use a dedicated WPA2/WPA3 router with no WAN port forwarding.
- If using Android camera capture over LAN HTTP, Chrome may restrict `getUserMedia()` on non-HTTPS origins; standard `<input type="file" accept="image/*" capture="environment">` works reliably on HTTP **or** you can add a local self-signed TLS certificate (`--ssl-keyfile`/`--ssl-certfile`).
- Keep `ORALGUARD_STORE_IMAGES=false` if clinical policy prohibits retaining uploaded images on disk.
