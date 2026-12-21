"""Offline Local Wi-Fi Fog Server launcher for OralGuard.

Architecture:
  4 Android Phones -> Local Wi-Fi -> Laptop Fog Server -> AI Model
                   -> SQLite Local Database -> Laptop Monitoring Dashboard

Runs 100% locally with NO internet or cloud tunnel dependency.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def detect_lan_ip() -> str:
    """Detect local Wi-Fi/LAN IPv4 address without requiring internet access."""
    for probe in ("192.168.1.1", "192.168.0.1", "10.0.0.1", "172.16.0.1"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((probe, 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            pass
        finally:
            s.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def main() -> None:
    missing = []
    for mod, pkg in (("fastapi", "fastapi"), ("uvicorn", "uvicorn[standard]"), ("multipart", "python-multipart")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print("Missing server packages:", ", ".join(missing))
        print("Install once while online with:")
        print(f"  {sys.executable} -m pip install {' '.join(missing)}")
        sys.exit(1)

    meta_path = PROJECT_DIR / "models" / "selected_model_metadata.json"
    if not meta_path.exists():
        print(f"ERROR: Model metadata not found at {meta_path}")
        print("Train a model first using:")
        print(f"  {sys.executable} train_local.py --mode rf")
        sys.exit(1)

    os.environ["ORALGUARD_PROJECT_DIR"] = str(PROJECT_DIR)
    os.environ["ORALGUARD_MODEL_META"] = str(meta_path)
    os.environ["ORALGUARD_DB_PATH"] = str(PROJECT_DIR / "database" / "oralguard.db")
    os.environ["ORALGUARD_UPLOAD_DIR"] = str(PROJECT_DIR / "database" / "uploads")
    os.environ["ORALGUARD_DEPLOYMENT_MODE"] = "local_offline_fog_node"
    os.environ.setdefault("ORALGUARD_STORE_IMAGES", "true")

    host = os.getenv("ORALGUARD_HOST", "0.0.0.0")
    port = int(os.getenv("ORALGUARD_PORT", "8000"))
    lan_ip = detect_lan_ip()

    print("=" * 68)
    print("  ORALGUARD LOCAL OFFLINE FOG SERVER (NO INTERNET REQUIRED)")
    print("=" * 68)
    print(f"  Project Directory       : {PROJECT_DIR}")
    print(f"  Selected Model Metadata : {meta_path.name}")
    print(f"  Local SQLite Database   : {os.environ['ORALGUARD_DB_PATH']}")
    print("-" * 68)
    print(f"  4 Android Phones URL    : http://{lan_ip}:{port}/")
    print(f"  Laptop Dashboard URL    : http://127.0.0.1:{port}/dashboard")
    print(f"  LAN Dashboard URL       : http://{lan_ip}:{port}/dashboard")
    print(f"  Server Health URL       : http://{lan_ip}:{port}/health")
    print("-" * 68)
    print("  NOTE: Connect the laptop and all 4 Android phones to the same")
    print("        local Wi-Fi router. Allow TCP port 8000 on Private/LAN")
    print("        firewall if phones cannot reach the URL.")
    print("  Press Ctrl+C to stop the fog server.")
    print("=" * 68)

    import uvicorn

    uvicorn.run(
        "backend.app:get_default_app",
        factory=True,
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
