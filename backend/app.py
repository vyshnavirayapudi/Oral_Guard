"""FastAPI backend for OralGuard: Fog-Enabled AI for Oral Lesion Screening.

Compatible with:
  1. Google Colab cloud-hosted demo (via Cloudflare Quick Tunnel)
  2. Future local laptop fog node deployment (over local Wi-Fi, offline)

Endpoints:
  GET  /health
  POST /api/screen
  GET  /api/result/{request_id}
  GET  /api/history
  GET  /api/models
  GET  /api/stats
  GET  /           (Mobile-friendly Android Chrome screening interface)
  GET  /dashboard  (Laptop monitoring dashboard)
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

try:
    from .database import ScreeningDatabase
    from .inference import DEFAULT_MAX_UPLOAD_BYTES, ModelService, validate_and_load_image
except ImportError:
    from database import ScreeningDatabase
    from inference import DEFAULT_MAX_UPLOAD_BYTES, ModelService, validate_and_load_image


MEDICAL_DISCLAIMER = (
    "AI-generated preliminary screening result. This is not a medical diagnosis. "
    "Clinical examination by a qualified healthcare professional is required."
)

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _sanitize_session_id(raw: Optional[str]) -> str:
    value = (raw or "").strip()
    if not value:
        raise HTTPException(
            status_code=400,
            detail="Missing session_id. Each device must supply its own session identifier.",
        )
    if not SESSION_ID_PATTERN.match(value):
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id format. Use 1-64 characters: letters, digits, '.', '_', or '-'.",
        )
    return value


def create_app(
    *,
    model_metadata_path: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    upload_dir: Optional[str | Path] = None,
    static_dir: Optional[str | Path] = None,
    max_upload_bytes: Optional[int] = None,
    store_uploaded_images: Optional[bool] = None,
    model_service: Optional[ModelService] = None,
) -> FastAPI:
    """Application factory enabling clean testing and local/Colab reuse."""
    base_dir = Path(os.getenv("ORALGUARD_PROJECT_DIR", Path(__file__).resolve().parent.parent))
    resolved_meta = Path(
        model_metadata_path
        or os.getenv("ORALGUARD_MODEL_META", base_dir / "models" / "selected_model_metadata.json")
    )
    resolved_db = Path(
        db_path
        or os.getenv("ORALGUARD_DB_PATH", base_dir / "database" / "oralguard.db")
    )
    resolved_uploads = Path(
        upload_dir
        or os.getenv("ORALGUARD_UPLOAD_DIR", base_dir / "database" / "uploads")
    )
    resolved_static = Path(
        static_dir
        or Path(__file__).resolve().parent / "static"
    )
    resolved_max_bytes = int(
        max_upload_bytes
        if max_upload_bytes is not None
        else os.getenv("ORALGUARD_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)
    )
    keep_images = (
        store_uploaded_images
        if store_uploaded_images is not None
        else os.getenv("ORALGUARD_STORE_IMAGES", "true").lower() == "true"
    )

    if keep_images:
        resolved_uploads.mkdir(parents=True, exist_ok=True)

    db = ScreeningDatabase(resolved_db)
    svc = model_service if model_service is not None else ModelService(resolved_meta)

    app = FastAPI(
        title="OralGuard Screening API",
        description="Fog-enabled AI backend for preliminary oral lesion screening.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
    )

    # Allow browser access from the same origin or configured origins (avoid wildcard credentials)
    allowed_origins_env = os.getenv("ORALGUARD_CORS_ORIGINS", "")
    allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    app.state.db = db
    app.state.model_service = svc
    app.state.upload_dir = resolved_uploads
    app.state.static_dir = resolved_static
    app.state.max_upload_bytes = resolved_max_bytes
    app.state.store_uploaded_images = keep_images
    app.state.started_at_utc = datetime.now(timezone.utc).isoformat()

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_mobile_ui() -> FileResponse:
        page = resolved_static / "index.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="Mobile UI file not found.")
        return FileResponse(str(page), media_type="text/html")

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        page = resolved_static / "dashboard.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI file not found.")
        return FileResponse(str(page), media_type="text/html")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        stats = app.state.db.get_dashboard_stats()
        return {
            "status": "ok" if app.state.model_service.loaded else "degraded",
            "service": "OralGuard",
            "model_loaded": app.state.model_service.loaded,
            "model_name": app.state.model_service.model_name,
            "model_type": app.state.model_service.model_type,
            "total_requests": stats["total_requests"],
            "unique_sessions": stats["unique_sessions"],
            "started_at_utc": app.state.started_at_utc,
            "deployment_mode": os.getenv("ORALGUARD_DEPLOYMENT_MODE", "local_offline_fog_node"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/models")
    def get_models() -> Dict[str, Any]:
        return {
            "selected_model": app.state.model_service.info(),
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    @app.post("/api/screen")
    async def screen_image(
        file: UploadFile = File(...),
        session_id: str = Form(...),
    ) -> JSONResponse:
        clean_session = _sanitize_session_id(session_id)
        request_id = str(uuid.uuid4())

        # Read at most max_bytes + 1 so oversized payloads fail cleanly
        raw_bytes = await file.read(app.state.max_upload_bytes + 1)
        if len(raw_bytes) > app.state.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum upload size of {app.state.max_upload_bytes // (1024 * 1024)} MB.",
            )

        try:
            image, ext = await run_in_threadpool(
                validate_and_load_image,
                raw_bytes,
                file.filename or "upload.jpg",
                file.content_type,
                app.state.max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        image_ref: Optional[str] = None
        if app.state.store_uploaded_images:
            safe_filename = f"{request_id}{ext}"
            out_path = app.state.upload_dir / safe_filename
            await run_in_threadpool(out_path.write_bytes, raw_bytes)
            image_ref = safe_filename

        try:
            pred = await run_in_threadpool(app.state.model_service.predict, image)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

        record = await run_in_threadpool(
            app.state.db.insert_record,
            request_id=request_id,
            session_id=clean_session,
            image_ref=image_ref,
            predicted_class=pred["predicted_class"],
            probabilities=pred["probabilities"],
            model_name=pred["model_name"],
            processing_time_ms=pred["processing_time_ms"],
            status="completed",
        )

        response_payload = {
            **record,
            "model_type": pred["model_type"],
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        return JSONResponse(status_code=200, content=response_payload)

    @app.get("/api/result/{request_id}")
    def get_result(
        request_id: str,
        session_id: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        record = app.state.db.get_record(request_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Screening request not found.")
        # Optional strict session isolation check for client lookups
        if session_id is not None and record["session_id"] != session_id.strip():
            raise HTTPException(
                status_code=403,
                detail="Access denied: request does not belong to the specified session.",
            )
        return {**record, "disclaimer": MEDICAL_DISCLAIMER}

    @app.get("/api/history")
    def get_history(
        session_id: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> Dict[str, Any]:
        clean_session = _sanitize_session_id(session_id) if session_id is not None else None
        records = app.state.db.list_history(session_id=clean_session, limit=limit)
        return {
            "session_id": clean_session,
            "count": len(records),
            "records": records,
        }

    @app.get("/api/stats")
    def get_stats() -> Dict[str, Any]:
        stats = app.state.db.get_dashboard_stats()
        recent = app.state.db.list_history(session_id=None, limit=25)
        return {
            "health": "ok" if app.state.model_service.loaded else "degraded",
            "selected_model": app.state.model_service.info(),
            "stats": stats,
            "recent_records": recent,
            "deployment_mode": os.getenv("ORALGUARD_DEPLOYMENT_MODE", "local_offline_fog_node"),
            "disclaimer": MEDICAL_DISCLAIMER,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    return app


def get_default_app() -> FastAPI:
    return create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("ORALGUARD_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("ORALGUARD_PORT", "8000")))
    uvicorn.run(get_default_app(), host=host, port=port, log_level="info")
