# Optional cloud-demo container image for OralGuard.
# NOTE: Local offline Wi-Fi fog mode remains the primary architecture via `start_fog_server.py`.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    ORALGUARD_PROJECT_DIR=/app \
    ORALGUARD_MODEL_META=/app/models/selected_model_metadata.json \
    ORALGUARD_DB_PATH=/tmp/oralguard.db \
    ORALGUARD_UPLOAD_DIR=/tmp/oralguard_uploads \
    ORALGUARD_STORE_IMAGES=false \
    ORALGUARD_DEPLOYMENT_MODE=cloud_demo \
    PORT=8000

WORKDIR /app

# Install runtime dependencies first for better layer caching
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy application backend, models, and config
COPY backend/ ./backend/
COPY models/selected_model_metadata.json ./models/selected_model_metadata.json
COPY models/mobilenetv2/best_mobilenetv2.keras ./models/mobilenetv2/best_mobilenetv2.keras
COPY models/efficientnetv2b0/best_efficientnetv2b0.keras ./models/efficientnetv2b0/best_efficientnetv2b0.keras
COPY models/densenet121/best_densenet121.keras ./models/densenet121/best_densenet121.keras

RUN mkdir -p /tmp/oralguard_uploads

EXPOSE 8000

# Respect platform-injected $PORT (Render, Hugging Face Spaces, Railway, Fly.io, etc.)
CMD ["sh", "-c", "uvicorn backend.app:get_default_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
