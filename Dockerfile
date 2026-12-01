FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app.py backend/vision.py backend/yolo_runtime.py backend/
COPY backend/artifacts/yolo-rice.onnx backend/artifacts/yolo-classifier.joblib backend/artifacts/quality-embedding.onnx backend/artifacts/yolo-batch.onnx backend/artifacts/yolo-batch-config.json backend/artifacts/
COPY frontend/ frontend/

USER 65534:65534
CMD ["sh", "-c", "exec gunicorn --chdir backend --workers 1 --threads 1 --bind 0.0.0.0:${PORT:-8080} app:app"]
