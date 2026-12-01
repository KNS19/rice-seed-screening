FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py vision.py yolo_runtime.py ./
COPY templates/ templates/
COPY static/ static/
COPY artifacts/yolo-rice.onnx artifacts/yolo-classifier.joblib artifacts/quality-embedding.onnx artifacts/yolo-batch.onnx artifacts/yolo-batch-config.json artifacts/

USER 65534:65534
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 1 --bind 0.0.0.0:${PORT:-8080} app:app"]
