# คัดข้าว · Rice Seed Screening

Live: https://rice-screening.vercel.app

A web app that screens Thai paddy from a photo, the live camera, or a frame picked from a video. YOLOv8n finds each grain, then a MobileNetV3-Small embedding and scikit-learn classifiers decide the variety (RD6 / KDML105) and whether the grain looks normal. Either decision shows "ไม่แน่ใจ" (uncertain) when the model score is below 0.70. Inference runs on CPU with ONNX through OpenCV.

## Project layout

```
frontend/         static site served by the CDN
  index.html      home page
  scan.html       scanner
  assets/         screen.css, screen.js, images
backend/          Flask API and all Python
  app.py          POST /api/screen, GET /health (also serves frontend/ when run locally)
  vision.py       image preparation and lighting correction
  yolo_runtime.py YOLO box decoding and grain embeddings
  artifacts/      models the site loads (ONNX, joblib, config)
  *.py            training, comparison and evaluation scripts
api/index.py      Vercel entry point for the backend
docs/             evaluation, model comparison, robustness and research notes
```

`backend/data/` (dataset), `backend/.runtime/` (local packages and caches) and experiment outputs in `backend/artifacts/` stay on the training machine and are not in git.

## Run locally

```powershell
pip install -r requirements.txt
cd backend
python -m flask --app app run --port 5055
```

Open http://127.0.0.1:5055. Camera access needs localhost or HTTPS. For best results, put separated grains on a matte, light background and shoot from above in even light. The live camera sends one frame at a time, at least 600 ms apart.

## Deploy

- Vercel (current): `vercel.json` serves `frontend/` as static files and routes `/api/*` and `/health` to `api/index.py`.
- Any Gunicorn host: `gunicorn --chdir backend --workers 1 --threads 1 --bind 0.0.0.0:$PORT app:app` (see `Procfile` and `Dockerfile`).

## Retraining

Run the scripts from `backend/` with the dataset in `backend/data/`: `yolo_train.py`, `export_resnet.py`, `tune_yolo.py`, `compare_yolo.py`, `verify_yolo_boxes.py`, then `release_mobilenet.py` to restore the chosen web model. Results and the model choice are written up in `docs/model-comparison.md`, `docs/evaluation.md` and `docs/multi-grain-evaluation.md`.

## License

AGPL-3.0 (YOLOv8 by Ultralytics is AGPL-3.0).
