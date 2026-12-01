# Rice Seed Screening

Flask web app for screening photos or video frames of Thai paddy. It detects individual grains and reports the cultivar and visible grain condition. Supported cultivars are RD6 and Hom Mali 105.

- Use a photo, a recorded video frame, or the live camera.
- Choose single-grain or multi-grain detection. YOLOv8n finds candidate grains. MobileNetV3 features and trained classifiers predict cultivar and visible condition.
- Results below the model-score cutoff are reported as uncertain.

## Run locally

Install the dependencies from the repository root, then start Flask.

```sh
python -m pip install -r requirements.txt
python -m flask --app app run --port 5055
```

Open http://127.0.0.1:5055. Camera access needs permission and a secure origin such as localhost or HTTPS. Use a top-down view of separated grains under even lighting.

## Evaluation

On the existing 140-image test set, the selected pipeline obtained 93.57% cultivar accuracy and 94.19% cultivar macro F1. Visible condition accuracy was 88.57%. The test set represents one capture group, and the web model was selected after reviewing these scores.

The batch detector counted correctly in 29 of 36 held-out composite images with 3–12 grains per image. The composite benchmark measures detection and counting. It does not establish field accuracy for cultivar or visible condition on mixed-grain photos.

Training scripts are included. Local experiments expect a separate data manifest and grouped splits. The training photos, annotations containing source identifiers, and project slides are kept outside this repository.

## Deployment

The repository includes a Railway Dockerfile and Vercel Flask configuration. Set the environment variable SOURCE_URL to the public repository URL to expose a corresponding-source link in the web interface. The ONNX weights and classifier files in artifacts are required at runtime.

## License

This project is released under the GNU Affero General Public License, version 3. See LICENSE.

The paddy detectors are fine-tuned from [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). The feature backbone was initialized using [Torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
