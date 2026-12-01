"""Export the frozen ResNet50 feature backbone inside the D-drive workspace."""
import os
import sys

from train import ROOT

os.environ["TORCH_HOME"] = str(ROOT / ".runtime/torch")
sys.path.append(str(ROOT / ".runtime/onnx"))

import cv2
import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval()
    sample = torch.rand(1, 3, 160, 160)
    path = ROOT / "artifacts/resnet50-embedding.onnx"
    torch.onnx.export(model, sample, str(path), opset_version=13, dynamo=False)
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setInput(sample.numpy())
    with torch.inference_mode():
        np.testing.assert_allclose(net.forward(), model(sample).numpy(), rtol=0.002, atol=0.0002)
    print(path)


if __name__ == "__main__":
    main()
