# Inference demo: classify one photo, or say "unsure" when the calibrated confidence is below the threshold.
# Usage: python scripts/predict.py path/to/photo.jpg [threshold]
# The threshold is optional; without it the one chosen on validation data (results/demo_settings.json) is used.
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

import torch
from PIL import Image, ImageOps

from common import CLASSES, build_model, eval_transform

WEIGHTS = "checkpoints/resnet18_s0.pt"
URL = "https://github.com/aidarmen/dssc5113-final/releases/download/v1.0/resnet18_s0.pt"


def main(path, threshold=None):
    if not os.path.exists(WEIGHTS):
        os.makedirs("checkpoints", exist_ok=True)
        urllib.request.urlretrieve(URL, WEIGHTS)
    settings = json.load(open("results/demo_settings.json"))
    if threshold is None:
        threshold = settings["threshold"]

    model = build_model("resnet18", pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    if path.lower().endswith((".heic", ".heif")):
        # Pillow cannot read iPhone HEIC photos, so convert with macOS sips first
        jpg = os.path.join(tempfile.mkdtemp(), "photo.jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", path, "--out", jpg], check=True, capture_output=True)
        path = jpg
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((400, 400))
    x = eval_transform(224)(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0] / settings["temperature"], dim=0)

    top = probs.argsort(descending=True)[:3]
    for i in top:
        print(CLASSES[i], round(float(probs[i]), 3))
    if probs.max() >= threshold:
        print("answer:", CLASSES[top[0]])
    else:
        print("answer: unsure, confidence below", round(threshold, 3))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        main(sys.argv[1], float(sys.argv[2]))
    else:
        main(sys.argv[1])
