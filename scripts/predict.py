# Inference demo: classify one photo, or say "unsure" when the calibrated confidence is below the threshold.
# Usage: python scripts/predict.py path/to/photo.jpg
import json
import os
import sys
import urllib.request

import torch
from PIL import Image, ImageOps

from common import CLASSES, build_model, eval_transform

WEIGHTS = "checkpoints/resnet18_s0.pt"
URL = "https://github.com/aidarmen/dssc5113-final/releases/download/v1.0/resnet18_s0.pt"


def main(path):
    if not os.path.exists(WEIGHTS):
        os.makedirs("checkpoints", exist_ok=True)
        urllib.request.urlretrieve(URL, WEIGHTS)
    settings = json.load(open("results/demo_settings.json"))

    model = build_model("resnet18", pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((400, 400))
    x = eval_transform(224)(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0] / settings["temperature"], dim=0)

    top = probs.argsort(descending=True)[:3]
    for i in top:
        print(CLASSES[i], round(float(probs[i]), 3))
    if probs.max() >= settings["threshold"]:
        print("answer:", CLASSES[top[0]])
    else:
        print("answer: unsure, confidence below", round(settings["threshold"], 3))


if __name__ == "__main__":
    main(sys.argv[1])
