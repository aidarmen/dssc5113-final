# Run every trained model on my phone test set, once, and save the logits.
# Usage: python scripts/evaluate_test.py
# Output: results/predictions/<run>_test.csv for every checkpoint in checkpoints/
import csv
import glob
import json
import os

import torch
from torch.utils.data import DataLoader

from common import CLASSES, ImageList, build_model, device, eval_transform
from train import predict, save_predictions


def main():
    done = glob.glob("results/predictions/*_test.csv")
    assert not done, "the test set was already evaluated; it is evaluated once"

    files, labels = [], []
    with open("data/test_manifest.csv") as f:
        for row in csv.DictReader(f):
            files.append(row["file"])
            labels.append(CLASSES.index(row["label"]))

    dev = device()
    for path in sorted(glob.glob("checkpoints/*.pt")):
        run = os.path.basename(path)[:-3]
        cfg = json.load(open(f"configs/{run.split('_s')[0]}.json"))
        loader = DataLoader(ImageList(files, labels, eval_transform(cfg["image_size"])), batch_size=64)
        model = build_model(cfg["model"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
        logits, y = predict(model, loader, dev)
        save_predictions(f"results/predictions/{run}_test.csv", files, y, logits)
        print(run, "phone accuracy:", round(float((logits.argmax(1) == y).mean()), 4))


if __name__ == "__main__":
    main()
