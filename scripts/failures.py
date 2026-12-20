# Failure gallery for the main model (ResNet-18, seed 0) on the phone photos.
# Usage: python scripts/failures.py
# First run: writes results/failure_causes.csv with an empty cause column, to be filled by hand after looking at
# each photo (light, angle, background, look-alike, label error). Second run: draws the gallery grouped by cause.
import csv
import json
import os

import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis import load, softmax
from common import CLASSES

CAUSES = "results/failure_causes.csv"


def main():
    t = json.load(open("results/temperature.json"))["resnet18_s0"]
    files = []
    with open("results/predictions/resnet18_s0_test.csv") as f:
        for row in csv.DictReader(f):
            files.append(row["file"])
    y, logits = load("results/predictions/resnet18_s0_test.csv")
    probs = softmax(logits, t)
    pred = probs.argmax(1)

    if not os.path.exists(CAUSES):
        with open(CAUSES, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "true", "pred", "confidence", "cause"])
            for i in np.where(pred != y)[0]:
                writer.writerow([files[i], CLASSES[y[i]], CLASSES[pred[i]], round(float(probs[i].max()), 3), ""])
        print("errors written to", CAUSES, "- fill in the cause column, then run again")
        return

    rows = list(csv.DictReader(open(CAUSES)))
    groups = {}
    for row in rows:
        groups.setdefault(row["cause"], []).append(row)
    for cause in groups:
        print(cause, len(groups[cause]))

    cols = 6
    n_rows = 0
    for cause in groups:
        n_rows += (len(groups[cause]) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 2, n_rows * 2.3))
    axes = np.array(axes).reshape(n_rows, cols)
    r = 0
    for cause in groups:
        items = groups[cause]
        for k in range(0, len(items), cols):
            for c in range(cols):
                ax = axes[r, c]
                ax.axis("off")
                if k + c < len(items):
                    row = items[k + c]
                    ax.imshow(ImageOps.exif_transpose(Image.open(row["file"])))
                    ax.set_title(f"{row['true']} -> {row['pred']}\n{row['confidence']}", fontsize=8)
            axes[r, 0].text(-0.15, 0.5, cause, transform=axes[r, 0].transAxes, rotation=90, ha="right",
                            va="center", fontsize=10)
            r += 1
    fig.tight_layout()
    fig.savefig("results/figures/failures.png", dpi=120)


if __name__ == "__main__":
    main()
