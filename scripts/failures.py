# Failure gallery for the main model (ResNet-18, seed 0) on the phone photos.
# Usage: python scripts/failures.py
# First run: writes results/failure_causes.csv with an empty cause column, to be filled by hand after looking at
# each photo (look-alike, angle, hand in photo, dim light, privacy blur, unclear). Second run: prints the counts and
# draws the gallery, one row per cause with up to 6 examples (all errors are listed in the csv).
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


def spread(items):
    # one example of each kind of mistake (true -> pred) first, so a row does not show the same mistake 6 times
    out = []
    left = list(items)
    while left:
        seen = []
        for row in list(left):
            pair = (row["true"], row["pred"])
            if pair not in seen:
                seen.append(pair)
                out.append(row)
                left.remove(row)
    return out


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
    pairs = {}
    groups = {}
    for row in rows:
        pair = row["true"] + " -> " + row["pred"]
        pairs[pair] = pairs.get(pair, 0) + 1
        groups.setdefault(row["cause"], []).append(row)
    print("errors:", len(rows))
    for pair in sorted(pairs, key=pairs.get, reverse=True):
        print(pair, pairs[pair])
    order = sorted(groups, key=lambda cause: len(groups[cause]), reverse=True)
    for cause in order:
        print("cause", cause, len(groups[cause]))

    # are the kettle errors the photos where I blurred my reflection?
    wrong = set()
    for row in rows:
        wrong.add(row["file"])
    for blurred in ["True", "False"]:
        n, e = 0, 0
        for row in csv.DictReader(open("data/test_manifest.csv")):
            if row["label"] == "kettle" and row["blurred"] == blurred:
                n += 1
                if row["file"] in wrong:
                    e += 1
        print("kettle photos with blurred =", blurred, "errors:", e, "of", n)

    cols = 6
    fig, axes = plt.subplots(len(order), cols, figsize=(cols * 2, len(order) * 2.3))
    for r, cause in enumerate(order):
        items = spread(groups[cause])
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(items):
                row = items[c]
                ax.imshow(ImageOps.fit(Image.open(row["file"]), (300, 300)))
                ax.set_title(f"{row['true']} -> {row['pred']}\n{row['confidence']}", fontsize=8)
        axes[r, 0].text(-0.15, 0.5, f"{cause} ({len(items)})", transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/figures/failures.png", dpi=120)


if __name__ == "__main__":
    main()
