# Figures for the report and slides, made from the files in the repository.
# Usage: python report/make_figures.py (from any folder); saves the two PNGs next to this script
import csv
import os
import random

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, ".."))
CLASSES = ["ukulele", "violin", "kettle", "mug", "extension_cord", "headphones", "spoon", "fork"]


def spread(items):
    # one example of each kind of mistake (true -> pred) first, same as in project.ipynb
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


rng = random.Random(0)
web = list(csv.DictReader(open("data/splits.csv")))
phone = list(csv.DictReader(open("data/test_manifest.csv")))

fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
for j, c in enumerate(CLASSES):
    w = []
    for r in web:
        if r["label"] == c and r["split"] == "train":
            w.append(r["file"])
    p = []
    for r in phone:
        if r["label"] == c:
            p.append(r["file"])
    for i, path in enumerate([rng.choice(w), rng.choice(p)]):
        img = ImageOps.fit(Image.open(path).convert("RGB"), (300, 300))
        axes[i, j].imshow(img)
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
    axes[0, j].set_title(c, fontsize=13)
axes[0, 0].set_ylabel("web (train)", fontsize=13)
axes[1, 0].set_ylabel("my phone (test)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "examples.png"), dpi=110)
print("saved: examples.png")

# compact failure figure for the report: 2 errors for each cause, causes as columns
rows = list(csv.DictReader(open("results/failure_causes.csv")))
groups = {}
for r in rows:
    groups.setdefault(r["cause"], []).append(r)
order = sorted(groups, key=lambda cause: len(groups[cause]), reverse=True)
fig, axes = plt.subplots(2, len(order), figsize=(2.2 * len(order), 5.2))
for j, cause in enumerate(order):
    items = spread(groups[cause])
    axes[0, j].set_title(f"{cause} ({len(items)})", fontsize=12)
    for i in range(2):
        r = items[i]
        axes[i, j].imshow(ImageOps.fit(Image.open(r["file"]).convert("RGB"), (300, 300)))
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
        axes[i, j].set_xlabel(f"{r['true']} -> {r['pred']} {r['confidence']}", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "failures_small.png"), dpi=130)
print("saved: failures_small.png")
