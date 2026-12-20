# Split the web images into train and validation without leakage.
# Usage: python scripts/split_web.py
# Output: data/splits.csv with columns file, label, split, group
import csv

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASSES, dhash, hamming

NEAR = 6           # dhash distance at or below this counts as a near-duplicate
SEED = 0


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def union(parent, a, b):
    parent[find(parent, a)] = find(parent, b)


def main():
    removed = set()
    with open("data/web_removed.csv") as f:
        for row in csv.DictReader(f):
            removed.add(row["file"])

    rows = []
    with open("data/web_sources.csv") as f:
        for row in csv.DictReader(f):
            if row["file"] not in removed:
                rows.append(row)

    # same uploader on the same day usually means the same object, so those photos form one group
    parent = list(range(len(rows)))
    first = {}
    for i, row in enumerate(rows):
        key = (row["uploader"], row["upload_day"])
        if key in first:
            union(parent, i, first[key])
        else:
            first[key] = i

    hashes = []
    for row in rows:
        hashes.append(dhash(Image.open(row["file"])))
    pairs = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if hamming(hashes[i], hashes[j]) <= NEAR:
                union(parent, i, j)
                pairs += 1
    print("near-duplicate pairs:", pairs)

    groups = [find(parent, i) for i in range(len(rows))]
    labels = [CLASSES.index(row["label"]) for row in rows]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(folds.split(np.zeros(len(rows)), labels, groups))

    split = ["train"] * len(rows)
    for i in val_idx:
        split[i] = "val"

    with open("data/splits.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "split", "group"])
        for i, row in enumerate(rows):
            writer.writerow([row["file"], row["label"], split[i], groups[i]])

    for name in CLASSES:
        n_train, n_val = 0, 0
        for i, row in enumerate(rows):
            if row["label"] == name:
                if split[i] == "train":
                    n_train += 1
                else:
                    n_val += 1
        print(name, "train:", n_train, "val:", n_val)

    train_groups = set(groups[i] for i in train_idx)
    val_groups = set(groups[i] for i in val_idx)
    assert not (train_groups & val_groups)


if __name__ == "__main__":
    main()
