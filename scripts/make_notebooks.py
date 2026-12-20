# Build demo.ipynb (one-cell inference demo) and project.ipynb (all the code of the project in one notebook).
# Usage: python scripts/make_notebooks.py, then run each notebook with
# jupyter nbconvert --to notebook --execute --inplace <notebook>
import json


def notebook(cells):
    out = []
    for i, (kind, text) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": text.strip("\n").splitlines(True)}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


DEMO = [
    ("markdown", """
# Inference demo

Classifies one photo with the fine-tuned ResNet-18 (seed 0) after temperature scaling. It prints the top 3 classes
and the answer, or "unsure" when the confidence is below the threshold chosen on validation data. Change the path to
any photo (JPG, PNG or iPhone HEIC), and add a number after the path to try another threshold.
`demo/new_photo.jpg` is one of my phone photos that is not in the test set.
"""),
    ("code", """
import sys
!{sys.executable} scripts/predict.py demo/new_photo.jpg
"""),
]

PROJECT = [
    ("markdown", """
# DSSC5113 final project, Option A: can you trust your model outside the lab?

Code, data and results: https://github.com/aidarmen/dssc5113-final

I taught a computer to recognise 8 everyday things: ukulele, violin, kettle, mug, extension cord, headphones, spoon
and fork. It learned only from free pictures on the internet (Wikimedia Commons). Then I tested it on 273 photos I
took myself with my phone, on my floor, tables and kitchen, in good and bad light.

Two questions:

1. How much worse does the model get on my phone photos than on internet pictures?
2. Does the model know when it is unsure, so it can say "I don't know" instead of guessing?

This notebook holds all the code of the project, in the order it was run. Every slow step (download, CLIP filter,
training, the one test evaluation) first looks for its saved result in the repository and loads it; only if the
file is missing does the same cell do the work. So the notebook runs in about a minute, gives exactly the numbers
of the report, and never evaluates the test set a second time.
"""),
    ("code", r"""
import csv
import glob
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["ukulele", "violin", "kettle", "mug", "extension_cord", "headphones", "spoon", "fork"]


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dhash(img, size=8):
    # difference hash: 64 bits saying whether each pixel is brighter than its right neighbour
    small = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(small.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


print("device:", device())
"""),
    ("markdown", """
## Step 1. Training pictures from Wikimedia Commons

For every class I list a few Commons categories, read every file in them, and download a 500 px copy. Rules:
at most 300 pictures per class, so no class is much bigger than the others; exact copies (same SHA-1) only once;
one request per second with a contact link, so I do not overload the site. For every file I save the author and
the licence, so every source is cited (data/web_sources.csv).
"""),
    ("code", r"""
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "DSSC5113-course-project/0.1 (https://github.com/aidarmen/dssc5113-final) python-urllib/3.13"}
CAP = 300
THUMB = 500  # Commons only serves its standard widths

CATEGORIES = {
    "ukulele": ["Ukulele", "Soprano ukulele", "Sopranino ukulele", "Tenor ukulele", "Baritone ukulele",
                "Plastic ukuleles", "Electric ukulele", "Pineapple ukulele", "Unidentified ukulele", "3/4 size ukuleles"],
    "violin": ["Violins", "Close-ups of violins", "Baroque violin", "Electric violins", "Fiddles",
               "Practice violins", "Violins in museums"],
    "kettle": ["Electric kettles", "Mi electic kettles", "Philips electric kettles", "Petra WK 42.09",
               "Hotel electric kettles", "Tefal KO299", "ETA electric kettles", "Stovetop kettles", "Whistling kettles"],
    "mug": ["Mugs", "Coffee mugs", "Starbucks coffee mugs", "Lavazza coffee mugs"],
    "extension_cord": ["Extension cords", "Power strips", "Power strips with extension cord", "Reel extension cords"],
    "headphones": ["Headphones", "Monitor headphones", "Circumaural headphones", "Supra-aural headphones",
                   "Noise-cancelling headphones", "Wireless headphones", "Headphones in black", "Headsets"],
    "spoon": ["Spoons", "Teaspoons", "Teaspoons of the Netherlands", "Close-up photographs of spoons"],
    "fork": ["Eating forks", "Forks", "Close-up photographs of forks"],
}


def api(params):
    time.sleep(1.0)
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(30 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Commons API kept refusing: " + url)


def files_in(category):
    titles = []
    cont = {}
    while True:
        r = api({"action": "query", "list": "categorymembers", "cmtitle": "Category:" + category,
                 "cmtype": "file", "cmlimit": 500, **cont})
        for m in r["query"]["categorymembers"]:
            if m["title"].lower().endswith((".jpg", ".jpeg", ".png")):
                titles.append(m["title"])
        if "continue" not in r:
            return titles
        cont = r["continue"]


def info(titles):
    rows = []
    for i in range(0, len(titles), 50):
        r = api({"action": "query", "titles": "|".join(titles[i:i + 50]), "prop": "imageinfo",
                 "iiprop": "url|sha1|size|user|timestamp|extmetadata", "iiurlwidth": THUMB})
        for page in r["query"]["pages"].values():
            if "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            rows.append({
                "pageid": page["pageid"],
                "title": page["title"],
                "thumb_url": ii["thumburl"],
                "page_url": ii["descriptionurl"],
                "sha1": ii["sha1"],
                "width": ii["width"],
                "height": ii["height"],
                "uploader": ii["user"],
                "upload_day": ii["timestamp"][:10],
                "author": meta.get("Artist", {}).get("value", ""),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            })
    return rows


def download(url, path):
    for attempt in range(5):
        try:
            time.sleep(1.0)
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            with open(path, "wb") as f:
                f.write(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                print("refused with", e.code, "- waiting", flush=True)
                time.sleep(30 * (attempt + 1))
                continue
            return False
        except Exception:
            time.sleep(5)
    return False


def collect_web():
    rng = random.Random(0)
    out_rows = []
    seen_sha1 = set()
    for label, cats in CATEGORIES.items():
        titles = []
        for c in cats:
            for t in files_in(c):
                if t not in titles:
                    titles.append(t)
        rows = info(titles)
        unique = []
        for row in rows:
            if row["sha1"] in seen_sha1 or min(row["width"], row["height"]) < 200:
                continue
            seen_sha1.add(row["sha1"])
            unique.append(row)
        rng.shuffle(unique)
        unique = unique[:CAP]
        os.makedirs(os.path.join("data/web", label), exist_ok=True)
        kept = 0
        for row in unique:
            path = os.path.join("data/web", label, f"{row['pageid']}.jpg")
            if os.path.exists(path) or download(row["thumb_url"], path):
                out_rows.append({"label": label, "file": path, **row})
                kept += 1
        print(label, "categories:", len(cats), "files listed:", len(titles), "downloaded:", kept, flush=True)

    with open("data/web_sources.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
"""),
    ("code", r"""
if os.path.exists("data/web_sources.csv"):
    print("already downloaded, loading data/web_sources.csv")
else:
    collect_web()
sources = list(csv.DictReader(open("data/web_sources.csv")))
for c in CLASSES:
    n = 0
    for r in sources:
        if r["label"] == c:
            n += 1
    print(c, "downloaded:", n)
print("total:", len(sources))
"""),
    ("markdown", """
## Step 2. My own phone test set

273 photos from my iPhone 15, one object of each class, on the floor, on two tables and in the kitchen, in good and
dim light. The code below turns the raw photos into the committed test set: iPhone HEIC files are converted with
macOS sips, the photo is turned upright (EXIF rotation) and made at most 1024 px, my reflection in the chrome kettle
is blurred (boxes in data/blur_boxes.csv), near-identical shots (dHash distance up to 2) are dropped, and only the
camera model and time are kept, so the GPS position is removed. The raw photos are not in the repository, so this
step loads the saved result.
"""),
    ("code", r"""
TAG_MAKE, TAG_MODEL, TAG_DATETIME = 0x010F, 0x0110, 0x0132
TAG_EXIF_IFD, TAG_DATETIME_ORIGINAL = 0x8769, 0x9003


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_photo(path, tmp):
    # Pillow cannot read HEIC, so convert those with macOS sips first (it keeps the EXIF data)
    if path.lower().endswith((".heic", ".heif")):
        jpg = os.path.join(tmp, os.path.basename(path) + ".jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", path, "--out", jpg], check=True, capture_output=True)
        path = jpg
    return Image.open(path)


def read_blur_boxes():
    # areas where I am reflected in the chrome kettle, as fractions of the upright photo
    boxes = {}
    with open("data/blur_boxes.csv") as f:
        for row in csv.DictReader(f):
            boxes[row["original"]] = [float(row[k]) for k in ["x0", "y0", "x1", "y1"]]
    return boxes


def prepare_test_set(raw):
    rows = []
    hashes = []
    boxes = read_blur_boxes()
    with tempfile.TemporaryDirectory() as tmp:
        for label in CLASSES:
            # AirDrop puts each Live Photo in its own folder (HEIC + MOV); only the still photo is used
            sources = []
            for root, dirs, names in os.walk(os.path.join(raw, label)):
                for name in names:
                    if name.lower().endswith((".heic", ".heif", ".jpg", ".jpeg", ".png")):
                        sources.append(os.path.join(root, name))
            sources.sort()
            os.makedirs(os.path.join("data/test_phone", label), exist_ok=True)
            count = 0
            for src in sources:
                name = os.path.basename(src)
                img = open_photo(src, tmp)
                exif = img.getexif()
                taken = exif.get_ifd(TAG_EXIF_IFD).get(TAG_DATETIME_ORIGINAL, exif.get(TAG_DATETIME, ""))
                make, model = exif.get(TAG_MAKE, ""), exif.get(TAG_MODEL, "")

                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((1024, 1024), Image.LANCZOS)
                stem = os.path.splitext(name)[0]
                if stem in boxes:
                    x0, y0, x1, y1 = boxes[stem]
                    area = (int(x0 * img.width), int(y0 * img.height), int(x1 * img.width), int(y1 * img.height))
                    img.paste(img.crop(area).filter(ImageFilter.GaussianBlur(15)), area[:2])

                h = dhash(img)
                twin = [r["file"] for r, other in zip(rows, hashes) if hamming(h, other) <= 2]
                if twin:
                    print("skipped near-identical photo:", src, "same as", twin[0])
                    continue

                # keep only make, model and capture time; GPS and everything else is dropped
                clean = Image.Exif()
                clean[TAG_MAKE] = make
                clean[TAG_MODEL] = model
                clean[TAG_DATETIME] = taken
                count += 1
                dst = os.path.join("data/test_phone", label, f"{label}_{count:03d}.jpg")
                img.save(dst, "JPEG", quality=90, exif=clean.tobytes())
                rows.append({"file": dst, "label": label, "sha256": sha256(dst), "original_name": name,
                             "original_sha256": sha256(src), "blurred": stem in boxes, "taken": taken,
                             "make": make, "model": model, "width": img.width, "height": img.height})
                hashes.append(h)

    with open("data/test_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if os.path.exists("data/test_manifest.csv"):
    print("test set already prepared, loading data/test_manifest.csv")
else:
    prepare_test_set("../raw_phone_photos")
test_rows = list(csv.DictReader(open("data/test_manifest.csv")))
for c in CLASSES:
    n = 0
    for r in test_rows:
        if r["label"] == c:
            n += 1
    print(c, "phone photos:", n)
print("total:", len(test_rows))
n_blurred = 0
for r in test_rows:
    if r["blurred"] == "True":
        n_blurred += 1
print("photos with my reflection blurred:", n_blurred)
"""),
    ("markdown", """
The test set was pushed to GitHub before any training and never changed. The commit history of the test files
proves it: there is only one commit, and the training results came in later commits.
"""),
    ("code", r"""
!git log --format="%h %ad %s" --date=iso -- data/test_phone data/test_manifest.csv
!git log --reverse --format="%h %ad %s" --date=iso
"""),
    ("markdown", """
## Step 3. Cleaning the web pictures with CLIP

Commons categories are messy: sheet music, shop walls, concerts, food on a plate with a small fork. CLIP is a model
that can say how well a picture matches a sentence, without any training on my classes ("zero-shot"). I compare
each picture with the 8 class sentences and 20 "reject" sentences taken from my labeling rules. If some other
sentence beats the picture's own class sentence by more than 0.02, the picture is removed, and the winning sentence
is saved as the reason. I chose 0.02 by looking at what was removed: with 0, most violins were thrown out as
"cello".
"""),
    ("code", r"""
MARGIN = 0.02

CLASS_PROMPTS = {
    "ukulele": "a photo of a ukulele",
    "violin": "a photo of a violin",
    "kettle": "a photo of a kettle",
    "mug": "a photo of a mug with a handle",
    "extension_cord": "a photo of a power strip extension cord",
    "headphones": "a photo of headphones",
    "spoon": "a photo of a spoon",
    "fork": "a photo of a fork",
}

REJECT_PROMPTS = [
    "a photo of a person",
    "a photo of people playing music on stage",
    "a photo of sheet music",
    "a diagram with text labels",
    "a drawing or painting",
    "a photo of a shop wall full of many instruments",
    "a close-up of a small part of an object",
    "a photo of a guitar",
    "a photo of a cello or double bass",
    "a photo of a banjo",
    "a photo of a teapot",
    "a photo of a samovar",
    "a photo of a drinking glass",
    "a photo of a bowl",
    "a photo of in-ear earbuds",
    "a photo of a ladle",
    "a photo of a knife",
    "a photo of food on a plate",
    "a photo of a building",
    "a page of text",
]


def as_tensor(out):
    # newer transformers return an output object instead of the (batch, 512) tensor
    return out if torch.is_tensor(out) else out.pooler_output


def clean_web():
    from transformers import CLIPModel, CLIPProcessor
    dev = device()
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    names = list(CLASS_PROMPTS.values()) + REJECT_PROMPTS
    with torch.no_grad():
        t = proc(text=names, return_tensors="pt", padding=True).to(dev)
        text = as_tensor(model.get_text_features(**t))
        text = text / text.norm(dim=1, keepdim=True)

    rows = list(csv.DictReader(open("data/web_sources.csv")))
    removed = []
    for i in range(0, len(rows), 64):
        batch = rows[i:i + 64]
        images = [Image.open(r["file"]).convert("RGB") for r in batch]
        with torch.no_grad():
            x = proc(images=images, return_tensors="pt").to(dev)
            img = as_tensor(model.get_image_features(**x))
            img = img / img.norm(dim=1, keepdim=True)
            scores = (img @ text.T).cpu()
        for r, row in zip(batch, scores):
            own = names.index(CLASS_PROMPTS[r["label"]])
            other = row.clone()
            other[own] = -1
            if other.max() - row[own] > MARGIN:
                removed.append({"file": r["file"], "label": r["label"], "reason": names[int(other.argmax())]})

    with open("data/web_removed.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "reason"])
        writer.writeheader()
        writer.writerows(removed)


if os.path.exists("data/web_removed.csv"):
    print("already cleaned, loading data/web_removed.csv")
else:
    clean_web()
removed = list(csv.DictReader(open("data/web_removed.csv")))
for c in CLASSES:
    total, out = 0, 0
    for r in sources:
        if r["label"] == c:
            total += 1
    for r in removed:
        if r["label"] == c:
            out += 1
    print(c, "downloaded:", total, "removed:", out, "kept:", total - out)
"""),
    ("markdown", """
## Step 4. Train and validation split without leakage

Train pictures are what the model learns from. Validation pictures are a practice exam: never learned from, used to
pick the best epoch, the temperature and the threshold. Pictures uploaded by the same person on the same day often
show the same object, and near-copies (dHash distance up to 6) are almost the same picture, so both are joined into
groups, and a whole group always goes to the same side. StratifiedGroupKFold keeps the class shares about the same
in both parts and puts about 1 in 5 groups into validation.
"""),
    ("code", r"""
def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def union(parent, a, b):
    parent[find(parent, a)] = find(parent, b)


def split_web():
    removed_files = set()
    for row in csv.DictReader(open("data/web_removed.csv")):
        removed_files.add(row["file"])
    rows = []
    for row in csv.DictReader(open("data/web_sources.csv")):
        if row["file"] not in removed_files:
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
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if hamming(hashes[i], hashes[j]) <= 6:
                union(parent, i, j)

    groups = [find(parent, i) for i in range(len(rows))]
    labels = [CLASSES.index(row["label"]) for row in rows]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    train_idx, val_idx = next(folds.split(np.zeros(len(rows)), labels, groups))
    split = ["train"] * len(rows)
    for i in val_idx:
        split[i] = "val"

    with open("data/splits.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "split", "group"])
        for i, row in enumerate(rows):
            writer.writerow([row["file"], row["label"], split[i], groups[i]])


if os.path.exists("data/splits.csv"):
    print("already split, loading data/splits.csv")
else:
    split_web()
splits = list(csv.DictReader(open("data/splits.csv")))
for c in CLASSES:
    n_train, n_val = 0, 0
    for r in splits:
        if r["label"] == c and r["split"] == "train":
            n_train += 1
        if r["label"] == c and r["split"] == "val":
            n_val += 1
    print(c, "train:", n_train, "val:", n_val)

train_groups, val_groups = set(), set()
for r in splits:
    if r["split"] == "train":
        train_groups.add(r["group"])
    else:
        val_groups.add(r["group"])
assert not (train_groups & val_groups)
"""),
    ("markdown", """
One random training picture and one of my phone photos per class. The web pictures are messier than my photos: a
singer holding a ukulele, a shop shelf of kettles, a fork next to a cake. The filter is not perfect.
"""),
    ("code", r"""
rng = random.Random(0)
fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
for j, c in enumerate(CLASSES):
    w, p = [], []
    for r in splits:
        if r["label"] == c and r["split"] == "train":
            w.append(r["file"])
    for r in test_rows:
        if r["label"] == c:
            p.append(r["file"])
    for i, path in enumerate([rng.choice(w), rng.choice(p)]):
        axes[i, j].imshow(ImageOps.fit(Image.open(path).convert("RGB"), (300, 300)))
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
    axes[0, j].set_title(c, fontsize=13)
axes[0, 0].set_ylabel("web (train)", fontsize=13)
axes[1, 0].set_ylabel("my phone (test)", fontsize=13)
fig.tight_layout()
plt.show()
"""),
    ("markdown", """
## Step 5. Two models

- Baseline, "scratch": a small CNN that starts from random numbers and learns only from my 1,345 web pictures.
  4 blocks, each with two 3x3 convolutions (each followed by batch norm and ReLU) and a 2x2 max-pool, with 32, 64,
  128 and 256 channels; then global average pooling, dropout 0.3 and one linear layer with 8 outputs.
- Main model, "resnet18": ResNet-18 that has already learned from ImageNet (1.2 million pictures). I replace its
  last layer with a new one for my 8 classes and fine-tune all layers.

Augmentation (only for training): a random crop of 50 to 100% of the picture, a random left-right flip and a
random change of brightness, contrast and saturation, so the model sees a slightly different picture every epoch.
For validation and test the picture is only resized and cut to the middle 224x224.
"""),
    ("code", r"""
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class ImageList(Dataset):
    def __init__(self, files, labels, transform):
        self.images = []
        for path in files:
            img = Image.open(path).convert("RGB")
            img.thumbnail((400, 400))
            self.images.append(img)
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        layers = []
        channels = [3, 32, 64, 128, 256]
        for i in range(4):
            layers += [nn.Conv2d(channels[i], channels[i + 1], 3, padding=1), nn.BatchNorm2d(channels[i + 1]),
                       nn.ReLU(), nn.Conv2d(channels[i + 1], channels[i + 1], 3, padding=1),
                       nn.BatchNorm2d(channels[i + 1]), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, pretrained=True):
    if name == "scratch":
        return SmallCNN(len(CLASSES))
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


for name in ["scratch", "resnet18"]:
    n = 0
    for p in build_model(name, pretrained=False).parameters():
        n += p.numel()
    print(name, "parameters:", n)
"""),
    ("markdown", """
## Step 6. Training

Loss: cross-entropy. The model gives 8 scores (logits); softmax turns them into probabilities; the loss is minus
the log of the probability of the right class, so it is large when the model is unsure or wrong. AdamW changes the
weights a little after every batch of 32 pictures; weight decay 1e-4 keeps the weights small; the cosine schedule
lowers the learning rate slowly to 0. After every epoch I measure macro-F1 on validation and keep the epoch with the
best score. Each model is trained 3 times with seeds 0, 1 and 2, because training from random numbers gives a
slightly different model every time.

Every run was trained once on an Apple M4 GPU and saved, so the cell below loads the saved runs. Every run, with its
exact command, is in results/experiment_log.csv, and the epoch-by-epoch output in results/train_logs/.
"""),
    ("code", r"""
CONFIGS = {
    "scratch": {"model": "scratch", "epochs": 30, "lr": 0.001, "weight_decay": 0.0001, "batch_size": 32,
                "image_size": 224},
    "resnet18": {"model": "resnet18", "epochs": 15, "lr": 0.0001, "weight_decay": 0.0001, "batch_size": 32,
                 "image_size": 224},
}
LOG = "results/experiment_log.csv"
LOG_FIELDS = ["run", "date", "model", "seed", "epochs", "lr", "weight_decay", "batch_size", "image_size",
              "best_epoch", "val_macro_f1", "val_acc", "minutes", "status", "notes", "command"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_split(name):
    files, labels = [], []
    for row in csv.DictReader(open("data/splits.csv")):
        if row["split"] == name:
            files.append(row["file"])
            labels.append(CLASSES.index(row["label"]))
    return files, labels


def predict(model, loader, dev):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            all_logits.append(model(x.to(dev)).cpu())
            all_labels.append(y)
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def save_predictions(path, files, labels, logits):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label"] + [f"logit_{c}" for c in CLASSES])
        for i in range(len(files)):
            writer.writerow([files[i], CLASSES[labels[i]]] + [round(float(v), 5) for v in logits[i]])


def write_log(row):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(cfg, seed, notes=""):
    run = f"{cfg['model']}_s{seed}"
    row = {"run": run, "date": time.strftime("%Y-%m-%d %H:%M"), "seed": seed, "notes": notes,
           "command": f"project.ipynb: train(CONFIGS['{cfg['model']}'], {seed})", **cfg}
    start = time.time()
    try:
        set_seed(seed)
        dev = device()
        train_files, train_labels = read_split("train")
        val_files, val_labels = read_split("val")
        train_set = ImageList(train_files, train_labels, train_transform(cfg["image_size"]))
        val_set = ImageList(val_files, val_labels, eval_transform(cfg["image_size"]))
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, generator=g)
        val_loader = DataLoader(val_set, batch_size=64)

        model = build_model(cfg["model"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        loss_fn = nn.CrossEntropyLoss()

        best, best_epoch = -1, 0
        os.makedirs("checkpoints", exist_ok=True)
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total = 0
            for x, y in train_loader:
                x, y = x.to(dev), y.to(dev)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(y)
            sched.step()
            logits, labels = predict(model, val_loader, dev)
            f1 = f1_score(labels, logits.argmax(1), average="macro")
            print("epoch:", epoch, "train loss:", round(total / len(train_set), 4), "val macro-F1:", round(f1, 4),
                  flush=True)
            if f1 > best:
                best, best_epoch = f1, epoch
                torch.save(model.state_dict(), f"checkpoints/{run}.pt")

        model.load_state_dict(torch.load(f"checkpoints/{run}.pt"))
        logits, labels = predict(model, val_loader, dev)
        os.makedirs("results/predictions", exist_ok=True)
        save_predictions(f"results/predictions/{run}_val.csv", val_files, labels, logits)
        row.update(best_epoch=best_epoch, val_macro_f1=round(best, 4),
                   val_acc=round(float((logits.argmax(1) == labels).mean()), 4), status="ok")
    except Exception as e:
        row.update(status="failed", notes=(notes + " " + repr(e)).strip())
        raise
    finally:
        row["minutes"] = round((time.time() - start) / 60, 1)
        write_log(row)
"""),
    ("code", r"""
log = []
if os.path.exists(LOG):
    log = list(csv.DictReader(open(LOG)))
for name in ["scratch", "resnet18"]:
    for seed in [0, 1, 2]:
        run = f"{name}_s{seed}"
        done = None
        for row in log:
            if row["run"] == run and row["status"] == "ok":
                done = row
        if done and os.path.exists(f"results/predictions/{run}_val.csv"):
            print(run, "already trained, best epoch:", done["best_epoch"], "val macro-F1:", done["val_macro_f1"],
                  "minutes:", done["minutes"])
        else:
            train(CONFIGS[name], seed)
"""),
    ("markdown", """
Validation macro-F1 after every epoch, read from the saved training output. ResNet-18 is above 0.7 after the
first epoch, because it starts from ImageNet. The scratch CNN is still going up at epoch 30, so it may be
undertrained (I cut it from 40 to 30 epochs before training to save time).
"""),
    ("code", r"""
fig, ax = plt.subplots(figsize=(7, 4))
for path in sorted(glob.glob("results/train_logs/*.txt")):
    epochs, f1s = [], []
    for line in open(path):
        if line.startswith("epoch:"):
            parts = line.split()
            epochs.append(int(parts[1]))
            f1s.append(float(parts[-1]))
    ax.plot(epochs, f1s, label=os.path.basename(path)[:-4])
ax.set_xlabel("epoch")
ax.set_ylabel("validation macro-F1")
ax.legend()
fig.tight_layout()
plt.show()
"""),
    ("markdown", """
## Step 7. The phone test set, evaluated once

After all training was finished and committed, every saved model was run once on my 273 phone photos and the
scores (logits) were saved. Everything after this point is computed from those saved files.
"""),
    ("code", r"""
def evaluate_test():
    files, labels = [], []
    for row in test_rows:
        files.append(row["file"])
        labels.append(CLASSES.index(row["label"]))
    dev = device()
    for path in sorted(glob.glob("checkpoints/*.pt")):
        run = os.path.basename(path)[:-3]
        cfg = CONFIGS[run.split("_s")[0]]
        loader = DataLoader(ImageList(files, labels, eval_transform(cfg["image_size"])), batch_size=64)
        model = build_model(cfg["model"], pretrained=False).to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
        logits, y = predict(model, loader, dev)
        save_predictions(f"results/predictions/{run}_test.csv", files, y, logits)


if glob.glob("results/predictions/*_test.csv"):
    print("the test set was already evaluated once, loading the saved predictions")
else:
    evaluate_test()
for path in sorted(glob.glob("results/predictions/*_test.csv")):
    rows = list(csv.DictReader(open(path)))
    correct = 0
    for r in rows:
        scores = [float(r[f"logit_{c}"]) for c in CLASSES]
        if CLASSES[int(np.argmax(scores))] == r["label"]:
            correct += 1
    print(os.path.basename(path)[:-9], "phone accuracy:", round(correct / len(rows), 4))
"""),
    ("markdown", """
## Step 8. Results

Macro-F1 is the main score (0 to 1). For one class, F1 combines two questions: of the photos the model called "mug",
how many really are mugs, and of the real mugs, how many did it find. Macro-F1 is the plain average over the 8
classes, so every class counts the same. I compute it by hand below; it gives the same value as sklearn.
"""),
    ("code", r"""
MODELS = ["scratch", "resnet18"]
SEEDS = [0, 1, 2]
B = 10000
TARGET_ACC = 0.95  # selective prediction: keep a photo only if validation says we are this accurate above the threshold


def load(path):
    y, logits = [], []
    for row in csv.DictReader(open(path)):
        y.append(CLASSES.index(row["label"]))
        logits.append([float(row[f"logit_{c}"]) for c in CLASSES])
    return np.array(y), np.array(logits)


def softmax(logits, t=1.0):
    z = logits / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(y, pred):
    total = 0
    for c in range(len(CLASSES)):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        if tp + fp + fn > 0:
            total += 2 * tp / (2 * tp + fp + fn)
    return total / len(CLASSES)


val, test = {}, {}
for m in MODELS:
    for s in SEEDS:
        val[m, s] = load(f"results/predictions/{m}_s{s}_val.csv")
        test[m, s] = load(f"results/predictions/{m}_s{s}_test.csv")

for m in MODELS:
    v, t = [], []
    for s in SEEDS:
        v.append(macro_f1(val[m, s][0], val[m, s][1].argmax(1)))
        t.append(macro_f1(test[m, s][0], test[m, s][1].argmax(1)))
    print(m, "val macro-F1 per seed:", [round(float(x), 4) for x in v])
    print(m, "phone macro-F1 per seed:", [round(float(x), 4) for x in t])
    print(m, "val macro-F1 mean:", round(np.mean(v), 4), "SD:", round(np.std(v, ddof=1), 4))
    print(m, "phone macro-F1 mean:", round(np.mean(t), 4), "SD:", round(np.std(t, ddof=1), 4))
"""),
    ("markdown", """
Main comparison with a confidence interval. My 273 photos are only one sample. The bootstrap draws 273 photos from
them with repeats allowed, 10,000 times, and each time scores both models on the same drawn photos (paired). The
middle 95% of the differences is the 95% CI. If it does not include 0, the difference is not luck of which photos
I took. For the domain drop (validation minus phone), the validation and phone sets are drawn independently.
"""),
    ("code", r"""
rng = np.random.default_rng(0)
y_test = test["resnet18", 0][0]
y_val = val["resnet18", 0][0]
pred_test, pred_val = {}, {}
for key in test:
    pred_test[key] = test[key][1].argmax(1)
    pred_val[key] = val[key][1].argmax(1)


def seed_mean(preds, y, m, idx):
    total = 0
    for s in SEEDS:
        total += macro_f1(y[idx], preds[m, s][idx])
    return total / len(SEEDS)


all_test = np.arange(len(y_test))
all_val = np.arange(len(y_val))
gap = seed_mean(pred_test, y_test, "resnet18", all_test) - seed_mean(pred_test, y_test, "scratch", all_test)
diffs = []
for _ in range(B):
    idx = rng.integers(0, len(y_test), len(y_test))
    diffs.append(seed_mean(pred_test, y_test, "resnet18", idx) - seed_mean(pred_test, y_test, "scratch", idx))
print("phone macro-F1 resnet18 minus scratch:", round(gap, 4))
print("95% CI:", [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])])
"""),
    ("code", r"""
for m in MODELS:
    drop = seed_mean(pred_val, y_val, m, all_val) - seed_mean(pred_test, y_test, m, all_test)
    drops = []
    for _ in range(B):
        vi = rng.integers(0, len(y_val), len(y_val))
        ti = rng.integers(0, len(y_test), len(y_test))
        drops.append(seed_mean(pred_val, y_val, m, vi) - seed_mean(pred_test, y_test, m, ti))
    print(m, "domain drop (val minus phone macro-F1):", round(drop, 4))
    print(m, "domain drop 95% CI:", [round(float(x), 4) for x in np.percentile(drops, [2.5, 97.5])])
"""),
    ("markdown", """
Calibration. If the model says "90% sure" on 100 photos, about 90 should be right. ECE is the average gap between
how sure the model is and how often it is right, over 15 confidence bins (0 is perfect). Temperature scaling divides
the 8 scores by one number T before softmax: T above 1 makes the model less sure. It never changes which class wins,
so accuracy and macro-F1 stay the same. T is chosen on validation only, by making the validation log-loss smallest.
"""),
    ("code", r"""
def fit_temperature(logits, y):
    # one number T that divides all logits; chosen to minimise the validation negative log-likelihood
    log_t = torch.zeros(1, requires_grad=True)
    x = torch.tensor(logits, dtype=torch.float32)
    target = torch.tensor(y)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_t.exp(), target)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece(probs, y, bins=15):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0
    for i in range(bins):
        inside = (conf > edges[i]) & (conf <= edges[i + 1])
        if inside.sum() > 0:
            total += inside.mean() * abs(correct[inside].mean() - conf[inside].mean())
    return total


temps = {}
for m in MODELS:
    for s in SEEDS:
        t = fit_temperature(val[m, s][1], val[m, s][0])
        temps[f"{m}_s{s}"] = t
        print(m, "seed", s, "temperature:", round(t, 3))
        print(m, "seed", s, "val ECE before:", round(ece(softmax(val[m, s][1]), val[m, s][0]), 4),
              "after:", round(ece(softmax(val[m, s][1], t), val[m, s][0]), 4))
        print(m, "seed", s, "phone ECE before:", round(ece(softmax(test[m, s][1]), test[m, s][0]), 4),
              "after:", round(ece(softmax(test[m, s][1], t), test[m, s][0]), 4))
json.dump(temps, open("results/temperature.json", "w"), indent=1)
"""),
    ("markdown", """
Reliability diagram: points on the dashed line mean honest confidence, points below it mean the model is more sure
than it should be.
"""),
    ("code", r"""
def reliability(ax, probs, y, title, bins=10):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    mids, accs = [], []
    for i in range(bins):
        inside = (conf > edges[i]) & (conf <= edges[i + 1])
        if inside.sum() > 0:
            mids.append(conf[inside].mean())
            accs.append(correct[inside].mean())
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.plot(mids, accs, "o-", label=title)


fig, axes = plt.subplots(1, 2, figsize=(9, 4))
t = temps["resnet18_s0"]
for ax, (y, logits), name in [(axes[0], val["resnet18", 0], "validation"), (axes[1], test["resnet18", 0], "phone")]:
    reliability(ax, softmax(logits), y, "before")
    reliability(ax, softmax(logits, t), y, f"after (T = {t:.2f})")
    ax.set_title(f"ResNet-18 seed 0, {name}")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.legend()
fig.tight_layout()
fig.savefig("results/figures/reliability.png", dpi=150)
plt.show()
"""),
    ("markdown", """
Selective prediction: the model answers only when its confidence is at least a threshold, otherwise it says
"unsure". Coverage is the share of photos it answers. The threshold is chosen on validation as the lowest
confidence where the answered validation pictures are still at least 95% right. I chose 95% because a wrong answer
is worse than "unsure" for a user, and 19 right out of 20 is a level a person would accept.
"""),
    ("code", r"""
def coverage_curve(probs, y):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    order = np.argsort(-conf)
    kept = np.arange(1, len(y) + 1)
    return kept / len(y), np.cumsum(correct[order]) / kept, conf[order]


y, logits = val["resnet18", 0]
cov, acc, conf = coverage_curve(softmax(logits, t), y)
ok = np.where(acc >= TARGET_ACC)[0]
threshold = conf[ok[-1]]
print("threshold chosen on validation:", round(float(threshold), 4))
for name, (y, logits) in [("val", val["resnet18", 0]), ("phone", test["resnet18", 0])]:
    p = softmax(logits, t)
    keep = p.max(1) >= threshold
    print(name, "coverage at threshold:", round(float(keep.mean()), 4),
          "accuracy on kept:", round(float((p.argmax(1)[keep] == y[keep]).mean()), 4),
          "accuracy on all:", round(float((p.argmax(1) == y).mean()), 4))
json.dump({"temperature": t, "threshold": float(threshold)}, open("results/demo_settings.json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(5, 4))
for name, (y, logits) in [("validation", val["resnet18", 0]), ("phone", test["resnet18", 0])]:
    c, a, _ = coverage_curve(softmax(logits, t), y)
    ax.plot(c, a, label=name)
ax.axhline(TARGET_ACC, color="gray", linestyle=":")
ax.set_xlabel("coverage")
ax.set_ylabel("accuracy on kept photos")
ax.set_title("ResNet-18 seed 0, after temperature scaling")
ax.legend()
fig.tight_layout()
fig.savefig("results/figures/coverage.png", dpi=150)
plt.show()
"""),
    ("markdown", """
What the numbers above say:

- ResNet-18 is far better than the scratch CNN on my phone photos: macro-F1 0.8048 against 0.1628, and the
  difference 0.6419 has a 95% CI of [0.5898, 0.6945], far from 0. The scratch CNN is close to guessing (1 in 8 is
  0.125), so on phone photos it learned almost nothing that transfers.
- ResNet-18 did not get worse on my phone photos: the domain drop is -0.0006 with CI [-0.0528, 0.0514]. I had
  predicted a drop of 0.05 to 0.15, so that prediction was wrong. The scratch CNN did drop, by 0.225.
- Temperature scaling changed little: T is between 1.016 and 1.267, and ECE went down in some runs and up in
  others (for example ResNet-18 seed 1 on validation, 0.0459 before and 0.059 after).
- Negative result: the threshold 0.7487 was chosen so that validation answers are at least 95% right (0.9514 at
  coverage 0.6919). On phone photos the answered ones are only 0.8824 right at coverage 0.685. Saying "unsure"
  helps (0.7875 on all photos), but it does not reach the target.
- One caution: the 273 photos show one object per class, so they are not independent. The real uncertainty is
  larger than the CI says.
"""),
    ("markdown", """
## Step 9. Where the model fails

I looked at every wrong answer of ResNet-18 seed 0 on my phone photos and wrote one cause for each in
results/failure_causes.csv: angle (for example a fork seen from the side or a mug from above), look-alike (the
object looks like another class, for example a coiled black cable like headphones), privacy blur (kettle photos
where I blurred my reflection), hand in photo, dim light, or unclear. The gallery shows up to 6 errors per cause;
the number under each label is the model's confidence after temperature scaling.
"""),
    ("code", r"""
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


files = []
for row in csv.DictReader(open("results/predictions/resnet18_s0_test.csv")):
    files.append(row["file"])
y, logits = test["resnet18", 0]
probs = softmax(logits, temps["resnet18_s0"])
pred = probs.argmax(1)
if not os.path.exists(CAUSES):
    with open(CAUSES, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "pred", "confidence", "cause"])
        for i in np.where(pred != y)[0]:
            writer.writerow([files[i], CLASSES[y[i]], CLASSES[pred[i]], round(float(probs[i].max()), 3), ""])
    print("errors written to", CAUSES, "- fill in the cause column, then run this cell again")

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
    for row in test_rows:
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
plt.show()
"""),
    ("markdown", """
Most mistakes are "spoon": 18 forks, 11 mugs and a few others were called spoon. Angle and look-alike explain 41
of the 58 errors; dim light, which I expected to matter most, explains only 3. All 5 kettle errors are photos with
my privacy blur, but they are also all from one series on the white kitchen table, so I cannot tell if the blur or
the table caused them. I found no label errors.
"""),
    ("markdown", """
## Step 10. Use the model on a new photo

The demo loads ResNet-18 seed 0 (downloaded from the GitHub release if it is not on disk), applies the same
preparation as for validation, divides the scores by T and says "unsure" below the threshold. Change the path to
any photo (JPG, PNG or iPhone HEIC), or give a threshold, for example predict("demo/new_photo.jpg", 0.99).
demo/new_photo.jpg is one of my phone photos that is not in the test set.
"""),
    ("code", r"""
WEIGHTS = "checkpoints/resnet18_s0.pt"
URL = "https://github.com/aidarmen/dssc5113-final/releases/download/v1.0/resnet18_s0.pt"


def predict_photo(path, threshold=None):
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


predict_photo("demo/new_photo.jpg")
"""),
]

json.dump(notebook(DEMO), open("demo.ipynb", "w"), indent=1)
json.dump(notebook(PROJECT), open("project.ipynb", "w"), indent=1)
print("written: demo.ipynb, project.ipynb")
