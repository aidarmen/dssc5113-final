# Remove web images that break the labeling rules, using CLIP zero-shot as a filter.
# Usage: HF_HUB_OFFLINE=1 python scripts/clean_web.py
# Output: data/web_removed.csv (file, label, reason). An image is removed when some other prompt below matches it
# better than the prompt of its own class by more than MARGIN (cosine similarity). The winning prompt is the reason.
import csv

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from common import CLASSES, device

MODEL = "openai/clip-vit-base-patch32"
# chosen by looking at what was removed in the ukulele and violin folders: with 0 most violins were thrown out as
# "cello", with 0.02 the removed images are mostly sheet music, labels, shops and concerts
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

# things the labeling rules in the README exclude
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


def main():
    dev = device()
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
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

    for c in CLASSES:
        total, out = 0, 0
        for r in rows:
            if r["label"] == c:
                total += 1
        for r in removed:
            if r["label"] == c:
                out += 1
        print(c, "downloaded:", total, "removed:", out, "kept:", total - out)


if __name__ == "__main__":
    main()
