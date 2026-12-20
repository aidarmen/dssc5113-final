# Turn my raw phone photos into the committed test set.
# Usage: python scripts/prepare_test_set.py ../raw_phone_photos
# Input:  <raw>/<class>/<any photo file> (HEIC, JPG or PNG straight from the phone)
# Output: data/test_phone/<class>/<class>_NNN.jpg and data/test_manifest.csv
import csv
import hashlib
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageFilter, ImageOps

from common import CLASSES, dhash, hamming

OUT = "data/test_phone"
MAX_SIDE = 1024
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
    # areas where the photographer is reflected in the chrome kettle, as fractions of the upright photo
    boxes = {}
    with open("data/blur_boxes.csv") as f:
        for row in csv.DictReader(f):
            boxes[row["original"]] = [float(row[k]) for k in ["x0", "y0", "x1", "y1"]]
    return boxes


def main(raw):
    rows = []
    hashes = []
    boxes = read_blur_boxes()
    with tempfile.TemporaryDirectory() as tmp:
        for label in CLASSES:
            folder = os.path.join(raw, label)
            # AirDrop with "All Photos Data" puts each Live Photo in its own folder (HEIC + MOV); only the still is used
            sources = []
            for root, dirs, names in os.walk(folder):
                for name in names:
                    if name.lower().endswith((".heic", ".heif", ".jpg", ".jpeg", ".png")):
                        sources.append(os.path.join(root, name))
            sources.sort()
            os.makedirs(os.path.join(OUT, label), exist_ok=True)
            count = 0
            for src in sources:
                name = os.path.basename(src)
                img = open_photo(src, tmp)
                exif = img.getexif()
                taken = exif.get_ifd(TAG_EXIF_IFD).get(TAG_DATETIME_ORIGINAL, exif.get(TAG_DATETIME, ""))
                make, model = exif.get(TAG_MAKE, ""), exif.get(TAG_MODEL, "")

                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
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
                dst = os.path.join(OUT, label, f"{label}_{count:03d}.jpg")
                img.save(dst, "JPEG", quality=90, exif=clean.tobytes())
                rows.append({"file": dst, "label": label, "sha256": sha256(dst), "original_name": name,
                             "original_sha256": sha256(src), "blurred": stem in boxes, "taken": taken, "make": make, "model": model,
                             "width": img.width, "height": img.height})
                hashes.append(h)
            print(label, count)

    with open("data/test_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("total:", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
