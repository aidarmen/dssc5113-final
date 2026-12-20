# Download the training images from Wikimedia Commons, with author and licence for every file.
# Usage: python scripts/collect_web.py
# Output: data/web/<class>/<id>.jpg and data/web_sources.csv
import csv
import json
import os
import random
import time
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "DSSC5113-course-project/0.1 (https://github.com/aidarmen/dssc5113-final) python-urllib/3.13"}
OUT = "data/web"
CAP = 300          # at most this many files per class, to limit class imbalance
THUMB = 500        # 500 px wide thumbnail; Commons only serves its standard widths
SEED = 0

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


def main():
    rng = random.Random(SEED)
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
        os.makedirs(os.path.join(OUT, label), exist_ok=True)
        kept = 0
        for row in unique:
            path = os.path.join(OUT, label, f"{row['pageid']}.jpg")
            if os.path.exists(path) or download(row["thumb_url"], path):
                out_rows.append({"label": label, "file": path, **row})
                kept += 1
        print(label, "categories:", len(cats), "files listed:", len(titles), "downloaded:", kept, flush=True)

    with open("data/web_sources.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print("total:", len(out_rows))


if __name__ == "__main__":
    main()
