# Web app demo: python app.py, then open http://localhost:8000
# Uses ResNet-18 seed 0 with the temperature and abstain threshold chosen on validation (results/demo_settings.json).
# Only Python's built-in web server is used; the page is served on this computer only.
import base64
import io
import json
import os
import subprocess
import tempfile
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["ukulele", "violin", "kettle", "mug", "extension_cord", "headphones", "spoon", "fork"]
WEIGHTS = os.path.join(HERE, "checkpoints", "resnet18_s0.pt")
URL = "https://github.com/aidarmen/dssc5113-final/releases/download/v1.0/resnet18_s0.pt"
PORT = 8000

# the same preparation as for validation and test in project.ipynb (step 5)
prepare = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

if not os.path.exists(WEIGHTS):
    print("downloading the weights from the GitHub release")
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    urllib.request.urlretrieve(URL, WEIGHTS)
settings = json.load(open(os.path.join(HERE, "results", "demo_settings.json")))
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()


def classify(path):
    if path.lower().endswith((".heic", ".heif")):
        # Pillow cannot read iPhone HEIC photos, so convert with macOS sips first
        jpg = os.path.join(tempfile.mkdtemp(), "photo.jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", path, "--out", jpg], check=True, capture_output=True)
        path = jpg
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((400, 400))
    with torch.no_grad():
        probs = torch.softmax(model(prepare(img).unsqueeze(0))[0] / settings["temperature"], dim=0)
    return probs, img


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which object is in the photo?</title>
<style>
  body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 0; background: #f5f5f3; color: #1d1d1f; }
  main { max-width: 1040px; margin: 0 auto; padding: 32px 24px 48px; }
  h1 { font-size: 26px; margin: 0 0 8px; }
  .lead { margin: 0 0 24px; color: #555; max-width: 760px; line-height: 1.45; }
  .controls { display: flex; gap: 24px; align-items: center; flex-wrap: wrap; margin-bottom: 18px; }
  #drop { flex: 1 1 320px; border: 2px dashed #b7b7b2; border-radius: 12px; padding: 24px; text-align: center;
          background: #fff; cursor: pointer; }
  #drop.over { border-color: #2f6fde; background: #eef4ff; }
  .slider { flex: 0 1 340px; font-size: 14px; }
  .slider input { width: 100%; }
  #summary { font-size: 15px; color: #444; margin: 0 0 16px; min-height: 20px; }
  #cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 16px; }
  .card { background: #fff; border-radius: 12px; padding: 12px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08); }
  .card img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; display: block; }
  .name { font-size: 12px; color: #777; margin: 8px 0 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .answer { font-size: 20px; font-weight: 600; margin: 0 0 8px; }
  .answer.unsure { color: #a15c00; }
  .row { display: grid; grid-template-columns: 110px 1fr 52px; gap: 8px; align-items: center; font-size: 13px; margin: 4px 0; }
  .bar { height: 8px; background: #ececec; border-radius: 4px; overflow: hidden; }
  .bar div { height: 100%; background: #2f6fde; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .note { color: #777; font-size: 14px; }
</style>
</head>
<body>
<main>
<h1>Which object is in the photo?</h1>
<p class="lead">ResNet-18 trained only on web pictures of 8 objects: ukulele, violin, kettle, mug, extension cord,
headphones, spoon and fork. It answers only when its calibrated confidence reaches the threshold, otherwise it says
"unsure". The picture on each card is what the model sees.</p>
<div class="controls">
  <div id="drop">Drop photos here or click to choose (JPG, PNG, HEIC)</div>
  <input id="files" type="file" accept="image/*,.heic,.heif" multiple hidden>
  <div class="slider">
    <label for="threshold">Answer only if confidence is at least <b id="tval"></b></label>
    <input id="threshold" type="range" min="0" max="1" step="any" value="THRESHOLD">
  </div>
</div>
<p id="summary"></p>
<div id="cards"></div>
</main>
<script>
const drop = document.getElementById("drop");
const input = document.getElementById("files");
const slider = document.getElementById("threshold");
const cards = document.getElementById("cards");
const items = [];

function add(parent, tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}

function render(item, t) {
  const card = item.card;
  card.replaceChildren();
  if (item.data && item.data.image) {
    add(card, "img").src = "data:image/jpeg;base64," + item.data.image;
  }
  add(card, "div", "name", item.name);
  if (!item.data) {
    add(card, "div", "note", "thinking...");
    return;
  }
  if (item.data.error) {
    add(card, "div", "note", item.data.error);
    return;
  }
  const best = item.data.top[0];
  const sure = best[1] >= t;
  add(card, "div", sure ? "answer" : "answer unsure", sure ? best[0].replace("_", " ") : "unsure");
  for (const [name, p] of item.data.top) {
    const row = add(card, "div", "row");
    add(row, "span", "", name.replace("_", " "));
    add(add(row, "div", "bar"), "div").style.width = (p * 100) + "%";
    add(row, "span", "num", (p * 100).toFixed(1) + "%");
  }
}

function renderAll() {
  const t = parseFloat(slider.value);
  document.getElementById("tval").textContent = t.toFixed(3);
  let done = 0;
  let answered = 0;
  for (const item of items) {
    render(item, t);
    if (item.data && item.data.top) {
      done += 1;
      if (item.data.top[0][1] >= t) answered += 1;
    }
  }
  document.getElementById("summary").textContent =
    done ? "Answered " + answered + " of " + done + " photos, " + (done - answered) + " marked unsure." : "";
}

async function send(files) {
  for (const file of files) {
    const item = {name: file.name, data: null, card: document.createElement("div")};
    item.card.className = "card";
    cards.prepend(item.card);
    items.push(item);
    renderAll();
    try {
      const r = await fetch("/predict", {method: "POST", headers: {"X-Filename": encodeURIComponent(file.name)}, body: file});
      item.data = await r.json();
    } catch (e) {
      item.data = {error: "The app is not running."};
    }
    renderAll();
  }
}

drop.onclick = () => input.click();
input.onchange = () => { send([...input.files]); input.value = ""; };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); send([...e.dataTransfer.files]); };
slider.oninput = renderAll;
renderAll();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        page = PAGE.replace("THRESHOLD", str(settings["threshold"]))
        self.send(page.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        name = urllib.parse.unquote(self.headers.get("X-Filename", "photo.jpg"))
        path = os.path.join(tempfile.mkdtemp(), "upload" + os.path.splitext(name)[1].lower())
        with open(path, "wb") as f:
            f.write(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            probs, img = classify(path)
        except Exception:
            self.send(json.dumps({"error": "Could not read this file as a photo."}).encode(), "application/json")
            return
        seen = transforms.CenterCrop(224)(transforms.Resize(224)(img))
        buf = io.BytesIO()
        seen.save(buf, "JPEG", quality=85)
        top = []
        for i in probs.argsort(descending=True)[:3]:
            top.append([CLASSES[i], round(float(probs[i]), 4)])
        result = {"top": top, "image": base64.b64encode(buf.getvalue()).decode()}
        self.send(json.dumps(result).encode(), "application/json")

    def log_message(self, *args):
        # without this, every request prints a line in the terminal
        pass


print(f"web app running at http://localhost:{PORT} (press Ctrl+C to stop)", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
