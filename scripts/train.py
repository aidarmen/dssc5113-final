# Train one model on the web train split and keep the epoch with the best validation macro-F1.
# Usage: python scripts/train.py configs/resnet18.json 0
# Output: checkpoints/<run>.pt, results/predictions/<run>_val.csv, one row in results/experiment_log.csv
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from common import CLASSES, ImageList, build_model, device, eval_transform, train_transform

LOG = "results/experiment_log.csv"
LOG_FIELDS = ["run", "date", "model", "seed", "epochs", "lr", "weight_decay", "batch_size", "image_size",
              "best_epoch", "val_macro_f1", "val_acc", "minutes", "status", "notes", "command"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_split(name):
    files, labels = [], []
    with open("data/splits.csv") as f:
        for row in csv.DictReader(f):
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


def write_log(row):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def main(config_path, seed, notes=""):
    cfg = json.load(open(config_path))
    run = f"{cfg['model']}_s{seed}"
    row = {"run": run, "date": time.strftime("%Y-%m-%d %H:%M"), "seed": seed, "notes": notes,
           "command": f"python scripts/train.py {config_path} {seed}", **cfg}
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
    print("best epoch:", best_epoch)
    print("best val macro-F1:", round(best, 4))


def save_predictions(path, files, labels, logits):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label"] + [f"logit_{c}" for c in CLASSES])
        for i in range(len(files)):
            writer.writerow([files[i], CLASSES[labels[i]]] + [round(float(v), 5) for v in logits[i]])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), " ".join(sys.argv[3:]))
