# All numbers and figures of the report, computed from the saved predictions only.
# Usage: python scripts/analysis.py
# Output: printed numbers, results/figures/*.png, results/temperature.json
import csv
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import CLASSES

MODELS = ["scratch", "resnet18"]
SEEDS = [0, 1, 2]
B = 10000
TARGET_ACC = 0.95  # selective prediction: keep a photo only if validation says we are this accurate above the threshold


def load(path):
    y, logits = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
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


def coverage_curve(probs, y):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    order = np.argsort(-conf)
    kept = np.arange(1, len(y) + 1)
    return kept / len(y), np.cumsum(correct[order]) / kept, conf[order]


def main():
    os.makedirs("results/figures", exist_ok=True)
    rng = np.random.default_rng(0)
    val, test = {}, {}
    for m in MODELS:
        for s in SEEDS:
            val[m, s] = load(f"results/predictions/{m}_s{s}_val.csv")
            test[m, s] = load(f"results/predictions/{m}_s{s}_test.csv")

    # 1. macro-F1 per seed, mean and spread
    for m in MODELS:
        v, t = [], []
        for s in SEEDS:
            v.append(macro_f1(val[m, s][0], val[m, s][1].argmax(1)))
            t.append(macro_f1(test[m, s][0], test[m, s][1].argmax(1)))
        print(m, "val macro-F1 per seed:", [round(float(x), 4) for x in v])
        print(m, "phone macro-F1 per seed:", [round(float(x), 4) for x in t])
        print(m, "val macro-F1 mean:", round(np.mean(v), 4), "SD:", round(np.std(v, ddof=1), 4))
        print(m, "phone macro-F1 mean:", round(np.mean(t), 4), "SD:", round(np.std(t, ddof=1), 4))

    # 2. main comparison: paired bootstrap over the same phone photos, seed-averaged macro-F1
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

    # 3. domain drop with independent resampling of the validation and phone sets
    for m in MODELS:
        drop = seed_mean(pred_val, y_val, m, all_val) - seed_mean(pred_test, y_test, m, all_test)
        drops = []
        for _ in range(B):
            vi = rng.integers(0, len(y_val), len(y_val))
            ti = rng.integers(0, len(y_test), len(y_test))
            drops.append(seed_mean(pred_val, y_val, m, vi) - seed_mean(pred_test, y_test, m, ti))
        print(m, "domain drop (val minus phone macro-F1):", round(drop, 4))
        print(m, "domain drop 95% CI:", [round(float(x), 4) for x in np.percentile(drops, [2.5, 97.5])])

    # 4. calibration: temperature fitted on validation only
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

    # 5. selective prediction: threshold chosen on validation, then applied to the phone photos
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


if __name__ == "__main__":
    main()
