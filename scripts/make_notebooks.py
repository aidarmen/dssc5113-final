# Build demo.ipynb (one-cell inference demo) and project.ipynb (all results from the saved predictions).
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
# DSSC5113 final project: can you trust your model outside the lab?

## The question in simple words

I taught a computer to recognise 8 everyday things: ukulele, violin, kettle, mug, extension cord, headphones,
spoon and fork. It learned only from free pictures on the internet (Wikimedia Commons). Internet pictures are
usually clean and well lit. Then I tested it on 273 photos I took myself with my phone, on my floor, tables and
kitchen, in good and bad light.

Two questions:

1. How much worse does the model get on my phone photos than on internet pictures?
2. Does the model know when it is unsure, so it can say "I don't know" instead of guessing?

Nothing in this notebook trains a model. It reads the saved results, so it runs in about a minute.
"""),
    ("markdown", """
## Step 1. The data

- Train: internet pictures the model learns from.
- Validation (val): other internet pictures, never learned from. I use them to pick settings, like a practice exam.
- Phone test: my own photos. Used once, at the very end, like the real exam. They were pushed to GitHub before
  any training, so nobody can say I changed them after seeing the results.

Pictures uploaded by the same person on the same day often show the same object, so they always go to the same
side (all train or all val). Otherwise the practice exam would contain pictures the model has already seen.
"""),
    ("code", """
import csv
import sys

sys.path.insert(0, "scripts")
from common import CLASSES

splits = list(csv.DictReader(open("data/splits.csv")))
test = list(csv.DictReader(open("data/test_manifest.csv")))
for c in CLASSES:
    n_train, n_val, n_test = 0, 0, 0
    for r in splits:
        if r["label"] == c and r["split"] == "train":
            n_train += 1
        if r["label"] == c and r["split"] == "val":
            n_val += 1
    for r in test:
        if r["label"] == c:
            n_test += 1
    print(c, "train:", n_train, "val:", n_val, "phone test:", n_test)
"""),
    ("markdown", """
## Step 2. Two models

- Baseline, "scratch": a small network of 8 convolution layers that starts knowing nothing (random numbers) and
  learns only from our internet pictures. Like a newborn.
- Main model, "resnet18": ResNet-18 that has already seen 1.2 million ImageNet pictures. It already knows edges,
  shapes and textures; we only adjust it to our 8 classes (fine-tuning). Like an adult learning 8 new words.

Both get the same pictures, the same picture changes during training (random crop, flip, colour change), the same
loss and the same optimizer. The loss is cross-entropy: it is large when the model gives a low probability to the
right answer, so training pushes that probability up.

Training starts from random numbers, so every run comes out a bit different. I trained each model 3 times with
seeds 0, 1 and 2 and report the average and the spread. One command trains one run, for example
`python scripts/train.py configs/resnet18.json 0`. The log below lists every run, including failed ones.
"""),
    ("code", """
for r in csv.DictReader(open("results/experiment_log.csv")):
    print(r["run"], r["status"], "best epoch:", r["best_epoch"], "val macro-F1:", r["val_macro_f1"],
          "minutes:", r["minutes"], r["notes"])
"""),
    ("markdown", """
## Step 3. How we measure

- Macro-F1 (main score, 0 to 1). For one class, F1 mixes two questions: of the photos the model called "mug",
  how many really are mugs, and of the real mugs, how many did it find. Macro-F1 is the plain average over the
  8 classes, so a rare class counts as much as a common one.
- Confidence interval (CI) by bootstrap. My 273 photos are only one sample. The computer draws 273 photos from
  them with repeats allowed, 10,000 times, and computes the result each time. The middle 95% of those results is
  the CI. If the CI of a difference does not include 0, the difference is not just luck.
- Domain drop: val macro-F1 minus phone macro-F1. For its CI, val and phone photos are drawn separately.
- Calibration. If the model says "90% sure" on 100 photos, about 90 should be right. ECE is the average gap
  between how sure it is and how often it is right (0 is perfect). The reliability diagram shows the same thing:
  points on the dashed line mean honest confidence, points below it mean overconfident.
- Temperature scaling: divide the model's scores by one number T before turning them into probabilities. T above
  1 makes the model less sure. T is chosen on validation pictures only.
- Selective prediction: the model answers only when its confidence is above a threshold, otherwise it says
  "unsure". Coverage is the share of photos it answers. The threshold is chosen on validation pictures as the
  lowest one where the answered pictures are at least 95% right.
"""),
    ("code", """
!{sys.executable} scripts/analysis.py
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
- The threshold 0.7487 was chosen so that validation answers are at least 95% right (0.9514 at coverage 0.6919).
  On phone photos the answered ones are only 0.8824 right at coverage 0.685. Saying "unsure" helps (0.7875 on
  all photos), but it does not reach the target.
- One caution: the 273 photos show one object per class, so they are not independent. The real uncertainty is
  larger than the CI says.
"""),
    ("code", """
from IPython.display import Image, display

display(Image("results/figures/reliability.png"))
display(Image("results/figures/coverage.png"))
"""),
    ("markdown", """
Reliability diagram: the dashed line is perfect honesty. Coverage curve: going left means the model answers fewer
photos but is right more often. The phone curve (orange) is below the validation curve, so on phone photos the
same confidence means less.
"""),
    ("markdown", """
## Step 4. Where the model fails

I looked at every wrong answer of the main model (seed 0) on my phone photos and wrote one cause for each in
results/failure_causes.csv: angle (unusual view, for example a fork seen from the side or a mug from above),
look-alike (the object looks like another class, for example a coiled black cable like headphones), privacy blur
(kettle photos where I blurred my reflection), hand in photo, dim light, or unclear. The figure shows up to 6
examples per cause; the number under each label is the model's confidence after temperature scaling.
"""),
    ("code", """
!{sys.executable} scripts/failures.py
display(Image("results/figures/failures.png"))
"""),
    ("markdown", """
Most mistakes are "spoon": 18 forks, 11 mugs and a few others were called spoon. Angle and look-alike explain 41
of the 58 errors; dim light, which I expected to matter most, explains only 3. All 5 kettle errors are photos with
my privacy blur, but they are also all from one series on the white kitchen table, so I cannot tell if the blur or
the table caused them. I found no label errors.
"""),
    ("markdown", """
## Step 5. Use the model on one photo

Change the path to any photo. Add a number after it to try another threshold, for example `... new_photo.jpg 0.9`.
"""),
    ("code", """
!{sys.executable} scripts/predict.py demo/new_photo.jpg
"""),
]

json.dump(notebook(DEMO), open("demo.ipynb", "w"), indent=1)
json.dump(notebook(PROJECT), open("project.ipynb", "w"), indent=1)
print("written: demo.ipynb, project.ipynb")
