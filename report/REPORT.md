---
header-includes: |
  \usepackage{titlesec}
  \titleformat{\section}{\normalfont\large\bfseries}{}{0pt}{}
  \titlespacing*{\section}{0pt}{5pt}{1pt}
  \setlength{\parskip}{3pt}
  \setlength{\parindent}{0pt}
---

\begin{center}{\Large\bfseries From web images to my phone: how much does a classifier lose, and does it know when it is unsure?}\\[2pt]
DSSC5113 Deep Learning, final project, Option A. Code and data: https://github.com/aidarmen/dssc5113-final\end{center}

# Question and hypothesis

I trained 8-class classifiers (ukulele, violin, kettle, mug, extension cord, headphones, spoon, fork) on web images
and tested them once on 273 photos I took with my phone. How much macro-F1 is lost on my photos, and can the model
tell when it is unsure? Hypotheses written before training (README, commit 82894fa): (1) fine-tuned ResNet-18 beats
a CNN trained from scratch by at least 0.20 phone macro-F1; (2) the domain drop is 0.05 to 0.15 for ResNet-18 and
larger for the scratch CNN; (3) temperature scaling lowers validation ECE, but phone photos stay overconfident;
(4) most errors are spoon/fork, kettle/mug and dim light.

# Data and split

Training data are 2,252 Wikimedia Commons images (at most 300 per class, exact duplicates removed, author and
licence of each file in data/web_sources.csv). Commons categories are noisy, so CLIP ViT-B/32 zero-shot is used as
a filter: an image is removed when another class prompt or one of 20 reject prompts from the labeling rules (person,
sheet music, food on a plate, teapot, earbuds, cello and others) beats its own class prompt by more than 0.02 cosine
similarity. It removed 550 images; I checked samples of the removals by eye. The rest is split into 1,345 train and
357 validation images with StratifiedGroupKFold. A group is all images of one uploader on one day plus
near-duplicates (dHash within 6 bits), so no group crosses the split. The test set is 273 iPhone 15 photos of one
object per class that I own, on the floor, on tables and in the kitchen, in good and dim light. 185 near-copies were
left out, GPS was removed and my reflection was blurred in 22 kettle photos. It was pushed (commit 82894fa) before
any training and never changed.

# Models, loss and training

Baseline: a small CNN trained from scratch, 4 blocks of two 3x3 convolutions with batch norm and ReLU plus 2x2
max-pooling (32, 64, 128, 256 channels), global average pooling, dropout 0.3 and a linear layer. Main model:
ResNet-18 with ImageNet weights and a new 8-way linear layer, all layers fine-tuned. Loss: cross-entropy,
L = -log softmax(z)_y, averaged over the batch. Both use AdamW (weight decay 1e-4), a cosine learning-rate schedule,
batch 32, 224x224 input and the same augmentation (random resized crop, scale 0.5 to 1, horizontal flip, colour
jitter 0.3). Scratch: lr 1e-3, 30 epochs; ResNet-18: lr 1e-4, 15 epochs. The epoch with the best validation
macro-F1 is kept. Seeds 0, 1, 2 on an Apple M4 GPU (PyTorch 2.13, MPS).

# Evaluation protocol

Epoch, temperature and threshold are all chosen on validation data. Main metric: macro-F1 (the plain mean of the 8
per-class F1 scores), mean and SD over 3 seeds. Main CI: 10,000 paired bootstrap resamples of the 273 phone photos;
both models are scored on the same resample with seed-averaged macro-F1. Domain drop (validation minus phone
macro-F1): the two sets are resampled independently. T is fitted per run on validation by minimising log-loss
(LBFGS); ECE uses 15 bins. Selective prediction (ResNet-18 seed 0, after scaling): the threshold is the lowest
confidence at which kept validation images are still at least 95% right. I chose 95% because a wrong answer is
worse than "unsure" for a user, and 19 right out of 20 is a level a person would accept.

# Results

![](examples.png){width=80%}

| Model | Val macro-F1, mean (SD) | Phone macro-F1, mean (SD) | Domain drop [95% CI] |
|---|---|---|---|
| Scratch CNN | 0.3879 (0.0073) | 0.1628 (0.044) | 0.225 [0.1676, 0.2834] |
| ResNet-18 fine-tuned | 0.8042 (0.0198) | 0.8048 (0.0211) | -0.0006 [-0.0528, 0.0514] |

Phone macro-F1, ResNet-18 minus scratch: 0.6419, 95% CI [0.5898, 0.6945], so hypothesis 1 holds by a wide margin.
The scratch CNN is close to guessing on phone photos (1 in 8 is 0.125): what it learned from 1,345 web images does
not transfer. Hypothesis 2 was wrong for ResNet-18: it did not drop at all, and the CI rules out a drop above about
0.05. My explanation, which I did not test: the web validation images are harder than my photos (people, shop
shelves and close-ups survive the filter, top row above), while my photos show one clean object on a plain surface.

Temperatures were 1.016 to 1.267, so the models were only a little overconfident (hypothesis 3 is mixed, see the negative result). For ResNet-18 seed 0, ECE fell
from 0.0422 to 0.0375 on validation and from 0.0873 to 0.051 on phone photos. The threshold 0.7487 keeps 0.6919 of
validation images at accuracy 0.9514; on phone photos it keeps 0.685 at accuracy 0.8824, against 0.7875 on all
photos. All numbers are printed by scripts/analysis.py. Caveat: the photos show one object per class, so they are
not independent and the CIs are too narrow for phone photos of other objects.

![](../results/figures/reliability.png){width=47%} ![](../results/figures/coverage.png){width=28%}

# Error analysis

ResNet-18 seed 0 made 58 errors on the 273 phone photos. I looked at each and wrote one cause in
results/failure_causes.csv: angle 21 (forks seen from the side so the prongs overlap, the mug seen from above so it
looks like a bowl), look-alike 20 (a coiled black cable read as headphones), privacy blur 5, hand in photo 5,
unclear 4, dim light 3. The top mistakes are fork -> spoon (18), mug -> spoon (11) and extension_cord -> headphones
(10). Hypothesis 4 was half right: fork/spoon and kettle/mug appear, but dim light explains only 3 errors. All 5
kettle errors are blurred photos (5 of 22 blurred wrong, 0 of 11 unblurred), but all 5 also come from one series on
the white kitchen table, so blur and background cannot be separated. I found no label errors.

![](failures_small.png){width=76%}

# Negative result

The abstain threshold chosen on validation did not transfer. It was set so that answered validation images are at
least 95% right (0.9514), but answered phone photos were only 0.8824 right. Some phone errors are very confident
(a fork called spoon at 0.96 in results/figures/failures.png), and no threshold chosen on web images catches them.
Temperature scaling did not fix this: it lowered validation ECE in 4 of 6 runs and raised it in 2 (ResNet-18 seed 1:
0.0459 to 0.059), because T minimises log-loss, not ECE, and one number cannot fix errors that depend on the view.
A threshold for a new domain has to be checked on labelled photos from that domain.

# System design

I would ship ResNet-18 in a phone app (Core ML) or behind a small web server (ONNX), repeating scripts/predict.py:
EXIF rotation, resize, the validation transform, logits divided by T, "unsure" below the threshold. I would monitor
the share of "unsure" answers, the confidence distribution against validation, and a small hand-labelled weekly
sample. A phone app needs no server; a server scales by adding copies. To update, I would label user photos (with
consent) by the README rules, retrain, refit T and the threshold on validation that includes phone photos, and test
on a fresh phone set.

# AI-use statement

I used .., I used an AI assistant for Python syntax, debugging and help with wording.
