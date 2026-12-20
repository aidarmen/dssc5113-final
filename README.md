# DSSC5113 final project, Option A: can you trust your model outside the lab?

## Research question

How much macro-F1 does an 8-class classifier of everyday objects trained on web images lose on my own phone
photos, and can it tell when it is unsure?

## Hypothesis (written before any training)

1. A fine-tuned ImageNet-pretrained ResNet-18 will reach a clearly higher phone-photo macro-F1 than a small CNN
   trained from scratch on the same web images (I expect a gap of at least 0.20).
2. Both models will lose macro-F1 when moving from the web validation split to my phone photos. I expect a drop of
   about 0.05 to 0.15 for the fine-tuned model and a larger drop for the from-scratch model.
3. Temperature scaling fitted on validation data will lower the ECE on validation, but the phone photos will stay
   worse calibrated (overconfident), because the temperature is fitted on a different distribution.
4. The most common phone errors will be the look-alike pairs spoon/fork and kettle/mug, and photos in dim light.

## Classes

| Label | What counts |
|---|---|
| `ukulele` | any ukulele (soprano, concert, tenor, baritone) |
| `violin` | violin or viola (they cannot be told apart from a photo), with or without bow |
| `kettle` | electric or stovetop kettle for boiling water |
| `mug` | a drinking cup with a handle, any size or material |
| `extension_cord` | a power strip with sockets and a cable, or an extension cable on a reel |
| `headphones` | over-ear or on-ear headphones or a headset with a headband |
| `spoon` | an eating spoon (teaspoon, tablespoon, dessert spoon) |
| `fork` | an eating fork (table fork, dessert fork) |

## Labeling rules

- One image gets exactly one label: the class of the main object, the one that is largest and in focus.
- An image is labeled only if a person can name the class from the image alone, without context.
- Ambiguous cases:
  - two objects of different classes at a similar size (for example a fork and a spoon side by side): excluded;
  - a spoon standing in a mug: labeled `mug` if the mug is the main object, otherwise excluded;
  - teapot, samovar, coffee pot: not a kettle, excluded;
  - cup without a handle, glass, bowl: not a mug, excluded;
  - phone charger or a single plug without sockets: not an extension cord, excluded;
  - in-ear earbuds: not headphones, excluded;
  - ladle, serving spoon, spatula: not a spoon, excluded;
  - serving fork, pitchfork, carving fork: not a fork, excluded;
  - guitar, banjo-ukulele, guitalele: not a ukulele, excluded;
  - cello, double bass: not a violin, excluded;
  - drawings, diagrams, icons, adverts and photos where a person is the main subject: excluded.
- Labeled examples are listed in `data/label_examples.md`.

## Data

### Training and validation: public web images

- Source: Wikimedia Commons, downloaded through the official API (project.ipynb, step 1) at a polite rate
  (one request per second, with the repository link as contact in the User-Agent, as the Wikimedia policy asks).
  Every file is listed in `data/web_sources.csv` with its page URL, author and licence (all Commons files are
  under free licences such as CC BY, CC BY-SA or public domain).
- Only the Commons categories listed in step 1 of `project.ipynb` are used. Categories about people, art, diagrams,
  sounds and look-alike objects are left out on purpose.
- At most 300 images per class. Exact duplicates are removed by SHA-1.
- Commons categories are noisy (sheet music, shop walls, concerts, diagrams, close-ups of parts, look-alike
  instruments). Step 3 of `project.ipynb` uses CLIP ViT-B/32 zero-shot as a filter: each image is compared with the
  8 class prompts and 20 reject prompts taken from the labeling rules (person, sheet music, diagram, drawing, shop
  wall, close-up, guitar, cello, teapot, earbuds, ...). An image is removed when another prompt beats its own
  class prompt by more than 0.02 in cosine similarity. I picked 0.02 by looking at the removed ukulele and violin
  images: with 0, most violins were thrown out as "cello". Every removed file is in `data/web_removed.csv` with
  the winning prompt as the reason. The filter is not perfect: some good images are lost and some noisy ones stay,
  so the training labels are noisier than the test labels.
- Some Commons images show people (for example musicians holding an instrument). They are public, freely licensed
  photos, used only for training and cited with author and licence in `data/web_sources.csv`; most of them were
  removed from training by the filter ("a photo of a person").

### Test: my own phone photos

- Every test photo was taken by me with my phone for this project, in different light, angles, backgrounds and
  distances. The test set never contains web images or synthetic images.
- Step 2 of `project.ipynb` converts the originals to JPEG, rotates them upright, resizes them to at most
  1024 px, and keeps only the camera make, model and capture time in the EXIF data. GPS location is removed for
  privacy. The originals with full metadata stay on my phone and laptop for the defense.
- `data/test_manifest.csv` records the SHA-256 of every test file and of its original.
- The test set was pushed before any training. Later I rewrote the git history to remove my name from old commits;
  that changed every commit hash but not the files. The test folder has the same tree hash, d4640fe, before and
  after (`git rev-parse --short HEAD:data/test_phone`, printed in step 2).
- All 273 photos were taken on 2026-12-20 with an iPhone 15. Each class is one object I own (one ukulele, one
  violin, one kettle, and so on), photographed in four settings: a light herringbone wood floor in daylight, a
  brown wood table in daylight (some photos with the object in my hand), a dark wood table in dim light, and a
  white marble kitchen table under ceiling lamps with other kitchen items behind. Angles vary from top-down to
  eye level.
- I took 458 photos. In each class the first series was top-down on the floor where only the rotation changes, so
  those are near-copies. I kept 4 to 8 evenly spaced shots from each such series and left the other 185 out of the
  test set before any training. Then step 2 drops any pair whose perceptual hash differs by 2 bits
  or less.

| Class | Photos |
|---|---|
| ukulele | 32 |
| violin | 34 |
| kettle | 33 |
| mug | 34 |
| extension_cord | 37 |
| headphones | 40 |
| spoon | 32 |
| fork | 31 |
| total | 273 |

- Privacy: the chrome kettle reflects me holding the phone. In 22 kettle photos that area is blurred
  (Gaussian blur, radius 15 px); the boxes are listed in `data/blur_boxes.csv` and marked in the manifest column
  `blurred`. In spoon_023 and spoon_024 the spoon shows a tiny, distorted reflection of me holding the phone, not
  recognizable. No other photo shows a person, a document or a readable screen.
- Limitation: one object per class means the phone test measures a change of camera, light and background, not a
  change of object design. The bootstrap resamples photos, so its CI does not cover other ukuleles or kettles.
- The test set is committed before any model is trained and is never changed afterwards.

## Splits and leakage

- Web images are split 80/20 into train and validation, stratified by class. Images uploaded by the same Commons
  user on the same day often show the same object, so the split keeps each (uploader, day) group in one split.
- Near-duplicates are found with a perceptual hash; any near-duplicate pair is kept in the same split.
- The test set is only my own photos, so no image can be shared with train or validation.
- Result of the split (step 4 of `project.ipynb`): 58 near-duplicate pairs (dHash distance up to 6 bits) joined into groups;
  1,345 train and 357 validation images. The split is stratified by class but whole groups move together, so
  the class shares differ a little (ukulele has one large group, which puts 69 of its 249 images in validation).

| Class | Downloaded | Removed by filter | Train | Val | Phone test |
|---|---|---|---|---|---|
| ukulele | 300 | 51 | 180 | 69 | 32 |
| violin | 300 | 93 | 166 | 41 | 34 |
| kettle | 235 | 48 | 150 | 37 | 33 |
| mug | 300 | 45 | 204 | 51 | 34 |
| extension_cord | 217 | 33 | 148 | 36 | 37 |
| headphones | 300 | 66 | 188 | 46 | 40 |
| spoon | 300 | 79 | 177 | 44 | 32 |
| fork | 300 | 135 | 132 | 33 | 31 |
| total | 2,252 | 550 | 1,345 | 357 | 273 |
- All model, threshold and temperature choices are made on validation data. The test set is evaluated once,
  at the end. One exception: the 100-epoch baseline was evaluated in a second evaluation (see Results).

## Planned experiments

| Step | What |
|---|---|
| Baseline | small CNN trained from scratch on the web train split |
| Main model | ResNet-18 pretrained on ImageNet, fine-tuned on the same split |
| Seeds | 3 seeds for each model |
| Main metric | macro-F1 on the phone test set; mean and spread over seeds |
| Main CI | paired bootstrap over the same phone photos for fine-tuned minus scratch |
| Domain drop | validation macro-F1 minus phone macro-F1, one 95% CI with the two sets resampled independently |
| Calibration | reliability diagram and ECE before and after temperature scaling fitted on validation |
| Selective prediction | coverage against accuracy, threshold chosen on validation |
| Failure gallery | at least 12 phone errors grouped by cause |

## Results

All numbers are printed in steps 6 to 9 of `project.ipynb`. ResNet-18 was evaluated on the phone set once (step 7,
commit d8c61d9), after all planned training was committed (commit 23b57df). The baseline below is the scratch CNN
trained for 100 epochs. It was trained after that first evaluation, so its phone predictions come from a second
evaluation (commit 228005b), made after I had seen the first results; see the experiment log.

| Model | Val macro-F1, mean (SD) | Phone macro-F1, mean (SD) | Domain drop [95% CI] |
|---|---|---|---|
| Scratch CNN, 100 epochs | 0.5254 (0.0047) | 0.3193 (0.0281) | 0.2061 [0.1449, 0.2685] |
| ResNet-18 fine-tuned | 0.8042 (0.0198) | 0.8048 (0.0211) | -0.0006 [-0.0528, 0.0514] |

- Phone macro-F1, ResNet-18 minus scratch (paired bootstrap, 10,000 resamples): 0.4855, 95% CI [0.4339, 0.5376].
- Temperature scaling (T fitted on validation, 1.046 to 1.304): ECE went down in some runs and up in others (step 8).
  ResNet-18 seed 0: validation ECE 0.0422 to 0.0375, phone ECE 0.0873 to 0.051.
- Selective prediction (ResNet-18 seed 0): threshold 0.7487, chosen on validation as the lowest confidence where
  the kept validation images are at least 95% right (0.9514 at coverage 0.6919). On phone photos: coverage 0.685,
  accuracy on kept photos 0.8824 (95% CI [0.8342, 0.9267]), against 0.7875 on all photos. The validation numbers are
  a bit optimistic, because the same validation images chose the best epoch and the threshold.
- Failure gallery: `results/figures/failures.png`; all 58 phone errors of ResNet-18 seed 0 with a cause are in
  `results/failure_causes.csv` (angle 21, look-alike 20, privacy blur 5, hand in photo 5, unclear 4, dim light 3).
- Spoon bias: 31 of the 58 errors are a wrong spoon answer (62 spoon answers for 32 real spoons on phone photos,
  44 for 44 on validation).

Hypotheses: (1) holds; (2) is wrong for ResNet-18, which shows no measurable drop (the CI still allows up to about
0.05); it holds for the scratch CNN; (3) is half right, after scaling phone ECE stays above validation ECE in 6 of 6
runs, but scaling did not lower ECE in every run and ResNet-18 is not overconfident on phone photos in every run; (4) partly: fork -> spoon (18) and kettle -> mug (5) appear, dim light explains only 3 errors, and
mug -> spoon (11) and extension_cord -> headphones (10) were not expected.

Limitations: the phone set has one object per class, so its photos are not independent and the CIs above are too
narrow for "any phone photo of these classes". The baseline's phone numbers come from a second test evaluation.

## Experiment log

`results/experiment_log.csv` has one row per training run with the command that started it. The first 6 runs
were started from `scripts/train.py`, which has the same code as the `train` function in step 6 of `project.ipynb`;
the 3 scratch_100 runs were started from that function in the notebook. The separate scripts were later merged into the notebook and are still in the git history (get them back with
`git checkout 23b57df -- scripts`). Per-epoch
output is in `results/train_logs/`. All 9 runs finished. The first 6 (scratch with 30 epochs, and ResNet-18) were
trained 3 at a time on one M4 GPU, so their minutes are longer than one run alone; the 3 scratch_100 runs were
trained one after another. Failed attempts:

- The Commons search API returned 429 and "too busy"; I switched to listing categories.
- 400 px thumbnails were refused with HTTP 400 (Commons serves only standard widths); I switched to 500 px.
- A generic User-Agent was throttled; with the project URL as contact the download ran at about 1 image per second.
- The CLIP filter without a margin removed 178 of 300 violins, mostly real violins called "cello"; with the 0.02
  margin it removed 93 (to see the first result, set MARGIN = 0 in step 3 and delete `data/web_removed.csv`).
- The first baseline (`configs/scratch.json`, runs `scratch_s0` to `scratch_s2`) was planned for 40 epochs and cut
  to 30 before any training to fit the time budget. Its best epochs were 26, 29 and 30 and its validation score was
  still rising, so it was undertrained. I noticed this after the first test evaluation, trained the baseline again
  for 100 epochs with nothing else changed (`configs/scratch_100.json`), and use that version in every result. Its
  phone predictions come from a second test evaluation, which breaks the rule of one test evaluation for the
  baseline; that is why I state it here. The 30-epoch runs are not used in any result.

## Trained weights

GitHub release v1.0: https://github.com/aidarmen/dssc5113-final/releases/tag/v1.0 (ResNet-18 and the 100-epoch
baseline, 3 seeds each, plus the 30-epoch first attempt), with SHA-256 checksums in the release notes.
The demo (step 10 of `project.ipynb`) downloads `resnet18_s0.pt` from there if it is not on disk.

## Report and slides

- `report/REPORT.pdf`: the 2-page report.
- `report/slides.pptx` (same slides as `report/slides.pdf`): the 5 slides for the defense.

Every number in them comes from `project.ipynb` and the files in `results/`. The figures are from `results/figures/`,
except the two made by `report/make_figures.py` from the repository files (`python report/make_figures.py`).

## How to run

Tested with Python 3.13.5 on an Apple M4 MacBook (PyTorch MPS backend); it also runs on CPU or CUDA. Training on
the Mac GPU is not fully deterministic, so a retrain gives slightly different numbers; the saved predictions give
exactly the reported ones.

```sh
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace project.ipynb
```

All the analysis code is in `project.ipynb` (the web app is `app.py`), in the order it was run, with short explanations: download, test set
preparation, CLIP filter, split, models, training, the test evaluation, analysis, failure gallery and demo.
Each slow step first loads its saved result from the repository and only does the work if the file is missing, so
the notebook runs in under a minute, prints exactly the numbers of the report and does not evaluate the test set
again. To redo a step from scratch, delete its saved file (for example a run's row in
`results/experiment_log.csv` to train it again).

Inference demo on a new photo (JPG, PNG, or iPhone HEIC on macOS only, because it uses the `sips` tool): after
running the notebook, step 10 is

```python
predict_photo("demo/new_photo.jpg")          # a phone photo that is not in the test set
predict_photo("my_photo.HEIC", 0.9)          # optional second number: another abstain threshold
```

It prints the top 3 classes and the answer, or "unsure" when the calibrated confidence is below the threshold
chosen on validation.

Web app demo, one command, separate from the notebook:

```sh
python app.py
```

Then open http://localhost:8000 in a browser. Choose or drop several photos at once (JPG, PNG or iPhone HEIC); each
card shows what the model sees, the top 3 classes with calibrated probabilities and the answer. The slider changes
the abstain threshold (it starts at the value chosen on validation) and the page counts how many photos are
answered. It uses ResNet-18 seed 0 (downloaded from the release if missing) and only Python's built-in web server,
and it runs on this computer only. Stop it with Ctrl+C.
