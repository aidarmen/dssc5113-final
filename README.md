# DSSC5113 final project, Option A: can you trust your model outside the lab?

I trained an 8-class image classifier (ukulele, violin, kettle, mug, extension cord, headphones, spoon, fork) on
web images from Wikimedia Commons and tested it on 273 photos I took with my phone. Two models are compared: a
small CNN trained from scratch and a fine-tuned ImageNet ResNet-18. I also check calibration and when the model
should answer "unsure".

- Report: `report/REPORT.pdf` (2 pages). Slides: `report/slides.pdf` (5 slides).

## Hypothesis (written before any training)

1. A fine-tuned ImageNet-pretrained ResNet-18 will reach a clearly higher phone-photo macro-F1 than a small CNN
   trained from scratch on the same web images (I expect a gap of at least 0.20).
2. Both models will lose macro-F1 when moving from the web validation split to my phone photos. I expect a drop of
   about 0.05 to 0.15 for the fine-tuned model and a larger drop for the from-scratch model.
3. Temperature scaling fitted on validation data will lower the ECE on validation, but the phone photos will stay
   worse calibrated (overconfident), because the temperature is fitted on a different distribution.
4. The most common phone errors will be the look-alike pairs spoon/fork and kettle/mug, and photos in dim light.

## Results

| Model | Val macro-F1, mean (SD) | Phone macro-F1, mean (SD) | Domain drop [95% CI] | Drop, session-level CI |
|---|---|---|---|---|
| Scratch CNN, 100 epochs | 0.5254 (0.0047) | 0.3193 (0.0281) | 0.2061 [0.1449, 0.2685] | [0.1251, 0.2967] |
| ResNet-18 fine-tuned | 0.8042 (0.0198) | 0.8048 (0.0211) | -0.0006 [-0.0528, 0.0514] | [-0.0689, 0.079] |

- ResNet-18 minus scratch on phone photos: 0.4855, 95% CI [0.4339, 0.5376]; resampling whole photo sessions
  gives [0.3906, 0.575].
- Selective prediction (ResNet-18 seed 0): the threshold 0.7487 gives 0.9514 accuracy on kept validation images,
  but only 0.8824 on kept phone photos. Per seed: 0.8824, 1.0 and 0.9172.
- Most errors are a wrong "spoon" answer: 31 of 58 (62 spoon answers for 32 real spoons).

Hypotheses: (1) holds; (2) not supported for ResNet-18 (no measurable drop), holds for the scratch CNN; (3) at most
half right; (4) half right. All numbers, with the full results, are printed in steps 6 to 9 of
`project.ipynb`.

Honest notes:

- ResNet-18 was evaluated on the phone set once. The baseline's phone numbers come from a second evaluation
  (commit 228005b), made after I had seen the first results.
- Each class is one object, so the photos are not independent and the CIs are too narrow.

## How to run

Tested with Python 3.13.5 on an Apple M4 MacBook; it also runs on CPU or CUDA.

```sh
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace project.ipynb
```

The notebook loads the saved results, so it runs in under a minute, prints the numbers of the report and does not
evaluate the test set again.

Demo on a new photo, after running the notebook (step 10):

```python
predict_photo("demo/new_photo.jpg")          # prints the top 3 classes and the answer, or "unsure"
predict_photo("my_photo.HEIC", 0.9)          # optional: another abstain threshold (HEIC works on macOS only)
```

Web app, one command:

```sh
python app.py
```

Then open http://localhost:8000 and drop one or more photos. Stop it with Ctrl+C.

## What is where

| Path | What |
|---|---|
| `project.ipynb` | all the code: download, test set, CLIP filter, split, training, test evaluation, analysis, demo |
| `app.py` | the web app demo |
| `configs/` | training settings of each model |
| `requirements.txt` | pinned package versions |
| `data/test_phone/`, `data/test_manifest.csv` | my 273 phone test photos and their checksums |
| `data/web_sources.csv` | every web image with its URL, author and licence |
| `data/splits.csv` | the train / validation split |
| `results/experiment_log.csv` | one row per training run, with the command that started it |
| `results/predictions/` | saved validation and test predictions of every run |
| `results/figures/` | all figures |
| `report/` | report, slides and the script for two report figures |

## Data in short

- Training: 2,252 Commons images; a CLIP filter removed 550 noisy ones; 1,345 train and 357 validation images,
  split so that images of the same uploader and day, and near-duplicates, never cross the split.
- Test: 273 iPhone photos of one object per class that I own, in different light, angles and backgrounds. GPS was
  removed and my reflection was blurred in 22 kettle photos.
- The test set was pushed before any training and never changed. I later rewrote the git history to remove my name;
  that changed the commit hashes but not the files (test folder tree hash d4640fe).
- Labeling rules: one label per image, the main object; an image is labeled only if a person can name the class
  from the image alone; ambiguous images are excluded. The full list of cases and examples is in `data/label_examples.md`.

## Trained weights

GitHub release v1.0: https://github.com/aidarmen/dssc5113-final/releases/tag/v1.0 (SHA-256 checksums in the
release notes). The demo downloads `resnet18_s0.pt` from there if it is not on disk.
