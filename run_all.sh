#!/bin/sh
# Every step of the project, in order. Run from the repository root.
set -e

# data (the test set is already in data/test_phone; prepare_test_set.py needs my original photos)
python scripts/collect_web.py
HF_HUB_OFFLINE=1 python scripts/clean_web.py
python scripts/split_web.py

# training: baseline and fine-tuned model, 3 seeds each
for seed in 0 1 2; do
  python scripts/train.py configs/scratch.json $seed
  python scripts/train.py configs/resnet18.json $seed
done

# the phone test set is evaluated once, after all training
python scripts/evaluate_test.py
python scripts/analysis.py | tee results/analysis_output.txt
python scripts/failures.py
