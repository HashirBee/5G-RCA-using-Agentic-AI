# 5G PCAP Preprocessor

This repository contains a reusable preprocessing pipeline that converts raw 5G PCAP captures into fixed-window feature datasets for downstream machine learning.

The preprocessor is designed for both:

- training mode, where class labels are inferred from folder names under `data/training`;
- inference mode, where unlabeled PCAPs are transformed into the same feature schema used during training.

## Dataset layout

Expected local directory structure:

```text
data/
  training/
    congestion/
    flooding_attack/
    normal_traffic/
  inference/
  processed/
```

## Usage

Training preprocessing:

```bash
fiveg-preprocess training
```

Inference preprocessing:

```bash
fiveg-preprocess inference --input data/inference
```

Training benchmark with local MLflow tracking:

```bash
fiveg-train
```

This command trains four classical machine-learning classifiers on
`data/processed/training_features_augmented.csv`, excludes the `description`
column from model inputs, logs metrics and plots to a local MLflow store in
`mlruns/`, saves all fitted models in `models/`, and copies the top model with
the `best_model_` prefix.
