# 5G RCA using Agentic AI

End-to-end 5G root-cause analysis pipeline built on:

- deterministic PCAP preprocessing and feature engineering
- classical ML traffic-window classification
- retrieval-augmented diagnosis with Gemini
- an interactive Gradio web application

The project is CLI-first and produces reproducible local artifacts (processed datasets, trained models, MLflow runs, and persistent vector index files).

## Quick Start (First Run)

Run these five commands from the project root:

```bash
pip install -e .[dev]
fiveg-preprocess training --project-root .
fiveg-preprocess augment --project-root .
fiveg-train --project-root .
fiveg-webapp
```

If you plan to use RAG diagnosis, set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) before launching the app.

## Overview

The implementation is organized into five modules:

- `preprocessing`: converts raw PCAPs into fixed-window feature datasets and deterministic descriptions
- `training`: trains, tunes, evaluates, and tracks multiple classifiers
- `inference`: runs batch prediction on unlabeled captures
- `RAG`: performs retrieval-grounded LLM diagnosis for non-normal traffic
- `webapp`: Gradio-based UI for upload -> inference -> streamed RCA report

## Repository Structure

```text
src/
  preprocessing/
  training/
  inference/
  RAG/
  webapp.py
tests/
data/
knowledge_base/
models/
mlruns/
reports/
```

## Requirements

- Python `>=3.11`
- Project dependencies from `pyproject.toml`
- Gemini API key for RAG features (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)

Install dependencies:

```bash
pip install -e .
```

For development tools (pytest):

```bash
pip install -e .[dev]
```

## Data Layout

### Training and inference inputs

```text
data/
  training/
    congestion/
    flooding_attack/
    normal_traffic/
  inference/
  processed/
```

### Knowledge base documents (for RAG)

```text
knowledge_base/
  documents/
  index/
```

Supported document types for indexing include `.txt`, `.md`, `.rst`, `.log`, `.json`, `.csv`, and `.pdf`.

## CLI Entry Points

The following commands are installed by the package:

- `fiveg-preprocess`
- `fiveg-train`
- `fiveg-infer`
- `fiveg-rag-infer`
- `fiveg-webapp`

## 1) Preprocessing

### Training preprocessing

```bash
fiveg-preprocess training --project-root . --window-size 2.0 --stride 2.0
```

Builds training features from class-labeled captures under `data/training/*`.

Primary outputs in `data/processed/`:

- `training_features.csv`
- `training_window_audit.csv`
- `feature_schema.json`

### Augmentation (class balancing)

```bash
fiveg-preprocess augment --project-root . --window-size 2.0 --stride 2.0 --offset-step 0.25
```

Optional arguments:

- `--target-count <int>` target rows per selected class
- `--target-class <label>` repeatable selector for specific classes

Primary outputs:

- `training_features_augmented.csv`
- `training_window_audit_augmented.csv`

### Inference preprocessing only

```bash
fiveg-preprocess inference --project-root . --input data/inference --window-size 2.0 --stride 2.0
```

Primary outputs:

- `inference_features.csv`
- `inference_window_audit.csv`
- `feature_schema.json`

## 2) Training

```bash
fiveg-train --project-root . --experiment-name fiveg-window-classification --random-state 42 --tuning-top-n 2 --tuning-iterations 16 --tuning-cv-folds 5
```

Training pipeline behavior:

- uses `data/processed/training_features_augmented.csv` and corresponding audit file
- excludes `description` from model inputs
- trains baseline models (RandomForest, ExtraTrees, HistGradientBoosting, RBF-SVC)
- tunes top-N baseline models using randomized search
- selects best candidate by evaluation metric (macro-F1 by default)
- runs final held-out test on selected model
- logs nested MLflow runs and artifacts
- saves fitted models to `models/` and promotes best model with `best_model_` prefix

Artifacts are written to:

- `mlruns/`
- `models/`
- `reports/training/`

### Training with DagsHub MLflow tracking

To log runs to DagsHub instead of local `mlruns/`, set MLflow credentials and pass the tracking URI:

```bash
setx MLFLOW_TRACKING_USERNAME "HashirBee"
setx MLFLOW_TRACKING_PASSWORD "<your_dagshub_access_token>"
```

Open a new terminal session after `setx`, then run:

```bash
fiveg-train --project-root . --experiment-name fiveg-window-classification --mlflow-tracking-uri "https://dagshub.com/HashirBee/5G-RCA-using-Agentic-AI.mlflow"
```

You can also pass credentials directly (not recommended for shell history safety):

```bash
fiveg-train --project-root . --mlflow-tracking-uri "https://dagshub.com/HashirBee/5G-RCA-using-Agentic-AI.mlflow" --mlflow-tracking-username "HashirBee" --mlflow-tracking-password "<your_dagshub_access_token>"
```

## 3) Batch Inference

```bash
fiveg-infer --project-root . --input data/inference --model best_model_extra_trees_tuned.joblib --window-size 2.0 --stride 2.0
```

Behavior:

- preprocesses each capture with the same feature pipeline
- writes per-capture features as `data/processed/inf_*.csv`
- writes predictions as `data/inference/pred_*.csv`
- includes `predicted_class` and class probabilities (if supported by model)

## 4) RAG Inference (ML + Retrieval + LLM)

Set API key in environment or `.env` at project root:

```bash
GEMINI_API_KEY=your_key_here
```

Run:

```bash
fiveg-rag-infer --project-root . --input data/inference --model best_model_extra_trees_tuned.joblib --top-k 4 --llm-model gemini-3-flash-preview --embedding-model models/gemini-embedding-001 --query "optional operator context"
```

Behavior:

- runs standard ML inference first
- aggregates non-normal fault entries
- loads/reuses/builds persistent Chroma index in `knowledge_base/index/`
- retrieves top-k supporting chunks
- streams grounded Gemini diagnosis to console

Normal traffic bypasses RAG generation.

## 5) Web App

```bash
fiveg-webapp
```

The app launches a Gradio interface for:

- uploading a capture file
- running preprocessing + inference
- retrieving knowledge-base context
- streaming RCA text in real time

## Testing

Run full test suite:

```bash
pytest
```

The tests cover:

- preprocessing/windowing/features/descriptions/augmentation
- training data split and helper logic
- inference pipeline output contracts
- RAG env/indexing/pipeline behavior
- web app staging and streaming flow

## Notes on Reproducibility and Safety

- Feature schema is versioned and persisted via `feature_schema.json`.
- Augmented samples include lineage fields (`parent_window_index_left/right`) in audit outputs.
- Local `.env` values are loaded without overriding already-set environment variables.
- `.gitignore` excludes runtime artifacts such as `mlruns/`, `models/`, training reports, and `.env`.
