# 5G RCA using Agentic AI - Detailed Implementation and Model Analysis

## 1. Objective and Scope

This document provides a detailed implementation-level explanation of the complete `5G-RCA-using-Agentic-AI` system for dissertation reporting. It covers:

- end-to-end pipeline design and execution flow
- implementation techniques used in preprocessing, feature engineering, augmentation, model training, inference, and RAG diagnosis
- exact model-performance comparison from existing saved artifacts
- technical rationale for selecting the best model

No model retraining was performed for this report. All metrics and figures were taken from artifacts already generated during prior training runs.

---

## 2. System Architecture and Module Responsibilities

The implementation is organized as a CLI-first, artifact-driven architecture with five core modules:

1. `src/preprocessing/`
   - Converts PCAP captures into fixed-time windows.
   - Extracts deterministic numeric features.
   - Generates deterministic fault descriptions.
   - Produces training/inference-ready tabular datasets.

2. `src/training/`
   - Loads and validates processed training data.
   - Creates train/eval/test splits.
   - Trains baseline models.
   - Tunes top-performing baselines.
   - Evaluates all candidates, logs MLflow artifacts, and promotes the best model.

3. `src/inference/`
   - Applies the same preprocessing pipeline to unseen captures.
   - Aligns feature columns with the trained model contract.
   - Generates class predictions and probability outputs.

4. `src/RAG/`
   - Builds/loads a persistent Chroma index over technical knowledge-base documents.
   - Retrieves top-k context chunks related to predicted faults.
   - Uses Gemini to generate grounded root-cause analysis text.

5. `src/webapp.py`
   - Gradio front-end that orchestrates upload -> inference -> retrieval -> streamed RCA response.

This structure enforces reproducibility by persisting all major artifacts under `data/processed/`, `models/`, `reports/training/`, `mlruns/`, and `knowledge_base/index/`.

---

## 3. Data and Artifact Flow (Implementation Pipeline)

## 3.1 Training preprocessing

Command entry point: `fiveg-preprocess training`.

Implementation sequence:

1. Enumerate raw PCAP inputs from class folders under `data/training/`.
2. Parse packets with Scapy-based logic (`pcap_reader.py`) and extract transport/network fields.
3. Group packets into fixed windows (`window_size` and `stride` are configurable; default usage is 2s/2s).
4. Compute engineered numeric features per window (`features.py`).
5. Generate deterministic `description` text per window (`description_rules.py`).
6. Save:
   - `data/processed/training_features.csv`
   - `data/processed/training_window_audit.csv`
   - `data/processed/feature_schema.json`

## 3.2 Augmentation and balancing

Command entry point: `fiveg-preprocess augment`.

Technique used:

- local linear interpolation between adjacent windows of the same class/source
- configurable offset-based mixing (e.g., offset step of 0.25 seconds)
- ratio/count/entropy/protocol constraints enforced after interpolation to keep features physically valid

Implementation details in `augmentation.py`:

- generated values are clamped into valid ranges (e.g., ratio columns in `[0,1]`)
- protocol fractions are normalized to sum consistently
- entropy values are bounded by `log2(unique_count)`
- derived throughput/rate values are recomputed to preserve internal consistency
- augmented rows receive lineage metadata (`parent_window_index_left/right`, `mix_alpha`, method tag)

Outputs:

- `data/processed/training_features_augmented.csv`
- `data/processed/training_window_audit_augmented.csv`

Important run-specific note from the saved split summary artifact:

- in the final benchmark run used here, augmented rows were excluded from splits to avoid leakage because augmentation parent lineage was unavailable in the audit used by that run.

## 3.3 Training, evaluation, selection, and promotion

Command entry point: `fiveg-train`.

Core training logic in `src/training/pipeline.py`:

1. Load processed features and audit files.
2. Drop non-numeric `description` from model input matrix.
3. Build stratified train/eval/test splits.
4. Train baseline models.
5. Rank baselines by primary metric (`macro_f1`).
6. Tune top-N baselines using `RandomizedSearchCV` with stratified CV.
7. Re-evaluate tuned candidates on eval set.
8. Generate full model-comparison CSV and visualization.
9. Select best candidate by eval `macro_f1`.
10. Run final held-out test only on selected candidate.
11. Persist candidate models and promote selected one as `models/best_model_*.joblib`.
12. Log nested MLflow runs and artifacts for traceability.

## 3.4 Inference and RAG diagnosis

Inference command: `fiveg-infer`.

- preprocesses new captures with the same feature logic
- writes per-capture processed features (`data/processed/inf_*.csv`)
- writes predictions (`data/inference/pred_*.csv`)

RAG command: `fiveg-rag-infer`.

- runs ML inference first
- aggregates non-normal predicted windows
- retrieves top-k evidence chunks from persistent Chroma index
- constructs grounded prompt and streams Gemini diagnosis text
- bypasses RAG generation when traffic is predicted normal

---

## 4. Feature Engineering Techniques (Window-Level Numeric Representation)

Feature extraction (`src/preprocessing/features.py`) creates a deterministic 49-feature vector per window. Major groups:

1. Traffic volume and rate
   - packet/byte counts, packets-per-second, bytes-per-second

2. Packet size distribution
   - mean/median/std/min/max
   - small and large packet ratios

3. Timing and burstiness
   - inter-arrival mean/std/max
   - coefficient of variation
   - burst and silent-gap ratios

4. Flow concentration and dispersion
   - unique flow count
   - packets/bytes per flow statistics
   - top-flow packet share

5. Entropy-based diversity indicators
   - source/destination IP entropy
   - source/destination port entropy
   - protocol entropy

6. Protocol composition
   - UDP/TCP/ICMP/other fractions
   - well-known port fraction

7. 5G user-plane indicators
   - GTP-U packet fraction
   - TEID count, top TEID share
   - QFI count

8. Reliability/disorder proxies
   - duplicate packet ratio
   - retransmission-like ratio
   - out-of-order-like ratio
   - TCP flag fractions (SYN/ACK/RST/FIN/PSH)

Rationale:

- these features jointly encode load intensity, concentration, timing volatility, and protocol/tunnel behavior, which are central to distinguishing congestion, flooding, and normal traffic patterns in short windows.

---

## 5. Deterministic Fault Description Rules

`src/preprocessing/description_rules.py` maps measured feature signatures to deterministic textual narratives.

Rule structure:

- flooding-like conditions: high packet rate + concentration + low entropy + high small-packet ratio
- congestion-like conditions: high throughput + burstiness/jitter proxies + retransmission/duplicate signals
- tunnel hot-spot conditions: high GTP-U concentration in small active flow set
- otherwise: stable/normal behavior interpretation

The rules also incorporate filename context as supporting evidence only, not as a replacement for measured features. The implementation notes alignment with 3GPP QoS concepts and RFC guidance for delay-variation proxies.

---

## 6. Training Protocol and Modeling Techniques

## 6.1 Candidate model family

Implemented in `src/training/models.py`:

1. `random_forest`
   - median imputation + RF classifier
   - `class_weight="balanced_subsample"`

2. `extra_trees`
   - median imputation + Extremely Randomized Trees
   - `class_weight="balanced"`
   - feature importance supported

3. `hist_gradient_boosting`
   - median imputation + histogram-based gradient boosting
   - balanced sample-weight injection at fit time

4. `rbf_svc`
   - median imputation + standardization + RBF SVM
   - `probability=True` for calibrated probability output

## 6.2 Tuning strategy

- top-2 baselines selected for tuning (`tuning_top_n=2`)
- `RandomizedSearchCV` with:
  - `n_iter=16`
  - `cv=5` (stratified folds)
  - scoring metric: `f1_macro`
- search space defined per model (tree depth, estimators, min samples, max features, learning rate, C/gamma, etc.)

## 6.3 Split protocol for this run

From saved split summary and MLflow parameters:

- train/eval/test split: 70% / 20% / 10%
- row counts:
  - train: 2533
  - eval: 725
  - test: 363
- class counts in test:
  - congestion: 135
  - flooding attack: 202
  - normal traffic: 26

Because some classes had only one original source PCAP, split fallback was window-level stratification (documented in artifacts limitations file and split summary).

---

## 7. Performance Comparison (Using Existing Artifacts)

Primary source: `reports/training/model_comparison_20260428_141120.csv`.

All scores below are evaluation-set metrics:

| Candidate | Stage | Accuracy | Macro F1 | ROC-AUC (OvR macro) | Avg Precision (macro) |
|---|---|---:|---:|---:|---:|
| `extra_trees_tuned` | tuned | 0.9641 | **0.9702** | **0.9925** | **0.9886** |
| `hist_gradient_boosting` | baseline | 0.9628 | 0.9664 | 0.9912 | 0.9875 |
| `hist_gradient_boosting_tuned` | tuned | 0.9614 | 0.9653 | 0.9912 | 0.9871 |
| `extra_trees` | baseline | 0.9586 | 0.9634 | 0.9923 | 0.9871 |
| `random_forest` | baseline | 0.9586 | 0.9631 | 0.9924 | 0.9878 |
| `rbf_svc` | baseline | 0.9545 | 0.9575 | 0.9844 | 0.9784 |

Final held-out test metrics for selected model (`extra_trees_tuned`) from MLflow run `0ccbbde64bbd488d8c8a0a87074a7dff`:

- accuracy: `0.9725`
- macro F1: `0.9627`
- macro precision: `0.9843`
- macro recall / balanced accuracy: `0.9443`
- ROC-AUC (OvR macro): `0.9920`
- average precision (macro): `0.9863`

These indicate strong separability and high overall discrimination, with lower macro recall than macro precision (suggesting conservative positive assignment for some minority/error-prone regions).

---

## 8. Figures for Report

The following charts are generated from existing training artifacts (no retraining):

1. Evaluation accuracy across model candidates  
   `![Model evaluation accuracy](figures/model_eval_accuracy.png)`

2. Evaluation macro-F1 across model candidates  
   `![Model evaluation macro F1](figures/model_eval_macro_f1.png)`

3. Evaluation ROC-AUC (OvR macro) across model candidates  
   `![Model evaluation ROC AUC](figures/model_eval_roc_auc.png)`

Additional raw plot artifacts are also available in MLflow under:

- `mlruns/.../artifacts/summary/model_comparison.png`
- `mlruns/.../artifacts/final_test/test_confusion_matrix.png`
- `mlruns/.../artifacts/final_test/test_confusion_matrix_normalized.png`
- `mlruns/.../artifacts/final_test/test_roc_curve.png`
- `mlruns/.../artifacts/final_test/test_precision_recall_curve.png`
- `mlruns/.../artifacts/final_test/feature_importance.png`

---

## 9. Why `extra_trees_tuned` Was Selected (Technical Justification)

Model selection policy in training code:

- choose candidate with highest evaluation primary metric (`macro_f1`) after tuning top-2 baselines.

Technical reasons this model is the best choice in this project context:

1. Best macro-F1 on evaluation (`0.9702`)
   - macro-F1 treats classes more uniformly than weighted metrics, which is important under class imbalance.

2. Best or near-best discrimination metrics
   - highest evaluation ROC-AUC in comparison table (`0.9925`), indicating strong one-vs-rest separability.

3. Generalization consistency
   - strong held-out test performance (`0.9725` accuracy, `0.9627` macro-F1) confirms transfer beyond selection split.

4. Suitable inductive bias for engineered tabular features
   - Extra Trees handles non-linear interactions and mixed-scale engineered features well without heavy feature scaling requirements.

5. Operational suitability
   - deterministic preprocessing + tree-ensemble inference make the model practical for deployment in the upload/inference/RAG workflow.

Trade-off observed:

- macro recall is lower than macro precision on test data, so some true minority-class cases may still be conservative/missed; this is a target area for future improvements.

---

## 10. Reproducibility, Traceability, and Engineering Controls

Reproducibility controls implemented:

- fixed random seed (`random_state=42`) across split/training/tuning
- explicit saved feature schema (`feature_schema.json`)
- persisted model binaries in `models/`
- full comparison CSV in `reports/training/`
- nested MLflow tracking with metrics, parameters, plots, and model signatures
- persistent Chroma index manifest/checksums for retrieval corpus stability

Traceability controls:

- audit CSVs tie rows to source capture and window timing
- augmentation metadata stores synthetic lineage where available
- best-model summary artifact records both eval and final test outcomes with selection policy

---

## 11. End-to-End Deployment Behavior

At runtime (web app or CLI), the implementation behaves as follows:

1. Input capture is staged.
2. Same deterministic preprocessing stack is applied.
3. Best trained model predicts fault class per window.
4. If predictions include non-normal windows, retrieval is performed against indexed technical knowledge.
5. Gemini generates grounded RCA text using retrieved evidence.
6. Output is streamed to operator as actionable diagnosis.

This hybrid design combines:

- fast deterministic signal classification (classical ML), and
- context-grounded explanatory generation (RAG + LLM),

which is appropriate for 5G RCA workflows requiring both high-throughput classification and interpretable operational reporting.

---

## 12. Artifact References Used for This Report

- Training comparison CSV:
  - `reports/training/model_comparison_20260428_141120.csv`
- Main benchmark MLflow run:
  - `mlruns/475153422511226837/051be9c6830945e8ab4fd4fb1f6000e6/`
- Final selected-model test run:
  - `mlruns/475153422511226837/0ccbbde64bbd488d8c8a0a87074a7dff/`
- Generated report figures:
  - `docs/figures/model_eval_accuracy.png`
  - `docs/figures/model_eval_macro_f1.png`
  - `docs/figures/model_eval_roc_auc.png`

This document is fully based on existing saved outputs and implementation code; no additional training execution was performed.
