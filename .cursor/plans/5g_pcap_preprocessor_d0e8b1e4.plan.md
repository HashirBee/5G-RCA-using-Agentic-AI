---
name: 5G PCAP Preprocessor
overview: Design and implement a reusable Python preprocessing package that converts raw class-labeled 5G PCAPs in `data/training` into 2-second window feature datasets for both model training and later inference. The plan emphasizes deterministic feature extraction, literature-grounded rule-based fault descriptions, and a modular ML-friendly project structure in an otherwise greenfield repository.
todos:
  - id: scaffold-package
    content: Create a reproducible Python package layout and dependency definition for the preprocessing module.
    status: completed
  - id: implement-windowing
    content: Implement deterministic PCAP reading and 2-second window segmentation with shared training/inference config.
    status: completed
  - id: extract-features
    content: Add a rich but schema-controlled feature extractor for traffic volume, timing, flow, entropy, protocol, and 5G user-plane indicators.
    status: completed
  - id: generate-descriptions
    content: Implement a rule-based description generator grounded in 5G QoS and networking literature.
    status: completed
  - id: validate-and-test
    content: Add schema validation, output artifacts, and focused tests so the module is reusable in the later inference pipeline.
    status: completed
isProject: false
---

# 5G PCAP Preprocessor Plan

## Starting Point
The repository currently has no ML or preprocessing source code, and the only existing project convention is that local datasets live under [`data/`](data/) and are gitignored by [`.gitignore`](.gitignore):

```4:6:.gitignore
data/**
!data/**/
!data/**/.gitkeep
```

I will therefore treat this as a greenfield Python module that reads local-only PCAPs from [`data/training`](data/training) with subfolders named `congestion`, `normal traffic`, and `flooding attack`.

## Target Architecture
Create a small, reusable package under [`src/preprocessing/`](src/preprocessing/) plus focused tests under [`tests/preprocessing/`](tests/preprocessing/).

Core files:
- [`src/preprocessing/config.py`](src/preprocessing/config.py): config dataclasses for paths, window size, stride, parser options, and output schema.
- [`src/preprocessing/pcap_reader.py`](src/preprocessing/pcap_reader.py): packet iteration and timestamp normalization.
- [`src/preprocessing/windowing.py`](src/preprocessing/windowing.py): deterministic 2-second window segmentation with configurable stride; default stride = 2 seconds for non-overlapping windows.
- [`src/preprocessing/features.py`](src/preprocessing/features.py): window-level feature extraction.
- [`src/preprocessing/description_rules.py`](src/preprocessing/description_rules.py): rule-based fault descriptions grounded in 5G/networking literature.
- [`src/preprocessing/pipeline.py`](src/preprocessing/pipeline.py): orchestration to process directory trees for training and single captures for inference.
- [`src/preprocessing/schemas.py`](src/preprocessing/schemas.py): canonical feature column ordering and validation helpers.
- [`src/preprocessing/cli.py`](src/preprocessing/cli.py): CLI entry points for training preprocessing and later inference preprocessing.
- [`tests/preprocessing/test_windowing.py`](tests/preprocessing/test_windowing.py), [`tests/preprocessing/test_features.py`](tests/preprocessing/test_features.py), [`tests/preprocessing/test_descriptions.py`](tests/preprocessing/test_descriptions.py): targeted regression coverage.

Also add a project dependency definition such as [`pyproject.toml`](pyproject.toml) so the module is reproducible instead of relying on the current local virtualenv.

## Data Flow
```mermaid
flowchart LR
rawPcaps[RawPcapsInDataTraining] --> classScan[ClassFolderScanner]
classScan --> packetRead[PacketReader]
packetRead --> windowing[TwoSecondWindowing]
windowing --> featureExtract[WindowFeatureExtractor]
featureExtract --> descRules[RuleBasedDescriptionGenerator]
featureExtract --> featureSchema[FeatureSchemaFilter]
descRules --> featureSchema
featureSchema --> trainingCsv[TrainingFeatureCSV]
featureSchema --> inferenceDf[InferenceReadyFeatureFrame]
```

## Feature Extraction Strategy
Each 2-second window should produce only model-usable numeric/categorical features plus `description` and `class`. Non-predictive raw identifiers should be excluded from the training CSV and, if needed for traceability, written to a separate manifest rather than mixed into the model matrix.

Planned feature groups:
- Volume and rate: packet count, byte count, packets/sec, bytes/sec, uplink/downlink ratio if direction can be inferred.
- Size statistics: mean, median, std, min, max, quartiles of packet length; small-packet fraction and jumbo-packet fraction.
- Timing and burstiness: inter-arrival mean/std/max, coefficient of variation, burst ratio, silent-gap ratio, packets-per-millisecond histogram summaries.
- Flow structure: unique 5-tuple count, new-flow count, active-flow count, top-flow concentration, per-flow packet/byte summary stats.
- Protocol mix: UDP/TCP/ICMP fractions, common port-group fractions, GTP-U presence/rate if visible, encapsulation indicators.
- Header diversity / entropy: source IP entropy, destination IP entropy, source port entropy, destination port entropy, protocol entropy; concentration metrics helpful for flooding detection.
- Reliability / disorder proxies: retransmission-like repeats where inferable from TCP sequence behavior, duplicate packet ratio, out-of-order proxy, reset/flag ratios for TCP traffic.
- 5G user-plane relevant indicators when present: TEID count, QFI count, per-TEID concentration, GTP-U packet fraction, tunnel fan-in/fan-out behavior.
- Congestion-oriented proxies: delay-variation proxies from inter-arrival behavior, throughput collapse relative to adjacent windows, queueing/burst signatures, rising retransmission/duplication signals.

This feature set is aligned with reputable sources that motivate delay variation, data-rate, congestion, and loss-related QoS monitoring in 5G and networking analysis, including 3GPP TS 23.501/23.503 QoS monitoring concepts and IETF RFC 3393 / RFC 5481 packet delay variation guidance. Flooding-oriented volume, concentration, and entropy features are also standard in DDoS/flooding literature.

## Description Column Design
Implement `description` as a deterministic rule-based textual explanation generated from the same extracted features, not from the label alone. The rules should map dominant traffic signatures to plausible fault narratives such as:
- `congestion`: sustained high load, increased burstiness/delay-variation proxies, throughput imbalance, or retransmission/disorder indicators suggesting queue buildup or user-plane resource saturation.
- `flooding attack`: unusually high packet rate, strong source/destination concentration or entropy shifts, protocol/port dominance, many short packets, or abrupt fan-in/fan-out patterns consistent with volumetric flooding.
- `normal traffic`: moderate stable rates, lower burstiness, balanced flow diversity, and absence of strong queueing or attack indicators.

The rule engine should emit concise domain text with two parts fused into one field:
- probable fault point, such as user-plane tunnel overload, access-side queueing, transport bottleneck, or anomalous flooding source concentration;
- brief explanation tied to observed window metrics.

To keep this defensible, the rule base should be documented alongside citations in module docstrings or a short design note, rather than generating free-form unsupported claims.

## Output Contract
Produce at least two consistent outputs in [`data/processed/`](data/processed/):
- a training dataset CSV containing only selected model features plus `description` and `class`;
- a schema artifact (JSON/YAML) capturing column order, dtypes, feature version, and preprocessing parameters so inference uses the exact same feature contract.

Recommended CSV columns:
- numeric features approved for modeling;
- `description`;
- `class`.

Keep non-model metadata like source file path and window start/end times out of the classifier CSV unless explicitly requested later; if needed, place them in a parallel audit file.

## Inference Reuse
The preprocessing code should expose the same feature builder through two entry points:
- training mode: walks class folders and appends `class` from the parent directory;
- inference mode: processes unlabeled PCAPs and emits the same feature columns in the same order, without `class`.

To guarantee parity, both modes must share:
- one canonical schema definition;
- one feature extraction implementation;
- one rule-based description generator;
- one versioned config object.

## Engineering and ML Best Practices
- Use a `src/` layout, typed config objects, explicit schemas, and pure functions for packet-to-window and window-to-feature transformations.
- Separate packet parsing, windowing, feature engineering, and description generation so each piece is testable.
- Make feature selection declarative in one schema file instead of scattering column names.
- Add lightweight validation for empty PCAPs, malformed packets, very short captures, and missing class folders.
- Version the feature schema so future model retraining and inference remain compatible.
- Add narrow unit tests with small synthetic packet fixtures rather than brittle end-to-end tests over large PCAPs.
- Keep the first implementation deterministic and framework-agnostic; the later classifier or serving layer can consume this module without rewriting preprocessing logic.

## Implementation Order
1. Establish Python package/dependency scaffold and preprocessing config/schema files.
2. Implement packet reading and 2-second window segmentation.
3. Implement numeric feature extraction for general networking and 5G user-plane fields when present.
4. Implement the literature-grounded rule engine for `description`.
5. Add training/inference entry points and write processed outputs plus schema metadata.
6. Add focused tests and a short usage document.

## Key Risks To Handle During Build
- Some PCAPs may not expose enough 5G-specific headers to derive TEID/QFI features; those fields should degrade gracefully to null/zero-safe values.
- Directionality may be ambiguous in raw captures; uplink/downlink features should only be included when inference rules are reliable.
- Folder names like `normal traffic` and `flooding attack` contain spaces, so class-name normalization rules must be explicit and reversible.
- Feature explosion can hurt the later classifier, so the module should compute a rich superset but centralize final column inclusion in the schema for easy pruning.
