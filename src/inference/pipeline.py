from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from joblib import load
import pandas as pd

from preprocessing.config import PreprocessorConfig
from preprocessing.pcap_reader import iter_capture_files
from preprocessing.pipeline import preprocess_inference_capture
from preprocessing.schemas import NUMERIC_FEATURE_COLUMNS

from .config import InferenceConfig


@dataclass(slots=True)
class InferenceArtifact:
    capture_file: str
    features_csv_path: str
    predictions_csv_path: str
    row_count: int


def _sanitize_filename_part(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return sanitized.strip("._") or "capture"


def _build_capture_identifier(capture_file: Path, target_path: Path) -> str:
    relative_path = capture_file
    if target_path.is_dir():
        try:
            relative_path = capture_file.resolve().relative_to(target_path.resolve())
        except ValueError:
            relative_path = Path(capture_file.name)
    else:
        relative_path = Path(capture_file.name)

    stemmed_parts = [*relative_path.parts[:-1], relative_path.stem]
    return "__".join(_sanitize_filename_part(part) for part in stemmed_parts if part)


def _resolve_model_feature_columns(model) -> list[str]:
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        return [str(column) for column in feature_names]

    named_steps = getattr(model, "named_steps", {})
    for step in named_steps.values():
        feature_names = getattr(step, "feature_names_in_", None)
        if feature_names is not None:
            return [str(column) for column in feature_names]

    return list(NUMERIC_FEATURE_COLUMNS)


def _resolve_model_classes(model) -> list[str] | None:
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return [str(value) for value in classes]

    final_step = getattr(model, "steps", [])[-1][1] if getattr(model, "steps", []) else None
    classes = getattr(final_step, "classes_", None)
    if classes is None:
        return None
    return [str(value) for value in classes]


def _build_preprocessor_config(config: InferenceConfig) -> PreprocessorConfig:
    return PreprocessorConfig(
        project_root=config.project_root,
        window_size_seconds=config.window_size_seconds,
        stride_seconds=config.stride_seconds,
        recursive=config.recursive,
        include_partial_final_window=config.include_partial_final_window,
        min_packets_per_window=config.min_packets_per_window,
    )


def run_inference_batch(config: InferenceConfig | None = None) -> list[InferenceArtifact]:
    config = config or InferenceConfig()
    if not config.target_path.exists():
        raise FileNotFoundError(f"Inference input path not found: {config.target_path}")
    if not config.model_path.exists():
        raise FileNotFoundError(f"Inference model not found: {config.model_path}")

    capture_files = iter_capture_files(config.target_path, recursive=config.recursive)
    if not capture_files:
        raise ValueError(f"No PCAP files found in {config.target_path}")

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.inference_dir.mkdir(parents=True, exist_ok=True)

    model = load(config.model_path)
    preprocessor_config = _build_preprocessor_config(config)
    artifacts: list[InferenceArtifact] = []

    for capture_file in capture_files:
        capture_id = _build_capture_identifier(capture_file, config.target_path)
        features_frame, audit_frame = preprocess_inference_capture(capture_file, config=preprocessor_config)

        features_csv_path = config.processed_dir / f"{config.processed_feature_prefix}{capture_id}.csv"
        features_frame.to_csv(features_csv_path, index=False)

        model_feature_columns = _resolve_model_feature_columns(model)
        missing_columns = sorted(set(model_feature_columns).difference(features_frame.columns))
        if missing_columns:
            raise ValueError(
                f"Processed features for {capture_file} are missing model input columns: {missing_columns}"
            )

        model_inputs = features_frame.loc[:, model_feature_columns]
        predictions = model.predict(model_inputs)

        prediction_frame = audit_frame.copy()
        prediction_frame["description"] = features_frame["description"]
        prediction_frame["predicted_class"] = [str(value) for value in predictions]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(model_inputs)
            class_labels = _resolve_model_classes(model)
            if class_labels is not None:
                for class_label, values in zip(class_labels, probabilities.T, strict=True):
                    probability_column = f"probability_{_sanitize_filename_part(class_label).lower()}"
                    prediction_frame[probability_column] = values

        predictions_csv_path = config.inference_dir / f"{config.prediction_prefix}{capture_id}.csv"
        prediction_frame.to_csv(predictions_csv_path, index=False)

        artifacts.append(
            InferenceArtifact(
                capture_file=str(capture_file),
                features_csv_path=str(features_csv_path),
                predictions_csv_path=str(predictions_csv_path),
                row_count=len(prediction_frame),
            )
        )

    return artifacts
