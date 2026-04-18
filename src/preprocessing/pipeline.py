from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import PreprocessorConfig
from .description_rules import build_fault_description
from .features import extract_window_features
from .pcap_reader import iter_capture_files
from .schemas import (
    FINAL_INFERENCE_COLUMNS,
    FINAL_TRAINING_COLUMNS,
    build_feature_schema,
    write_schema_file,
)
from .windowing import PacketWindow, iter_window_capture_file


@dataclass(slots=True)
class WindowAuditRecord:
    source_file: str
    window_index: int
    start_time: float
    end_time: float
    packet_count: int
    label: str | None


WINDOW_AUDIT_COLUMNS = [
    "source_file",
    "window_index",
    "start_time",
    "end_time",
    "packet_count",
    "label",
]


def _build_window_row(window: PacketWindow, label: str | None = None) -> tuple[dict[str, object], WindowAuditRecord]:
    features = extract_window_features(window)
    row: dict[str, object] = dict(features)
    row["description"] = build_fault_description(features, source_file=window.source_file)
    if label is not None:
        row["class"] = label

    audit = WindowAuditRecord(
        source_file=str(window.source_file),
        window_index=window.window_index,
        start_time=window.start_time,
        end_time=window.end_time,
        packet_count=len(window.packets),
        label=label,
    )
    return row, audit


def _ensure_dataframe_columns(frame: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    for column in expected_columns:
        if column not in frame.columns:
            frame[column] = 0.0 if column != "description" and column != "class" else ""
    return frame.loc[:, expected_columns]


def _build_frames_from_windows(
    windows,
    *,
    label: str | None,
    include_class: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    for window in windows:
        row, audit = _build_window_row(window, label=label)
        rows.append(row)
        audits.append(asdict(audit))

    expected_columns = FINAL_TRAINING_COLUMNS if include_class else FINAL_INFERENCE_COLUMNS
    frame = _ensure_dataframe_columns(pd.DataFrame(rows), expected_columns)
    audit_frame = pd.DataFrame(audits, columns=WINDOW_AUDIT_COLUMNS)
    return frame, audit_frame


def _write_outputs(
    config: PreprocessorConfig,
    data_frame: pd.DataFrame,
    audit_frame: pd.DataFrame,
    output_csv_name: str,
    audit_csv_name: str,
    include_class: bool,
) -> None:
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    expected_columns = FINAL_TRAINING_COLUMNS if include_class else FINAL_INFERENCE_COLUMNS
    ordered = _ensure_dataframe_columns(data_frame.copy(), expected_columns)
    ordered.to_csv(config.processed_dir / output_csv_name, index=False)
    audit_frame.to_csv(config.processed_dir / audit_csv_name, index=False)
    schema = build_feature_schema(
        version=config.schema_version,
        window_size_seconds=config.window_size_seconds,
        stride_seconds=config.stride_seconds,
    )
    write_schema_file(schema, config.processed_dir / config.schema_file_name)


def preprocess_inference_capture(
    capture_file: str | Path,
    config: PreprocessorConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = config or PreprocessorConfig()
    capture_path = Path(capture_file)
    if not capture_path.exists():
        raise FileNotFoundError(f"Inference capture not found: {capture_path}")
    if not capture_path.is_file():
        raise ValueError(f"Inference capture path must be a file: {capture_path}")

    windows = iter_window_capture_file(
        path=capture_path,
        window_size_seconds=config.window_size_seconds,
        stride_seconds=config.stride_seconds,
        include_partial_final_window=config.include_partial_final_window,
        min_packets_per_window=config.min_packets_per_window,
    )
    return _build_frames_from_windows(windows, label=None, include_class=False)


def preprocess_training_corpus(config: PreprocessorConfig | None = None) -> pd.DataFrame:
    config = config or PreprocessorConfig()
    if not config.training_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {config.training_dir}")

    rows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []

    class_dirs = [path for path in sorted(config.training_dir.iterdir()) if path.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class folders found in {config.training_dir}")

    for class_dir in class_dirs:
        label = config.normalize_class_label(class_dir.name)
        capture_files = iter_capture_files(class_dir, recursive=config.recursive)
        for capture_file in capture_files:
            print(f"Processing training capture: {capture_file}")
            windows = iter_window_capture_file(
                path=capture_file,
                window_size_seconds=config.window_size_seconds,
                stride_seconds=config.stride_seconds,
                include_partial_final_window=config.include_partial_final_window,
                min_packets_per_window=config.min_packets_per_window,
            )
            frame, audit_frame = _build_frames_from_windows(windows, label=label, include_class=True)
            rows.extend(frame.to_dict(orient="records"))
            audits.extend(audit_frame.to_dict(orient="records"))

    frame = _ensure_dataframe_columns(pd.DataFrame(rows), FINAL_TRAINING_COLUMNS)
    audit_frame = pd.DataFrame(audits, columns=WINDOW_AUDIT_COLUMNS)
    _write_outputs(
        config=config,
        data_frame=frame,
        audit_frame=audit_frame,
        output_csv_name=config.training_csv_name,
        audit_csv_name=config.training_audit_csv_name,
        include_class=True,
    )
    return frame


def preprocess_inference_path(
    input_path: str | Path | None = None,
    config: PreprocessorConfig | None = None,
) -> pd.DataFrame:
    config = config or PreprocessorConfig()
    target = Path(input_path) if input_path is not None else config.inference_dir
    if not target.exists():
        raise FileNotFoundError(f"Inference input path not found: {target}")

    rows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    for capture_file in iter_capture_files(target, recursive=config.recursive):
        print(f"Processing inference capture: {capture_file}")
        frame, audit_frame = preprocess_inference_capture(capture_file=capture_file, config=config)
        rows.extend(frame.to_dict(orient="records"))
        audits.extend(audit_frame.to_dict(orient="records"))

    frame = _ensure_dataframe_columns(pd.DataFrame(rows), FINAL_INFERENCE_COLUMNS)
    audit_frame = pd.DataFrame(audits, columns=WINDOW_AUDIT_COLUMNS)
    _write_outputs(
        config=config,
        data_frame=frame,
        audit_frame=audit_frame,
        output_csv_name=config.inference_csv_name,
        audit_csv_name=config.inference_audit_csv_name,
        include_class=False,
    )
    return frame
