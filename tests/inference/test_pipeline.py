from __future__ import annotations

from pathlib import Path

from joblib import dump
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from inference.config import InferenceConfig
from inference.pipeline import run_inference_batch
from preprocessing.pipeline import WINDOW_AUDIT_COLUMNS
from preprocessing.schemas import FINAL_INFERENCE_COLUMNS, NUMERIC_FEATURE_COLUMNS


def _build_features_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row_index in range(2):
        row = {column: float(row_index + 1) for column in NUMERIC_FEATURE_COLUMNS}
        row["description"] = f"window {row_index}"
        rows.append(row)
    return pd.DataFrame(rows, columns=FINAL_INFERENCE_COLUMNS)


def _build_audit_frame(capture_file: Path) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_file": str(capture_file),
                "window_index": 0,
                "start_time": 0.0,
                "end_time": 2.0,
                "packet_count": 10,
                "label": None,
            },
            {
                "source_file": str(capture_file),
                "window_index": 1,
                "start_time": 2.0,
                "end_time": 4.0,
                "packet_count": 12,
                "label": None,
            },
        ],
        columns=WINDOW_AUDIT_COLUMNS,
    )


def test_run_inference_batch_writes_feature_and_prediction_csvs(monkeypatch, tmp_path) -> None:
    inference_dir = tmp_path / "data" / "inference"
    processed_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    inference_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    capture_files = [
        inference_dir / "sample.pcap",
        inference_dir / "nested" / "capture_two.pcapng",
    ]
    capture_files[0].write_bytes(b"")
    capture_files[1].parent.mkdir(parents=True)
    capture_files[1].write_bytes(b"")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )
    model.fit(
        pd.DataFrame(
            [
                {"window_packet_count": 1.0, "window_byte_count": 10.0},
                {"window_packet_count": 2.0, "window_byte_count": 20.0},
            ]
        ),
        pd.Series(["congestion", "normal traffic"]),
    )
    dump(model, models_dir / "best_model_extra_trees_tuned.joblib")

    def fake_preprocess_inference_capture(capture_file, config=None):
        return _build_features_frame(), _build_audit_frame(Path(capture_file))

    monkeypatch.setattr("inference.pipeline.preprocess_inference_capture", fake_preprocess_inference_capture)

    artifacts = run_inference_batch(InferenceConfig(project_root=tmp_path))

    assert len(artifacts) == 2

    feature_paths = sorted(Path(artifact.features_csv_path).name for artifact in artifacts)
    prediction_paths = sorted(Path(artifact.predictions_csv_path).name for artifact in artifacts)
    assert feature_paths == ["inf_nested__capture_two.csv", "inf_sample.csv"]
    assert prediction_paths == ["pred_nested__capture_two.csv", "pred_sample.csv"]

    feature_frame = pd.read_csv(processed_dir / "inf_sample.csv")
    prediction_frame = pd.read_csv(inference_dir / "pred_sample.csv")

    assert list(feature_frame.columns) == FINAL_INFERENCE_COLUMNS
    assert prediction_frame["predicted_class"].tolist() == ["congestion", "congestion"]
    assert "description" in prediction_frame.columns
    assert "probability_congestion" in prediction_frame.columns
    assert "probability_normal_traffic" in prediction_frame.columns
