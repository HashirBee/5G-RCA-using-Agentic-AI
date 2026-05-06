from __future__ import annotations

import pandas as pd

from training.config import TrainingConfig
from training.data import DatasetBundle, _select_train_augmented_indices, build_splits, load_training_bundle


def test_load_training_bundle_excludes_description_from_features(tmp_path) -> None:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {"feature_a": 1.0, "feature_b": 2.0, "description": "ignore me", "class": "congestion"},
            {"feature_a": 3.0, "feature_b": 4.0, "description": "ignore me too", "class": "normal traffic"},
        ]
    ).to_csv(processed_dir / "training_features_augmented.csv", index=False)
    pd.DataFrame(
        [
            {
                "source_file": "a.pcap",
                "window_index": 0,
                "label": "congestion",
                "is_augmented": False,
                "parent_window_index_left": pd.NA,
                "parent_window_index_right": pd.NA,
            },
            {
                "source_file": "b.pcap",
                "window_index": 0,
                "label": "normal traffic",
                "is_augmented": False,
                "parent_window_index_left": pd.NA,
                "parent_window_index_right": pd.NA,
            },
        ]
    ).to_csv(processed_dir / "training_window_audit_augmented.csv", index=False)

    bundle = load_training_bundle(TrainingConfig(project_root=tmp_path))

    assert bundle.feature_columns == ["feature_a", "feature_b"]
    assert list(bundle.features.columns) == ["feature_a", "feature_b"]
    assert bundle.target.tolist() == ["congestion", "normal traffic"]


def test_load_training_bundle_tolerates_missing_augmentation_parent_columns(tmp_path) -> None:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {"feature_a": 1.0, "feature_b": 2.0, "description": "ignore me", "class": "congestion"},
            {"feature_a": 3.0, "feature_b": 4.0, "description": "ignore me too", "class": "normal traffic"},
        ]
    ).to_csv(processed_dir / "training_features_augmented.csv", index=False)
    pd.DataFrame(
        [
            {
                "source_file": "a.pcap",
                "window_index": 0,
                "label": "congestion",
                "is_augmented": False,
            },
            {
                "source_file": "b.pcap",
                "window_index": 0,
                "label": "normal traffic",
                "is_augmented": True,
            },
        ]
    ).to_csv(processed_dir / "training_window_audit_augmented.csv", index=False)

    bundle = load_training_bundle(TrainingConfig(project_root=tmp_path))

    assert "parent_window_index_left" in bundle.audit.columns
    assert "parent_window_index_right" in bundle.audit.columns
    assert bundle.audit["parent_window_index_left"].isna().all()
    assert bundle.audit["parent_window_index_right"].isna().all()
    assert bundle.audit.attrs["has_augmentation_parent_mapping"] is False


def test_select_train_augmented_indices_requires_both_parents_in_training() -> None:
    audit = pd.DataFrame(
        [
            {
                "source_file": "sample.pcap",
                "window_index": 0,
                "label": "congestion",
                "is_augmented": False,
                "parent_window_index_left": pd.NA,
                "parent_window_index_right": pd.NA,
            },
            {
                "source_file": "sample.pcap",
                "window_index": 1,
                "label": "congestion",
                "is_augmented": False,
                "parent_window_index_left": pd.NA,
                "parent_window_index_right": pd.NA,
            },
            {
                "source_file": "sample.pcap",
                "window_index": 2,
                "label": "congestion",
                "is_augmented": False,
                "parent_window_index_left": pd.NA,
                "parent_window_index_right": pd.NA,
            },
            {
                "source_file": "sample.pcap",
                "window_index": -1,
                "label": "congestion",
                "is_augmented": True,
                "parent_window_index_left": 0,
                "parent_window_index_right": 1,
            },
            {
                "source_file": "sample.pcap",
                "window_index": -1,
                "label": "congestion",
                "is_augmented": True,
                "parent_window_index_left": 1,
                "parent_window_index_right": 2,
            },
        ]
    )

    selected = _select_train_augmented_indices(audit, train_original_indices=[0, 1])

    assert selected == [3]


def test_build_splits_keeps_eval_and_test_original_only() -> None:
    original_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    labels = ["congestion", "flooding attack", "normal traffic"]
    row_index = 0
    for label_index, label in enumerate(labels):
        for window_index in range(12):
            original_rows.append(
                {
                    "feature_a": float(label_index + window_index),
                    "feature_b": float(window_index),
                }
            )
            audit_rows.append(
                {
                    "source_file": f"{label}.pcap",
                    "window_index": window_index,
                    "label": label,
                    "is_augmented": False,
                    "parent_window_index_left": pd.NA,
                    "parent_window_index_right": pd.NA,
                }
            )
            row_index += 1

    for label_index, label in enumerate(labels):
        for parent_left, parent_right in [(0, 1), (1, 2)]:
            original_rows.append(
                {
                    "feature_a": float(label_index + 100),
                    "feature_b": float(parent_left + parent_right),
                }
            )
            audit_rows.append(
                {
                    "source_file": f"{label}.pcap",
                    "window_index": -1,
                    "label": label,
                    "is_augmented": True,
                    "parent_window_index_left": parent_left,
                    "parent_window_index_right": parent_right,
                }
            )

    bundle = DatasetBundle(
        features=pd.DataFrame(original_rows),
        target=pd.Series([row["label"] for row in audit_rows], dtype="string"),
        audit=pd.DataFrame(audit_rows),
        feature_columns=["feature_a", "feature_b"],
    )

    splits = build_splits(bundle, TrainingConfig(project_root=".", random_state=7))

    assert not splits.manifests["eval"]["is_augmented"].any()
    assert not splits.manifests["test"]["is_augmented"].any()
    assert list(splits.X_train.columns) == ["feature_a", "feature_b"]
