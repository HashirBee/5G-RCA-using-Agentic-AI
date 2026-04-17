from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import TrainingConfig


@dataclass(slots=True)
class DatasetBundle:
    features: pd.DataFrame
    target: pd.Series
    audit: pd.DataFrame
    feature_columns: list[str]


@dataclass(slots=True)
class SplitBundle:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_eval: pd.DataFrame
    y_eval: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_indices: list[int]
    eval_indices: list[int]
    test_indices: list[int]
    manifests: dict[str, pd.DataFrame]
    summary: dict[str, object]


REQUIRED_AUDIT_COLUMNS = {
    "source_file",
    "window_index",
    "label",
    "is_augmented",
}

OPTIONAL_AUGMENTATION_PARENT_COLUMNS = [
    "parent_window_index_left",
    "parent_window_index_right",
]


def load_training_bundle(config: TrainingConfig) -> DatasetBundle:
    if not config.features_path.exists():
        raise FileNotFoundError(f"Training features CSV not found: {config.features_path}")
    if not config.audit_path.exists():
        raise FileNotFoundError(f"Training audit CSV not found: {config.audit_path}")

    feature_frame = pd.read_csv(config.features_path)
    audit_frame = pd.read_csv(config.audit_path)
    if len(feature_frame) != len(audit_frame):
        raise ValueError("Feature CSV and audit CSV must contain the same number of rows.")

    if config.target_column not in feature_frame.columns:
        raise ValueError(f"Target column '{config.target_column}' not present in {config.features_path}.")

    missing_audit_columns = REQUIRED_AUDIT_COLUMNS.difference(audit_frame.columns)
    if missing_audit_columns:
        raise ValueError(f"Audit CSV is missing required columns: {sorted(missing_audit_columns)}")

    for column in OPTIONAL_AUGMENTATION_PARENT_COLUMNS:
        if column not in audit_frame.columns:
            audit_frame[column] = pd.NA

    feature_columns = [
        column
        for column in feature_frame.columns
        if column not in {config.target_column, config.description_column}
    ]
    if not feature_columns:
        raise ValueError("No numeric feature columns remain after removing target and description columns.")

    features = feature_frame.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce")
    target = feature_frame[config.target_column].astype(str)
    audit = audit_frame.copy()
    audit["label"] = audit["label"].astype(str)
    audit["is_augmented"] = audit["is_augmented"].fillna(False).astype(bool)

    if not target.equals(audit["label"]):
        raise ValueError("Feature target labels do not align with audit labels.")

    audit.attrs["has_augmentation_parent_mapping"] = all(
        column in audit_frame.columns and audit_frame[column].notna().any()
        for column in OPTIONAL_AUGMENTATION_PARENT_COLUMNS
    )

    return DatasetBundle(
        features=features,
        target=target,
        audit=audit,
        feature_columns=feature_columns,
    )


def build_splits(bundle: DatasetBundle, config: TrainingConfig) -> SplitBundle:
    original_mask = ~bundle.audit["is_augmented"]
    original_indices = bundle.audit.index[original_mask].to_list()
    original_targets = bundle.target.loc[original_indices]

    train_eval_indices, test_indices = train_test_split(
        original_indices,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=original_targets,
    )
    train_eval_targets = bundle.target.loc[train_eval_indices]
    eval_share_within_remaining = config.eval_size / (config.train_size + config.eval_size)
    train_original_indices, eval_indices = train_test_split(
        train_eval_indices,
        test_size=eval_share_within_remaining,
        random_state=config.random_state,
        stratify=train_eval_targets,
    )

    train_augmented_indices = _select_train_augmented_indices(bundle.audit, train_original_indices)
    train_indices = sorted([*train_original_indices, *train_augmented_indices])
    eval_indices = sorted(eval_indices)
    test_indices = sorted(test_indices)

    manifests = {
        "train": _build_manifest(bundle, train_indices, split_name="train"),
        "eval": _build_manifest(bundle, eval_indices, split_name="eval"),
        "test": _build_manifest(bundle, test_indices, split_name="test"),
    }
    summary = _build_split_summary(bundle, manifests, train_original_indices, train_augmented_indices)

    return SplitBundle(
        X_train=bundle.features.loc[train_indices].reset_index(drop=True),
        y_train=bundle.target.loc[train_indices].reset_index(drop=True),
        X_eval=bundle.features.loc[eval_indices].reset_index(drop=True),
        y_eval=bundle.target.loc[eval_indices].reset_index(drop=True),
        X_test=bundle.features.loc[test_indices].reset_index(drop=True),
        y_test=bundle.target.loc[test_indices].reset_index(drop=True),
        train_indices=train_indices,
        eval_indices=eval_indices,
        test_indices=test_indices,
        manifests=manifests,
        summary=summary,
    )


def _select_train_augmented_indices(audit_frame: pd.DataFrame, train_original_indices: list[int]) -> list[int]:
    train_lookup = {
        _row_key(source_file, window_index)
        for source_file, window_index in audit_frame.loc[train_original_indices, ["source_file", "window_index"]].itertuples(index=False)
    }

    eligible_indices: list[int] = []
    augmented_rows = audit_frame[audit_frame["is_augmented"]].copy()
    for dataset_index, row in augmented_rows.iterrows():
        left_parent = row["parent_window_index_left"]
        right_parent = row["parent_window_index_right"]
        if pd.isna(left_parent) or pd.isna(right_parent):
            continue

        left_key = _row_key(row["source_file"], int(left_parent))
        right_key = _row_key(row["source_file"], int(right_parent))
        if left_key in train_lookup and right_key in train_lookup:
            eligible_indices.append(int(dataset_index))

    return sorted(eligible_indices)


def _row_key(source_file: str, window_index: int) -> tuple[str, int]:
    return (str(source_file), int(window_index))


def _build_manifest(bundle: DatasetBundle, indices: list[int], split_name: str) -> pd.DataFrame:
    manifest = bundle.audit.loc[indices].copy()
    manifest.insert(0, "dataset_index", manifest.index.astype(int))
    manifest.insert(1, "split", split_name)
    return manifest.reset_index(drop=True)


def _build_split_summary(
    bundle: DatasetBundle,
    manifests: dict[str, pd.DataFrame],
    train_original_indices: list[int],
    train_augmented_indices: list[int],
) -> dict[str, object]:
    original_count = int((~bundle.audit["is_augmented"]).sum())
    augmented_count = int(bundle.audit["is_augmented"].sum())
    has_parent_mapping = bool(bundle.audit.attrs.get("has_augmentation_parent_mapping", False))
    return {
        "row_level_split_note": (
            "Rows are split stratified at the window level because grouped source-file splitting is not feasible "
            "with the current dataset. Congestion and normal traffic each have only one original PCAP source."
        ),
        "augmentation_parent_mapping_available": has_parent_mapping,
        "augmentation_selection_note": (
            "Augmented rows are eligible for training only when both parent windows are in the training-original split."
            if has_parent_mapping
            else "Augmentation parent lineage is unavailable in the audit CSV, so augmented rows are excluded from training to avoid split leakage."
        ),
        "train_original_row_count": len(train_original_indices),
        "train_augmented_row_count": len(train_augmented_indices),
        "original_row_count": original_count,
        "augmented_row_count": augmented_count,
        "feature_count": len(bundle.features.columns),
        "split_counts": {name: int(len(manifest)) for name, manifest in manifests.items()},
        "split_class_counts": {
            name: manifest["label"].value_counts().sort_index().to_dict()
            for name, manifest in manifests.items()
        },
        "split_augmented_counts": {
            name: {
                "original": int((~manifest["is_augmented"]).sum()),
                "augmented": int(manifest["is_augmented"].sum()),
            }
            for name, manifest in manifests.items()
        },
    }
