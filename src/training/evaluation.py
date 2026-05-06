from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(slots=True)
class EvaluationResult:
    metrics: dict[str, float]
    report_frame: pd.DataFrame
    predictions: np.ndarray
    score_matrix: np.ndarray | None


def evaluate_classifier(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    labels: list[str],
) -> EvaluationResult:
    predictions = estimator.predict(X)
    score_matrix = _extract_score_matrix(estimator, X, labels)

    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, predictions, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y, predictions, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y, predictions, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y, predictions, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(y, predictions, average="weighted", zero_division=0)),
    }
    if score_matrix is not None:
        y_binary = label_binarize(y, classes=labels)
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_binary, score_matrix, multi_class="ovr", average="macro")
        )
        metrics["average_precision_macro"] = float(
            average_precision_score(y_binary, score_matrix, average="macro")
        )

    report = classification_report(
        y,
        predictions,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    report_frame = pd.DataFrame(report).transpose().reset_index(names="label")
    return EvaluationResult(
        metrics=metrics,
        report_frame=report_frame,
        predictions=np.asarray(predictions),
        score_matrix=score_matrix,
    )


def save_confusion_matrix_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
    *,
    normalize: bool,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true" if normalize else None)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_multiclass_roc_plot(
    y_true: pd.Series,
    score_matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
    *,
    title: str,
) -> None:
    y_binary = label_binarize(y_true, classes=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_binary[:, class_index], score_matrix[:, class_index])
        ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_binary[:, class_index], score_matrix[:, class_index]):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_multiclass_precision_recall_plot(
    y_true: pd.Series,
    score_matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
    *,
    title: str,
) -> None:
    y_binary = label_binarize(y_true, classes=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, label in enumerate(labels):
        precision, recall, _ = precision_recall_curve(y_binary[:, class_index], score_matrix[:, class_index])
        ap = average_precision_score(y_binary[:, class_index], score_matrix[:, class_index])
        ax.plot(recall, precision, label=f"{label} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_feature_importance_plot(
    estimator,
    feature_columns: list[str],
    output_path: Path,
    *,
    title: str,
    top_n: int = 20,
) -> None:
    model = estimator.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return

    frame = (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(frame["feature"], frame["importance"], color="#4C78A8")
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_metric_comparison_plot(
    comparison_frame: pd.DataFrame,
    output_path: Path,
    *,
    metric_column: str,
    title: str,
) -> None:
    ordered = comparison_frame.sort_values(metric_column, ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(ordered["model_name"], ordered[metric_column], color="#72B7B2")
    ax.set_ylabel(metric_column.replace("_", " ").title())
    ax.set_title(title)
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_split_distribution_plot(
    manifests: dict[str, pd.DataFrame],
    output_path: Path,
    *,
    title: str,
) -> None:
    records: list[dict[str, object]] = []
    for split_name, manifest in manifests.items():
        class_counts = manifest["label"].value_counts().sort_index()
        for label, count in class_counts.items():
            records.append({"split": split_name, "label": label, "count": count})

    frame = pd.DataFrame(records)
    pivoted = frame.pivot(index="split", columns="label", values="count").fillna(0).sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    pivoted.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
    ax.set_ylabel("Row count")
    ax.set_title(title)
    ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_split_augmentation_plot(
    manifests: dict[str, pd.DataFrame],
    output_path: Path,
    *,
    title: str,
) -> None:
    rows: list[dict[str, object]] = []
    for split_name, manifest in manifests.items():
        rows.append(
            {
                "split": split_name,
                "original": int((~manifest["is_augmented"]).sum()),
                "augmented": int(manifest["is_augmented"].sum()),
            }
        )
    frame = pd.DataFrame(rows).set_index("split").sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    frame.plot(kind="bar", stacked=True, ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Row count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _extract_score_matrix(estimator, X: pd.DataFrame, labels: list[str]) -> np.ndarray | None:
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X)
        return _coerce_score_matrix(probabilities, labels)
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        return _coerce_score_matrix(scores, labels)
    return None


def _coerce_score_matrix(raw_scores, labels: list[str]) -> np.ndarray:
    scores = np.asarray(raw_scores)
    if scores.ndim == 1:
        scores = np.column_stack([1.0 - scores, scores])
    if scores.shape[1] != len(labels):
        raise ValueError(
            f"Expected score matrix width {len(labels)} for labels {labels}, received shape {scores.shape}."
        )
    return scores
