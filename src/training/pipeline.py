from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from joblib import dump
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from .config import TrainingConfig
from .data import build_splits, load_training_bundle
from .evaluation import (
    EvaluationResult,
    evaluate_classifier,
    save_confusion_matrix_plot,
    save_feature_importance_plot,
    save_metric_comparison_plot,
    save_multiclass_precision_recall_plot,
    save_multiclass_roc_plot,
    save_split_augmentation_plot,
    save_split_distribution_plot,
)
from .models import ModelSpec, build_model_specs


@dataclass(slots=True)
class TrainingRunSummary:
    parent_run_id: str
    best_model_name: str
    best_model_path: str
    experiment_name: str
    tracking_uri: str
    comparison_csv_path: str


@dataclass(slots=True)
class CandidateResult:
    model_name: str
    candidate_name: str
    stage: str
    estimator: object
    local_model_path: Path
    eval_result: EvaluationResult
    supports_feature_importance: bool

    def to_row(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "candidate_name": self.candidate_name,
            "stage": self.stage,
            "local_model_path": str(self.local_model_path),
            **{f"eval_{name}": value for name, value in self.eval_result.metrics.items()},
        }


def train_classifiers(config: TrainingConfig | None = None) -> TrainingRunSummary:
    config = config or TrainingConfig()
    config.models_dir.mkdir(parents=True, exist_ok=True)
    config.mlruns_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    if config.mlflow_tracking_username:
        os.environ["MLFLOW_TRACKING_USERNAME"] = config.mlflow_tracking_username
    if config.mlflow_tracking_password:
        os.environ["MLFLOW_TRACKING_PASSWORD"] = config.mlflow_tracking_password
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    bundle = load_training_bundle(config)
    splits = build_splits(bundle, config)
    labels = sorted(splits.y_train.unique())
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")

    with TemporaryDirectory(prefix="fiveg_training_artifacts_") as temp_dir:
        artifact_root = Path(temp_dir)
        data_artifact_dir = artifact_root / "dataset"
        data_artifact_dir.mkdir(parents=True, exist_ok=True)

        _write_dataset_artifacts(data_artifact_dir, splits)
        run_name = f"window_classifier_benchmark_{timestamp}"
        with mlflow.start_run(run_name=run_name) as parent_run:
            parent_run_id = parent_run.info.run_id
            mlflow.log_params(
                {
                    "features_csv": config.features_csv_name,
                    "audit_csv": config.audit_csv_name,
                    "target_column": config.target_column,
                    "description_column_skipped": config.description_column,
                    "train_size": config.train_size,
                    "eval_size": config.eval_size,
                    "test_size": config.test_size,
                    "random_state": config.random_state,
                    "primary_metric": config.primary_metric,
                    "feature_count": len(bundle.feature_columns),
                    "train_row_count": len(splits.X_train),
                    "eval_row_count": len(splits.X_eval),
                    "test_row_count": len(splits.X_test),
                    "tuning_top_n": config.tuning_top_n,
                    "tuning_iterations": config.tuning_iterations,
                    "tuning_cv_folds": config.tuning_cv_folds,
                }
            )
            mlflow.log_artifacts(str(data_artifact_dir), artifact_path="dataset")

            model_specs = build_model_specs(config.random_state)
            spec_by_name = {model_spec.name: model_spec for model_spec in model_specs}

            baseline_results = [
                _fit_and_log_candidate(
                    config=config,
                    model_spec=model_spec,
                    candidate_name=model_spec.name,
                    stage="baseline",
                    splits=splits,
                    labels=labels,
                    feature_columns=bundle.feature_columns,
                    artifact_root=artifact_root,
                )
                for model_spec in model_specs
            ]

            baseline_frame = _build_comparison_frame(baseline_results, config.primary_metric)
            top_model_specs = _select_top_model_specs(
                baseline_frame=baseline_frame,
                model_specs=spec_by_name,
                top_n=config.tuning_top_n,
            )

            tuned_results = [
                _tune_and_log_candidate(
                    config=config,
                    model_spec=model_spec,
                    splits=splits,
                    labels=labels,
                    feature_columns=bundle.feature_columns,
                    artifact_root=artifact_root,
                )
                for model_spec in top_model_specs
            ]

            comparison_frame = _build_comparison_frame(
                [*baseline_results, *tuned_results],
                config.primary_metric,
            )
            comparison_csv_path = config.reports_dir / f"model_comparison_{timestamp}.csv"
            comparison_frame.to_csv(comparison_csv_path, index=False)

            comparison_plot_path = artifact_root / "model_comparison.png"
            save_metric_comparison_plot(
                comparison_frame.assign(model_name=comparison_frame["candidate_name"]),
                comparison_plot_path,
                metric_column=f"eval_{config.primary_metric}",
                title="Evaluation Macro F1 Across Baseline And Tuned Candidates",
            )
            mlflow.log_artifact(str(comparison_csv_path), artifact_path="summary")
            mlflow.log_artifact(str(comparison_plot_path), artifact_path="summary")

            best_candidate = max(
                [*baseline_results, *tuned_results],
                key=lambda result: result.eval_result.metrics[config.primary_metric],
            )
            final_test_result = evaluate_classifier(
                best_candidate.estimator,
                splits.X_test,
                splits.y_test,
                labels=labels,
            )

            final_artifact_dir = artifact_root / f"{best_candidate.candidate_name}_final_test"
            final_artifact_dir.mkdir(parents=True, exist_ok=True)
            _write_model_artifacts(
                model_artifact_dir=final_artifact_dir,
                estimator=best_candidate.estimator,
                model_name=best_candidate.candidate_name,
                labels=labels,
                feature_columns=bundle.feature_columns,
                splits=splits,
                eval_result=best_candidate.eval_result,
                test_result=final_test_result,
                supports_feature_importance=best_candidate.supports_feature_importance,
            )

            best_model_path = config.models_dir / f"{config.save_best_model_prefix}{best_candidate.local_model_path.name}"
            copy2(best_candidate.local_model_path, best_model_path)

            best_summary_payload = {
                **best_candidate.to_row(),
                **{f"test_{name}": value for name, value in final_test_result.metrics.items()},
                "selection_policy": "best evaluation candidate after tuning top-2 baseline models on training data only",
            }
            best_summary_path = artifact_root / "best_model_summary.json"
            best_summary_path.write_text(
                json.dumps(best_summary_payload, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(best_summary_path), artifact_path="summary")
            mlflow.log_artifacts(str(final_artifact_dir), artifact_path="final_test")

            with mlflow.start_run(run_name=f"{best_candidate.candidate_name}_final_test", nested=True):
                mlflow.log_param("selected_candidate_name", best_candidate.candidate_name)
                mlflow.log_param("selected_stage", best_candidate.stage)
                mlflow.log_param("selected_model_name", best_candidate.model_name)
                mlflow.log_metric(
                    "selected_eval_primary_metric",
                    float(best_candidate.eval_result.metrics[config.primary_metric]),
                )
                mlflow.log_metrics({f"test_{name}": value for name, value in final_test_result.metrics.items()})
                mlflow.log_artifact(str(best_candidate.local_model_path), artifact_path="local_models")
                input_example = splits.X_train.head(5)
                signature = infer_signature(input_example, best_candidate.estimator.predict(input_example))
                mlflow.sklearn.log_model(
                    sk_model=best_candidate.estimator,
                    name="model",
                    signature=signature,
                    input_example=input_example,
                )

            mlflow.log_param("best_model_name", best_candidate.candidate_name)
            mlflow.log_metric(
                f"best_eval_{config.primary_metric}",
                float(best_candidate.eval_result.metrics[config.primary_metric]),
            )
            mlflow.log_metric(
                f"best_test_{config.primary_metric}",
                float(final_test_result.metrics[config.primary_metric]),
            )

    return TrainingRunSummary(
        parent_run_id=parent_run_id,
        best_model_name=best_candidate.candidate_name,
        best_model_path=str(best_model_path),
        experiment_name=config.experiment_name,
        tracking_uri=str(config.mlflow_tracking_uri),
        comparison_csv_path=str(comparison_csv_path),
    )


def _build_comparison_frame(results: list[CandidateResult], primary_metric: str) -> pd.DataFrame:
    return pd.DataFrame([result.to_row() for result in results]).sort_values(
        f"eval_{primary_metric}",
        ascending=False,
    )


def _select_top_model_specs(
    *,
    baseline_frame: pd.DataFrame,
    model_specs: dict[str, ModelSpec],
    top_n: int,
) -> list[ModelSpec]:
    top_model_names = baseline_frame["model_name"].head(top_n).tolist()
    return [model_specs[name] for name in top_model_names]


def _fit_and_log_candidate(
    *,
    config: TrainingConfig,
    model_spec: ModelSpec,
    candidate_name: str,
    stage: str,
    splits,
    labels: list[str],
    feature_columns: list[str],
    artifact_root: Path,
) -> CandidateResult:
    model_artifact_dir = artifact_root / candidate_name
    model_artifact_dir.mkdir(parents=True, exist_ok=True)

    estimator = clone(model_spec.estimator)
    fit_kwargs = _build_fit_kwargs(model_spec=model_spec, y_train=splits.y_train)
    estimator.fit(splits.X_train, splits.y_train, **fit_kwargs)

    eval_result = evaluate_classifier(estimator, splits.X_eval, splits.y_eval, labels=labels)
    local_model_path = config.models_dir / f"{candidate_name}.joblib"
    dump(estimator, local_model_path)

    _write_model_artifacts(
        model_artifact_dir=model_artifact_dir,
        estimator=estimator,
        model_name=candidate_name,
        labels=labels,
        feature_columns=feature_columns,
        splits=splits,
        eval_result=eval_result,
        test_result=None,
        supports_feature_importance=model_spec.supports_feature_importance,
    )

    with mlflow.start_run(run_name=candidate_name, nested=True):
        mlflow.log_param("model_name", model_spec.name)
        mlflow.log_param("candidate_name", candidate_name)
        mlflow.log_param("training_stage", stage)
        mlflow.log_param("model_class", estimator.named_steps["model"].__class__.__name__)
        mlflow.log_dict(estimator.get_params(deep=True), f"params/{candidate_name}_params.json")
        mlflow.log_metrics({f"eval_{name}": value for name, value in eval_result.metrics.items()})
        mlflow.log_artifact(str(local_model_path), artifact_path="local_models")
        mlflow.log_artifacts(str(model_artifact_dir), artifact_path="artifacts")

        input_example = splits.X_train.head(5)
        signature = infer_signature(input_example, estimator.predict(input_example))
        mlflow.sklearn.log_model(
            sk_model=estimator,
            name="model",
            signature=signature,
            input_example=input_example,
        )

    return CandidateResult(
        model_name=model_spec.name,
        candidate_name=candidate_name,
        stage=stage,
        estimator=estimator,
        local_model_path=local_model_path,
        eval_result=eval_result,
        supports_feature_importance=model_spec.supports_feature_importance,
    )


def _tune_and_log_candidate(
    *,
    config: TrainingConfig,
    model_spec: ModelSpec,
    splits,
    labels: list[str],
    feature_columns: list[str],
    artifact_root: Path,
) -> CandidateResult:
    candidate_name = f"{model_spec.name}_tuned"
    tuning_distributions = model_spec.tuning_distributions or {}
    if not tuning_distributions:
        raise ValueError(f"No tuning distributions defined for model '{model_spec.name}'.")

    cv = StratifiedKFold(
        n_splits=config.tuning_cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    search = RandomizedSearchCV(
        estimator=clone(model_spec.estimator),
        param_distributions=tuning_distributions,
        n_iter=config.tuning_iterations,
        scoring="f1_macro",
        n_jobs=-1,
        cv=cv,
        refit=True,
        random_state=config.random_state,
    )
    fit_kwargs = _build_fit_kwargs(model_spec=model_spec, y_train=splits.y_train)
    search.fit(splits.X_train, splits.y_train, **fit_kwargs)

    estimator = search.best_estimator_
    eval_result = evaluate_classifier(estimator, splits.X_eval, splits.y_eval, labels=labels)
    local_model_path = config.models_dir / f"{candidate_name}.joblib"
    dump(estimator, local_model_path)

    model_artifact_dir = artifact_root / candidate_name
    model_artifact_dir.mkdir(parents=True, exist_ok=True)
    _write_model_artifacts(
        model_artifact_dir=model_artifact_dir,
        estimator=estimator,
        model_name=candidate_name,
        labels=labels,
        feature_columns=feature_columns,
        splits=splits,
        eval_result=eval_result,
        test_result=None,
        supports_feature_importance=model_spec.supports_feature_importance,
    )

    cv_results_path = model_artifact_dir / "tuning_cv_results.csv"
    (
        pd.DataFrame(search.cv_results_)
        .sort_values(["rank_test_score", "mean_test_score"], ascending=[True, False])
        .to_csv(cv_results_path, index=False)
    )
    best_params_path = model_artifact_dir / "best_params.json"
    best_params_path.write_text(json.dumps(search.best_params_, indent=2), encoding="utf-8")
    tuning_summary_path = model_artifact_dir / "tuning_summary.json"
    tuning_summary_path.write_text(
        json.dumps(
            {
                "best_cv_macro_f1": float(search.best_score_),
                "best_params": search.best_params_,
                "n_iter": config.tuning_iterations,
                "cv_folds": config.tuning_cv_folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with mlflow.start_run(run_name=candidate_name, nested=True):
        mlflow.log_param("model_name", model_spec.name)
        mlflow.log_param("candidate_name", candidate_name)
        mlflow.log_param("training_stage", "tuned")
        mlflow.log_param("tuning_cv_folds", config.tuning_cv_folds)
        mlflow.log_param("tuning_iterations", config.tuning_iterations)
        mlflow.log_param("model_class", estimator.named_steps["model"].__class__.__name__)
        mlflow.log_metric("cv_best_macro_f1", float(search.best_score_))
        mlflow.log_metrics({f"eval_{name}": value for name, value in eval_result.metrics.items()})
        mlflow.log_dict(search.best_params_, f"params/{candidate_name}_best_params.json")
        mlflow.log_artifact(str(local_model_path), artifact_path="local_models")
        mlflow.log_artifacts(str(model_artifact_dir), artifact_path="artifacts")

        input_example = splits.X_train.head(5)
        signature = infer_signature(input_example, estimator.predict(input_example))
        mlflow.sklearn.log_model(
            sk_model=estimator,
            name="model",
            signature=signature,
            input_example=input_example,
        )

    return CandidateResult(
        model_name=model_spec.name,
        candidate_name=candidate_name,
        stage="tuned",
        estimator=estimator,
        local_model_path=local_model_path,
        eval_result=eval_result,
        supports_feature_importance=model_spec.supports_feature_importance,
    )


def _build_fit_kwargs(*, model_spec: ModelSpec, y_train: pd.Series) -> dict[str, object]:
    if not model_spec.use_balanced_sample_weight:
        return {}
    return {"model__sample_weight": compute_sample_weight("balanced", y=y_train)}


def _write_dataset_artifacts(dataset_dir: Path, splits) -> None:
    split_summary_path = dataset_dir / "split_summary.json"
    split_summary_path.write_text(json.dumps(splits.summary, indent=2), encoding="utf-8")

    limitations_path = dataset_dir / "limitations.txt"
    limitations_path.write_text(
        (
            "The requested 70/20/10 split uses stratified window-level rows rather than strict source-file grouping.\n"
            "This fallback is necessary because congestion and normal traffic each have only one original PCAP source.\n"
            "Augmented rows are training-only and are included only when both of their parent windows belong to the training-original split.\n"
            "Hyperparameter tuning is performed on the training split only through cross-validation, while the evaluation split is used for model selection and the test split is held out until the final selected candidate.\n"
        ),
        encoding="utf-8",
    )

    for split_name, manifest in splits.manifests.items():
        manifest.to_csv(dataset_dir / f"{split_name}_manifest.csv", index=False)

    save_split_distribution_plot(
        splits.manifests,
        dataset_dir / "split_class_distribution.png",
        title="Class Distribution Across Splits",
    )
    save_split_augmentation_plot(
        splits.manifests,
        dataset_dir / "split_augmentation_distribution.png",
        title="Original vs Augmented Rows Across Splits",
    )


def _write_model_artifacts(
    *,
    model_artifact_dir: Path,
    estimator,
    model_name: str,
    labels: list[str],
    feature_columns: list[str],
    splits,
    eval_result: EvaluationResult | None,
    test_result: EvaluationResult | None,
    supports_feature_importance: bool,
) -> None:
    metrics_payload: dict[str, object] = {}

    if eval_result is not None:
        eval_result.report_frame.to_csv(model_artifact_dir / "eval_classification_report.csv", index=False)
        metrics_payload["eval_metrics"] = eval_result.metrics
        save_confusion_matrix_plot(
            splits.y_eval,
            eval_result.predictions,
            labels,
            model_artifact_dir / "eval_confusion_matrix.png",
            normalize=False,
            title=f"{model_name} Evaluation Confusion Matrix",
        )
        save_confusion_matrix_plot(
            splits.y_eval,
            eval_result.predictions,
            labels,
            model_artifact_dir / "eval_confusion_matrix_normalized.png",
            normalize=True,
            title=f"{model_name} Evaluation Confusion Matrix (Normalized)",
        )
        if eval_result.score_matrix is not None:
            save_multiclass_roc_plot(
                splits.y_eval,
                eval_result.score_matrix,
                labels,
                model_artifact_dir / "eval_roc_curve.png",
                title=f"{model_name} Evaluation ROC Curves",
            )
            save_multiclass_precision_recall_plot(
                splits.y_eval,
                eval_result.score_matrix,
                labels,
                model_artifact_dir / "eval_precision_recall_curve.png",
                title=f"{model_name} Evaluation Precision-Recall Curves",
            )

    if test_result is not None:
        test_result.report_frame.to_csv(model_artifact_dir / "test_classification_report.csv", index=False)
        metrics_payload["test_metrics"] = test_result.metrics
        save_confusion_matrix_plot(
            splits.y_test,
            test_result.predictions,
            labels,
            model_artifact_dir / "test_confusion_matrix.png",
            normalize=False,
            title=f"{model_name} Test Confusion Matrix",
        )
        save_confusion_matrix_plot(
            splits.y_test,
            test_result.predictions,
            labels,
            model_artifact_dir / "test_confusion_matrix_normalized.png",
            normalize=True,
            title=f"{model_name} Test Confusion Matrix (Normalized)",
        )
        if test_result.score_matrix is not None:
            save_multiclass_roc_plot(
                splits.y_test,
                test_result.score_matrix,
                labels,
                model_artifact_dir / "test_roc_curve.png",
                title=f"{model_name} Test ROC Curves",
            )
            save_multiclass_precision_recall_plot(
                splits.y_test,
                test_result.score_matrix,
                labels,
                model_artifact_dir / "test_precision_recall_curve.png",
                title=f"{model_name} Test Precision-Recall Curves",
            )

    if metrics_payload:
        (model_artifact_dir / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2),
            encoding="utf-8",
        )

    if supports_feature_importance:
        save_feature_importance_plot(
            estimator,
            feature_columns,
            model_artifact_dir / "feature_importance.png",
            title=f"{model_name} Feature Importance",
        )
