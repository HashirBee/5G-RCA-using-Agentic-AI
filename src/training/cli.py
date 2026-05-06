from __future__ import annotations

import argparse
from pathlib import Path

from .config import TrainingConfig
from .pipeline import train_classifiers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train 5G window classifiers with MLflow tracking.")
    parser.add_argument("--project-root", default=".", help="Project root containing data/processed.")
    parser.add_argument("--experiment-name", default="fiveg-window-classification")
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="MLflow tracking URI. Defaults to local mlruns/ store if omitted.",
    )
    parser.add_argument(
        "--mlflow-tracking-username",
        default=None,
        help="MLflow tracking username. Falls back to MLFLOW_TRACKING_USERNAME env var.",
    )
    parser.add_argument(
        "--mlflow-tracking-password",
        default=None,
        help="MLflow tracking password/token. Falls back to MLFLOW_TRACKING_PASSWORD env var.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--tuning-top-n", type=int, default=2, help="Number of top baseline models to tune.")
    parser.add_argument("--tuning-iterations", type=int, default=16, help="Randomized search iterations per tuned model.")
    parser.add_argument("--tuning-cv-folds", type=int, default=5, help="Cross-validation folds for tuning on the training split.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = TrainingConfig(
        project_root=Path(args.project_root).resolve(),
        experiment_name=str(args.experiment_name),
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        mlflow_tracking_username=args.mlflow_tracking_username,
        mlflow_tracking_password=args.mlflow_tracking_password,
        random_state=int(args.random_state),
        tuning_top_n=int(args.tuning_top_n),
        tuning_iterations=int(args.tuning_iterations),
        tuning_cv_folds=int(args.tuning_cv_folds),
    )
    summary = train_classifiers(config)
    print(f"Experiment: {summary.experiment_name}")
    print(f"Tracking URI: {summary.tracking_uri}")
    print(f"Parent run id: {summary.parent_run_id}")
    print(f"Best model: {summary.best_model_name}")
    print(f"Best model path: {summary.best_model_path}")
    print(f"Comparison CSV: {summary.comparison_csv_path}")


if __name__ == "__main__":
    main()
