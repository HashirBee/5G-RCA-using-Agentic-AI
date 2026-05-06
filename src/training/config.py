from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    project_root: Path | str = field(default_factory=lambda: Path.cwd())
    processed_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    mlruns_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    features_csv_name: str = "training_features_augmented.csv"
    audit_csv_name: str = "training_window_audit_augmented.csv"
    target_column: str = "class"
    description_column: str = "description"

    train_size: float = 0.7
    eval_size: float = 0.2
    test_size: float = 0.1
    random_state: int = 42

    experiment_name: str = "fiveg-window-classification"
    mlflow_tracking_uri: str | None = None
    mlflow_tracking_username: str | None = None
    mlflow_tracking_password: str | None = None
    primary_metric: str = "macro_f1"
    save_best_model_prefix: str = "best_model_"
    tuning_top_n: int = 2
    tuning_iterations: int = 16
    tuning_cv_folds: int = 5

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.processed_dir = self.project_root / "data" / "processed"
        self.models_dir = self.project_root / "models"
        self.mlruns_dir = self.project_root / "mlruns"
        self.reports_dir = self.project_root / "reports" / "training"
        if self.mlflow_tracking_uri is None:
            self.mlflow_tracking_uri = self.mlruns_dir.resolve().as_uri()
        if self.mlflow_tracking_username is None:
            self.mlflow_tracking_username = os.getenv("MLFLOW_TRACKING_USERNAME")
        if self.mlflow_tracking_password is None:
            self.mlflow_tracking_password = os.getenv("MLFLOW_TRACKING_PASSWORD")

        total = self.train_size + self.eval_size + self.test_size
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train_size + eval_size + test_size must equal 1.0")
        if self.tuning_top_n < 1:
            raise ValueError("tuning_top_n must be at least 1.")
        if self.tuning_iterations < 1:
            raise ValueError("tuning_iterations must be at least 1.")
        if self.tuning_cv_folds < 2:
            raise ValueError("tuning_cv_folds must be at least 2.")

    @property
    def features_path(self) -> Path:
        return self.processed_dir / self.features_csv_name

    @property
    def audit_path(self) -> Path:
        return self.processed_dir / self.audit_csv_name
