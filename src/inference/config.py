from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class InferenceConfig:
    project_root: Path | str = field(default_factory=lambda: Path.cwd())
    input_path: Path | str | None = None
    model_filename: str = "best_model_extra_trees_tuned.joblib"
    processed_feature_prefix: str = "inf_"
    prediction_prefix: str = "pred_"
    window_size_seconds: float = 2.0
    stride_seconds: float = 2.0
    recursive: bool = True
    include_partial_final_window: bool = True
    min_packets_per_window: int = 1

    inference_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    target_path: Path = field(init=False)
    model_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.inference_dir = self.project_root / "data" / "inference"
        self.processed_dir = self.project_root / "data" / "processed"
        self.models_dir = self.project_root / "models"
        self.target_path = (
            Path(self.input_path).resolve() if self.input_path is not None else self.inference_dir
        )
        self.model_path = self.models_dir / self.model_filename
