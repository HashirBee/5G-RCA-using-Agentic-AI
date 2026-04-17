from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CLASS_LABEL_MAP = {
    "congestion": "congestion",
    "normal_traffic": "normal traffic",
    "normal traffic": "normal traffic",
    "flooding_attack": "flooding attack",
    "flooding attack": "flooding attack",
}


@dataclass(slots=True)
class PreprocessorConfig:
    """Configuration shared by training and inference preprocessing."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    training_dir: Path = field(init=False)
    inference_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    window_size_seconds: float = 2.0
    stride_seconds: float = 2.0
    recursive: bool = True
    include_partial_final_window: bool = True
    min_packets_per_window: int = 1
    schema_version: str = "1.0.0"
    class_label_map: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_LABEL_MAP)
    )
    training_csv_name: str = "training_features.csv"
    inference_csv_name: str = "inference_features.csv"
    training_audit_csv_name: str = "training_window_audit.csv"
    inference_audit_csv_name: str = "inference_window_audit.csv"
    schema_file_name: str = "feature_schema.json"

    def __post_init__(self) -> None:
        self.training_dir = self.project_root / "data" / "training"
        self.inference_dir = self.project_root / "data" / "inference"
        self.processed_dir = self.project_root / "data" / "processed"

    def normalize_class_label(self, folder_name: str) -> str:
        normalized = folder_name.strip().lower()
        return self.class_label_map.get(normalized, normalized.replace("_", " "))
