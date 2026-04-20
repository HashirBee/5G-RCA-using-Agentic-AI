from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from inference.config import InferenceConfig


@dataclass(slots=True)
class RAGConfig:
    project_root: Path | str = field(default_factory=lambda: Path.cwd())
    input_path: Path | str | None = None
    model_filename: str = "best_model_extra_trees_tuned.joblib"
    window_size_seconds: float = 2.0
    stride_seconds: float = 2.0
    recursive: bool = True
    include_partial_final_window: bool = True
    min_packets_per_window: int = 1
    query: str = ""
    llm_model: str = "gemini-3-flash-preview"
    embedding_model: str = "models/gemini-embedding-001"
    retrieval_k: int = 4
    chunk_size: int = 1800
    chunk_overlap: int = 250
    knowledge_base_dir: Path | str | None = None
    index_dir: Path | str | None = None
    collection_name: str = "fiveg_knowledge_base"
    manifest_name: str = "index_manifest.json"
    gemini_api_key_env_vars: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

    inference_dir: Path = field(init=False)
    knowledge_base_root: Path = field(init=False)
    manifest_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.inference_dir = self.project_root / "data" / "inference"
        self.knowledge_base_root = self.project_root / "knowledge_base"
        self.knowledge_base_dir = self._resolve_optional_path(
            self.project_root,
            self.knowledge_base_dir,
            self.knowledge_base_root / "documents",
        )
        self.index_dir = self._resolve_optional_path(
            self.project_root,
            self.index_dir,
            self.knowledge_base_root / "index",
        )
        self.manifest_path = Path(self.index_dir) / self.manifest_name

        if self.retrieval_k < 1:
            raise ValueError("retrieval_k must be at least 1.")
        if self.chunk_size < 200:
            raise ValueError("chunk_size must be at least 200 characters.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

    @staticmethod
    def _resolve_optional_path(
        project_root: Path,
        value: Path | str | None,
        default: Path,
    ) -> Path:
        if value is None:
            return default
        path = Path(value)
        return path.resolve() if path.is_absolute() else (project_root / path).resolve()

    def to_inference_config(self) -> InferenceConfig:
        return InferenceConfig(
            project_root=self.project_root,
            input_path=self.input_path,
            model_filename=self.model_filename,
            window_size_seconds=self.window_size_seconds,
            stride_seconds=self.stride_seconds,
            recursive=self.recursive,
            include_partial_final_window=self.include_partial_final_window,
            min_packets_per_window=self.min_packets_per_window,
        )
