from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from inference.pipeline import InferenceArtifact, run_inference_batch

from RAG.config import RAGConfig
from RAG.indexing import PersistentKnowledgeIndex, load_or_build_knowledge_index
from RAG.llm import stream_grounded_response
from RAG.render import (
    print_capture_header,
    print_fault_section_header,
    print_fault_summary,
    print_normal_traffic_result,
    stream_to_console,
)
from RAG.retriever import retrieve_grounding_context

NORMAL_TRAFFIC_LABEL = "normal traffic"
NORMAL_STYLE_DESCRIPTION_PHRASE = "no dominant fault signature detected"


@dataclass(slots=True, frozen=True)
class FaultEntry:
    predicted_class: str
    description: str


@dataclass(slots=True, frozen=True)
class FaultAnalysis:
    predicted_class: str
    description: str
    response_text: str
    prompt_context: str
    source_paths: tuple[str, ...]


@dataclass(slots=True)
class CaptureRAGResult:
    capture_file: str
    features_csv_path: str
    predictions_csv_path: str
    row_count: int
    fault_entries: list[FaultEntry]
    faults: dict[str, list[str]]
    used_rag: bool
    analyses: list[FaultAnalysis] = field(default_factory=list)


def run_rag_inference_batch(config: RAGConfig | None = None) -> list[CaptureRAGResult]:
    results = run_rag_analysis_batch(config)

    for result in results:
        print_capture_header(result.capture_file)

        if not result.used_rag:
            print_normal_traffic_result()
            continue

        print_fault_summary(
            [(entry.predicted_class, entry.description) for entry in result.fault_entries]
        )
        for index, analysis in enumerate(result.analyses, start=1):
            print_fault_section_header(index, len(result.analyses), analysis.predicted_class)
            stream_to_console((analysis.response_text,))

    return results


def run_rag_analysis_batch(config: RAGConfig | None = None) -> list[CaptureRAGResult]:
    config = config or RAGConfig()
    artifacts = run_inference_batch(config.to_inference_config())
    results: list[CaptureRAGResult] = []
    knowledge_index: PersistentKnowledgeIndex | None = None

    for artifact in artifacts:
        prediction_frame = pd.read_csv(artifact.predictions_csv_path)
        result = build_capture_result(artifact, prediction_frame)
        result.analyses, knowledge_index = build_fault_analyses(
            result=result,
            config=config,
            knowledge_index=knowledge_index,
        )
        results.append(result)

    return results


def build_fault_analyses(
    result: CaptureRAGResult,
    config: RAGConfig,
    knowledge_index: PersistentKnowledgeIndex | None,
) -> tuple[list[FaultAnalysis], PersistentKnowledgeIndex | None]:
    if not result.used_rag:
        return [], knowledge_index

    if knowledge_index is None:
        knowledge_index = load_or_build_knowledge_index(config)

    analyses: list[FaultAnalysis] = []
    for fault_entry in result.fault_entries:
        retrieved = retrieve_grounding_context(
            index=knowledge_index,
            predicted_class=fault_entry.predicted_class,
            description=fault_entry.description,
            operator_query=config.query,
            top_k=config.retrieval_k,
        )
        response_text = "".join(
            stream_grounded_response(
                config=config,
                predicted_class=fault_entry.predicted_class,
                description=fault_entry.description,
                context=retrieved.prompt_context,
                query=config.query,
            )
        ).strip()
        analyses.append(
            FaultAnalysis(
                predicted_class=fault_entry.predicted_class,
                description=fault_entry.description,
                response_text=response_text,
                prompt_context=retrieved.prompt_context,
                source_paths=tuple(chunk.source_path for chunk in retrieved.chunks),
            )
        )

    return analyses, knowledge_index


def build_capture_result(
    artifact: InferenceArtifact,
    prediction_frame: pd.DataFrame,
) -> CaptureRAGResult:
    fault_entries = aggregate_fault_entries(prediction_frame)
    faults = build_fault_dictionary(fault_entries)
    return CaptureRAGResult(
        capture_file=artifact.capture_file,
        features_csv_path=artifact.features_csv_path,
        predictions_csv_path=artifact.predictions_csv_path,
        row_count=artifact.row_count,
        fault_entries=fault_entries,
        faults=faults,
        used_rag=bool(fault_entries),
        analyses=[],
    )


def aggregate_fault_entries(prediction_frame: pd.DataFrame) -> list[FaultEntry]:
    if "predicted_class" not in prediction_frame.columns:
        raise ValueError("Prediction frame is missing the 'predicted_class' column.")
    if "description" not in prediction_frame.columns:
        raise ValueError("Prediction frame is missing the 'description' column.")

    class_values = prediction_frame["predicted_class"].fillna("").astype(str).tolist()
    description_values = prediction_frame["description"].fillna("").astype(str).tolist()
    non_normal_pairs = [
        (predicted_class.strip(), description.strip())
        for predicted_class, description in zip(class_values, description_values, strict=True)
        if predicted_class.strip()
        and not is_normal_traffic(predicted_class)
        and not is_normal_style_description(description)
    ]
    if not non_normal_pairs:
        return []

    unique_entries: list[FaultEntry] = []
    seen: set[tuple[str, str]] = set()
    for predicted_class, description in non_normal_pairs:
        pair = (predicted_class, description)
        if pair in seen:
            continue
        seen.add(pair)
        unique_entries.append(
            FaultEntry(predicted_class=predicted_class, description=description)
        )
    return unique_entries


def build_fault_dictionary(fault_entries: list[FaultEntry]) -> dict[str, list[str]]:
    fault_dictionary: dict[str, list[str]] = {}
    for fault_entry in fault_entries:
        descriptions = fault_dictionary.setdefault(fault_entry.predicted_class, [])
        descriptions.append(fault_entry.description)
    return fault_dictionary


def is_normal_traffic(label: str) -> bool:
    normalized = label.strip().lower().replace("_", " ")
    return normalized == NORMAL_TRAFFIC_LABEL


def is_normal_style_description(description: str) -> bool:
    normalized = description.strip().lower()
    return NORMAL_STYLE_DESCRIPTION_PHRASE in normalized
