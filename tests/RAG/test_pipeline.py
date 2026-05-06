from __future__ import annotations

from pathlib import Path

import pandas as pd

from RAG.config import RAGConfig
from RAG.pipeline import (
    FaultEntry,
    aggregate_fault_entries,
    build_fault_dictionary,
    run_rag_analysis_batch,
    run_rag_inference_batch,
)
from inference.pipeline import InferenceArtifact


def test_aggregate_fault_entries_deduplicates_exact_pairs_and_keeps_distinct_descriptions() -> None:
    prediction_frame = pd.DataFrame(
        [
            {
                "predicted_class": "flooding attack",
                "description": "same description",
            },
            {
                "predicted_class": "flooding attack",
                "description": "same description",
            },
            {
                "predicted_class": "flooding attack",
                "description": "different description",
            },
            {
                "predicted_class": "normal traffic",
                "description": "stable traffic",
            },
        ]
    )

    fault_entries = aggregate_fault_entries(prediction_frame)

    assert fault_entries == [
        FaultEntry("flooding attack", "same description"),
        FaultEntry("flooding attack", "different description"),
    ]
    assert build_fault_dictionary(fault_entries) == {
        "flooding attack": ["same description", "different description"]
    }


def test_aggregate_fault_entries_returns_empty_for_all_normal_predictions() -> None:
    prediction_frame = pd.DataFrame(
        [
            {
                "predicted_class": "normal traffic",
                "description": "stable traffic",
            },
            {
                "predicted_class": "normal_traffic",
                "description": "steady traffic",
            },
        ]
    )

    assert aggregate_fault_entries(prediction_frame) == []


def test_aggregate_fault_entries_drops_normal_style_descriptions_for_non_normal_classes() -> None:
    prediction_frame = pd.DataFrame(
        [
            {
                "predicted_class": "flooding attack",
                "description": (
                    "Potential fault point: user-plane queueing or transport bottleneck. "
                    "Explanation: elevated burstiness and throughput suggest congestion signatures."
                ),
            },
            {
                "predicted_class": "flooding attack",
                "description": (
                    "Potential fault point: no dominant fault signature detected in this window. "
                    "Explanation: traffic volume and flow diversity appear stable."
                ),
            },
        ]
    )

    assert aggregate_fault_entries(prediction_frame) == [
        FaultEntry(
            "flooding attack",
            (
                "Potential fault point: user-plane queueing or transport bottleneck. "
                "Explanation: elevated burstiness and throughput suggest congestion signatures."
            ),
        )
    ]


def test_run_rag_inference_batch_skips_llm_for_normal_and_streams_for_fault(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    normal_prediction_path = tmp_path / "pred_normal.csv"
    fault_prediction_path = tmp_path / "pred_fault.csv"
    pd.DataFrame(
        [
            {"predicted_class": "normal traffic", "description": "stable traffic"},
            {"predicted_class": "normal traffic", "description": "stable traffic"},
        ]
    ).to_csv(normal_prediction_path, index=False)
    pd.DataFrame(
        [
            {
                "predicted_class": "congestion",
                "description": "queue build-up on a dominant tunnel",
            },
            {
                "predicted_class": "normal traffic",
                "description": "ignore this normal window",
            },
        ]
    ).to_csv(fault_prediction_path, index=False)

    artifacts = [
        InferenceArtifact(
            capture_file=str(tmp_path / "normal.pcap"),
            features_csv_path=str(tmp_path / "inf_normal.csv"),
            predictions_csv_path=str(normal_prediction_path),
            row_count=2,
        ),
        InferenceArtifact(
            capture_file=str(tmp_path / "fault.pcap"),
            features_csv_path=str(tmp_path / "inf_fault.csv"),
            predictions_csv_path=str(fault_prediction_path),
            row_count=2,
        ),
    ]

    llm_calls: list[tuple[str, str]] = []
    index_loads: list[str] = []

    monkeypatch.setattr("RAG.pipeline.run_inference_batch", lambda config: artifacts)
    monkeypatch.setattr(
        "RAG.pipeline.load_or_build_knowledge_index",
        lambda config: index_loads.append("loaded") or object(),
    )
    monkeypatch.setattr(
        "RAG.pipeline.retrieve_grounding_context",
        lambda index, predicted_class, description, operator_query, top_k: type(
            "Retrieved",
            (),
            {
                "prompt_context": f"context for {predicted_class}: {description}",
                "chunks": [type("Chunk", (), {"source_path": "guide.txt"})()],
            },
        )(),
    )
    monkeypatch.setattr(
        "RAG.pipeline.stream_grounded_response",
        lambda config, predicted_class, description, context, query: (
            llm_calls.append((predicted_class, description)) or iter(["streamed response"])
        ),
    )

    results = run_rag_inference_batch(RAGConfig(project_root=tmp_path))

    assert [result.used_rag for result in results] == [False, True]
    assert results[1].faults == {"congestion": ["queue build-up on a dominant tunnel"]}
    assert index_loads == ["loaded"]
    assert llm_calls == [("congestion", "queue build-up on a dominant tunnel")]

    console_output = capsys.readouterr().out
    assert "No fault has been found in the pcaps and traffic seems normal." in console_output
    assert "Faults detected: 1" in console_output
    assert "[RAG Analysis 1/1] congestion" in console_output
    assert "streamed response" in console_output


def test_run_rag_analysis_batch_returns_structured_fault_analyses(monkeypatch, tmp_path) -> None:
    prediction_path = tmp_path / "pred_fault.csv"
    pd.DataFrame(
        [
            {
                "predicted_class": "congestion",
                "description": "queue build-up on a dominant tunnel",
            }
        ]
    ).to_csv(prediction_path, index=False)

    artifact = InferenceArtifact(
        capture_file=str(tmp_path / "fault.pcap"),
        features_csv_path=str(tmp_path / "inf_fault.csv"),
        predictions_csv_path=str(prediction_path),
        row_count=1,
    )

    monkeypatch.setattr("RAG.pipeline.run_inference_batch", lambda config: [artifact])
    monkeypatch.setattr("RAG.pipeline.load_or_build_knowledge_index", lambda config: object())
    monkeypatch.setattr(
        "RAG.pipeline.retrieve_grounding_context",
        lambda index, predicted_class, description, operator_query, top_k: type(
            "Retrieved",
            (),
            {
                "prompt_context": "context block",
                "chunks": [type("Chunk", (), {"source_path": "guide.txt"})()],
            },
        )(),
    )
    monkeypatch.setattr(
        "RAG.pipeline.stream_grounded_response",
        lambda config, predicted_class, description, context, query: iter(
            ["first part ", "second part"]
        ),
    )

    results = run_rag_analysis_batch(RAGConfig(project_root=tmp_path))

    assert len(results) == 1
    assert results[0].used_rag is True
    assert len(results[0].analyses) == 1
    assert results[0].analyses[0].predicted_class == "congestion"
    assert results[0].analyses[0].response_text == "first part second part"
    assert results[0].analyses[0].source_paths == ("guide.txt",)
