from __future__ import annotations

from inference.pipeline import InferenceArtifact
from webapp import (
    analyze_uploaded_capture_stream,
    build_idle_report,
    build_selected_capture_html,
    reset_app_state,
    save_uploaded_capture,
    stage_uploaded_capture,
)


def test_save_uploaded_capture_copies_file_into_inference_directory(tmp_path) -> None:
    upload_path = tmp_path / "incoming capture.pcap"
    upload_path.write_bytes(b"pcap-bytes")

    saved_path = save_uploaded_capture(upload_path, tmp_path)

    assert saved_path == tmp_path / "data" / "inference" / "incoming_capture.pcap"
    assert saved_path.read_bytes() == b"pcap-bytes"


def test_reset_app_state_returns_ready_status_and_idle_report() -> None:
    status, report, selected_capture = reset_app_state()

    assert "Ready" in status
    assert report == build_idle_report()
    assert "No capture selected yet." in selected_capture


def test_stage_uploaded_capture_marks_file_as_ready_without_running_pipeline(tmp_path) -> None:
    upload_path = tmp_path / "fault capture.pcap"
    upload_path.write_bytes(b"pcap-bytes")

    status, report, selected_capture = stage_uploaded_capture(str(upload_path))

    assert "File ready" in status
    assert "Start RCA Analysis" in report
    assert "fault capture.pcap" in selected_capture


def test_build_selected_capture_html_returns_placeholder_without_upload() -> None:
    html_text = build_selected_capture_html(None)

    assert "No capture selected yet." in html_text


def test_analyze_uploaded_capture_stream_yields_streaming_rag_text(monkeypatch, tmp_path) -> None:
    upload_path = tmp_path / "fault capture.pcap"
    upload_path.write_bytes(b"pcap-bytes")

    prediction_path = tmp_path / "pred_fault.csv"
    prediction_path.write_text(
        "predicted_class,description\ncongestion,queue build-up on a dominant tunnel\n",
        encoding="utf-8",
    )

    artifact = InferenceArtifact(
        capture_file=str(upload_path),
        features_csv_path=str(tmp_path / "inf_fault.csv"),
        predictions_csv_path=str(prediction_path),
        row_count=1,
    )

    monkeypatch.setattr("webapp.run_inference_batch", lambda config: [artifact])
    monkeypatch.setattr("webapp.load_or_build_knowledge_index", lambda config: object())
    monkeypatch.setattr(
        "webapp.retrieve_grounding_context",
        lambda index, predicted_class, description, operator_query, top_k: type(
            "Retrieved",
            (),
            {"prompt_context": "context block"},
        )(),
    )
    monkeypatch.setattr(
        "webapp.stream_grounded_response",
        lambda config, predicted_class, description, context, query: iter(
            ["First streamed sentence. ", "Second streamed sentence."]
        ),
    )

    updates = list(analyze_uploaded_capture_stream(str(upload_path), str(tmp_path)))
    final_status, final_report = updates[-1]

    assert any("Streaming RAG diagnosis" in status for status, _ in updates)
    assert "RAG diagnosis completed" in final_status
    assert "Fault 1: congestion" in final_report
    assert "First streamed sentence. Second streamed sentence." in final_report
