from __future__ import annotations

from datetime import datetime
import html
from collections.abc import Iterator
from pathlib import Path
import re
import shutil
from typing import Any

import pandas as pd

from RAG.config import RAGConfig
from RAG.indexing import load_or_build_knowledge_index
from RAG.llm import stream_grounded_response
from RAG.pipeline import build_capture_result
from RAG.retriever import retrieve_grounding_context
from inference.pipeline import run_inference_batch

DEFAULT_MODEL_FILENAME = "best_model_extra_trees_tuned.joblib"

APP_CSS = """
.app-shell {
    max-width: 1120px;
    margin: 0 auto;
    padding: 28px 18px 40px;
    color: #f8fafc;
}

body {
    background:
        radial-gradient(circle at top left, rgba(59, 130, 246, 0.18), transparent 28%),
        radial-gradient(circle at top right, rgba(14, 165, 233, 0.14), transparent 24%),
        linear-gradient(180deg, #0f172a 0%, #111827 100%);
}

.hero-card {
    padding: 30px;
    margin-bottom: 18px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 24px;
    background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(15, 23, 42, 0.82));
    box-shadow: 0 22px 60px rgba(15, 23, 42, 0.22);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.9rem;
    padding: 0.45rem 0.8rem;
    border: 1px solid rgba(147, 197, 253, 0.24);
    border-radius: 999px;
    background: rgba(59, 130, 246, 0.12);
    color: #bfdbfe;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.hero-card h1 {
    margin: 0 0 8px;
    font-size: 2.2rem;
    line-height: 1.1;
    color: #f8fafc;
}

.hero-card p {
    margin: 0;
    color: #e2e8f0;
    font-size: 1.02rem;
    line-height: 1.7;
}

.layout-row {
    gap: 18px;
    display: flex;
    flex-direction: column;
    align-items: stretch;
}

.upload-card,
.output-card {
    min-height: 0;
    padding: 20px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 24px;
    background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(15, 23, 42, 0.82));
    box-shadow: 0 22px 60px rgba(15, 23, 42, 0.18);
    color: #f8fafc;
    backdrop-filter: blur(14px);
}

.upload-card {
    width: 100%;
    max-width: none;
    height: auto;
    min-height: 0;
    padding: 16px 18px;
    border-color: rgba(96, 165, 250, 0.22);
    background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(17, 24, 39, 0.94));
}

.input-shell {
    display: flex;
    flex-direction: column;
    gap: 14px;
}

.input-header {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
}

.input-subtitle {
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.45;
}

.input-controls {
    display: flex;
    align-items: flex-start;
    gap: 12px;
}

.input-upload {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.input-actions {
    flex: 0 0 220px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
}

.input-meta {
    padding: 12px 14px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.04);
}

.input-meta-label {
    margin-bottom: 0.35rem;
    color: #93c5fd;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.input-meta-text {
    color: #dbe4f0;
    font-size: 0.83rem;
    line-height: 1.45;
}

.selected-file-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    min-height: 38px;
    padding: 0.6rem 0.85rem;
    border: 1px solid rgba(125, 211, 252, 0.22);
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.04);
    color: #e5eefb;
    font-size: 0.84rem;
    line-height: 1.35;
}

.selected-file-chip strong {
    color: #93c5fd;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.selected-file-chip span {
    color: #f8fafc;
    font-weight: 600;
}

.selected-file-chip.is-empty {
    color: #94a3b8;
    border-style: dashed;
}

.output-card {
    width: 100%;
    height: auto;
    min-height: 320px;
    overflow: visible;
}

.output-shell {
    display: flex;
    flex-direction: column;
    height: auto;
    gap: 0.75rem;
}

.status-pill {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(96, 165, 250, 0.2);
    color: #dbeafe;
    font-size: 0.92rem;
    margin-bottom: 10px;
    font-weight: 600;
}

.panel-kicker {
    margin: 0 0 0.25rem;
    color: #93c5fd;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.panel-title {
    margin: 0 0 0.35rem;
    color: #f8fafc;
    font-size: 1.12rem;
    font-weight: 700;
}

.upload-note {
    margin: 0;
    color: #dbe4f0;
    font-size: 0.82rem;
    line-height: 1.4;
}

.upload-hint {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.78rem;
    font-weight: 500;
    line-height: 1.3;
}

.upload-dropzone-label {
    display: none;
}

.action-row {
    margin-top: 0;
}

.report-block {
    min-height: 220px;
    height: auto;
    padding: 22px 22px 18px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 20px;
    background: linear-gradient(180deg, rgba(248, 250, 252, 0.98), rgba(241, 245, 249, 0.96));
    color: #0f172a;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.75);
    overflow: visible;
}

.report-block h2 {
    margin-top: 0;
    margin-bottom: 1rem;
    color: #0f172a;
    font-size: 1.3rem;
}

.report-block h3 {
    margin-top: 1.2rem;
    margin-bottom: 0.5rem;
    color: #1d4ed8;
    font-size: 1.04rem;
}

.report-block strong,
.report-block em,
.report-block p,
.report-block li,
.report-block span {
    color: #1e293b;
}

.report-block p,
.report-block li {
    line-height: 1.8;
    font-size: 1.01rem;
}

.report-block code {
    white-space: pre-wrap;
    color: #0f172a;
    background: rgba(191, 219, 254, 0.55);
    padding: 0.15rem 0.35rem;
    border-radius: 0.35rem;
}

.report-placeholder {
    color: #475569;
    line-height: 1.8;
}

.upload-card .wrap,
.output-card .wrap,
.upload-card label,
.output-card label,
.upload-card .prose,
.output-card .prose,
.upload-card .gr-markdown,
.output-card .gr-markdown {
    color: #f8fafc !important;
}

#capture-upload,
#capture-upload > .wrap,
#capture-upload .gr-file,
#capture-upload .gr-box,
#capture-upload .gr-file-upload,
#capture-upload [class*="file"],
#capture-upload [data-testid*="file"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: auto !important;
}

#capture-upload [data-testid="file-upload-dropzone"],
#capture-upload [class*="upload"] {
    min-height: 86px !important;
    width: min(210px, 100%) !important;
    margin: 0 auto !important;
    padding: 10px 12px !important;
    border-radius: 18px !important;
    border: 1px solid rgba(251, 191, 36, 0.42) !important;
    background:
        linear-gradient(135deg, rgba(251, 191, 36, 0.22), rgba(245, 158, 11, 0.18)),
        linear-gradient(180deg, rgba(51, 65, 85, 0.82), rgba(15, 23, 42, 0.92)) !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.08),
        0 10px 20px rgba(15, 23, 42, 0.22) !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.08rem !important;
    text-align: center !important;
    position: relative !important;
    transition:
        transform 160ms ease,
        border-color 160ms ease,
        box-shadow 160ms ease,
        background 160ms ease !important;
}

#capture-upload [data-testid="file-upload-dropzone"] *,
#capture-upload [class*="upload"] * {
    color: #e5eefb !important;
    fill: #e5eefb !important;
    opacity: 1 !important;
}

#capture-upload svg {
    display: none !important;
}

#capture-upload [data-testid="file-upload-dropzone"]::before,
#capture-upload [class*="upload"]::before {
    content: "Click to upload\Aor\ADrop file here";
    white-space: pre-line;
    color: #fff7ed;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    line-height: 1.42;
    text-align: center;
    text-shadow: 0 1px 1px rgba(15, 23, 42, 0.16);
}

#capture-upload p,
#capture-upload span,
#capture-upload small {
    display: none !important;
}

#capture-upload strong,
#capture-upload b {
    color: #f8fafc !important;
    font-weight: 700 !important;
}

#capture-upload [data-testid="file-upload-dropzone"]:hover,
#capture-upload [class*="upload"]:hover {
    border-color: rgba(252, 211, 77, 0.62) !important;
    background:
        linear-gradient(135deg, rgba(252, 211, 77, 0.26), rgba(245, 158, 11, 0.22)),
        linear-gradient(180deg, rgba(51, 65, 85, 0.86), rgba(15, 23, 42, 0.96)) !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.1),
        0 12px 24px rgba(15, 23, 42, 0.26) !important;
    transform: translateY(-1px);
}

#capture-upload button,
#capture-upload .gr-button {
    color: #111827 !important;
    background: linear-gradient(135deg, #f8fafc, #e2e8f0) !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.18) !important;
}

#capture-upload button *,
#capture-upload [role="button"] * {
    color: #111827 !important;
}

#capture-upload button:hover,
#capture-upload [role="button"]:hover {
    filter: brightness(1.05);
}

.upload-note code {
    color: #e0f2fe !important;
}

.start-analysis-button button {
    width: 100%;
    background: linear-gradient(135deg, #22c55e, #16a34a) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(74, 222, 128, 0.9) !important;
    font-weight: 700 !important;
    box-shadow: 0 12px 28px rgba(34, 197, 94, 0.28) !important;
    min-height: 46px;
}

.start-analysis-button button:hover {
    filter: brightness(1.04) saturate(1.05);
}

.status-panel {
    flex: 0 0 auto;
}

.report-panel {
    flex: 0 0 auto;
    min-height: auto;
}

.output-card a,
.report-block a {
    color: #93c5fd !important;
}

@media (max-width: 780px) {
    .input-controls {
        flex-direction: column;
    }

    .input-actions {
        flex: 1 1 auto;
    }
}
"""


def _sanitize_filename(filename: str) -> str:
    base_name = Path(filename).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name.strip())
    return sanitized.strip("._") or "capture.pcap"


def save_uploaded_capture(uploaded_path: str | Path, project_root: Path) -> Path:
    source_path = Path(uploaded_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Uploaded file could not be read: {source_path}")

    inference_dir = project_root / "data" / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)

    destination_name = _sanitize_filename(source_path.name)
    destination_path = inference_dir / destination_name
    if destination_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = _sanitize_filename(source_path.stem)
        destination_path = inference_dir / f"{safe_stem}_{timestamp}{source_path.suffix}"

    shutil.copy2(source_path, destination_path)
    return destination_path


def build_status_markdown(label: str, detail: str = "") -> str:
    lines = [f"<div class='status-pill'>{html.escape(label)}</div>"]
    if detail:
        lines.append(detail)
    return "\n\n".join(lines)


def build_idle_report() -> str:
    return "\n".join(
        [
            "<div class='report-block report-placeholder'>",
            "## RCA Diagnosis",
            "Upload a PCAP file and the grounded diagnosis will stream here in real time.",
            "</div>",
        ]
    )


def build_staged_report(uploaded_path: str | None) -> str:
    if not uploaded_path:
        return build_idle_report()

    return "\n".join(
        [
            "<div class='report-block report-placeholder'>",
            "## RCA Diagnosis",
            "Your capture is ready. Press **Start RCA Analysis** to run preprocessing, ML inference, and grounded RAG.",
            "</div>",
        ]
    )


def build_selected_capture_html(uploaded_path: str | None) -> str:
    if not uploaded_path:
        return (
            "<div class='selected-file-chip is-empty'>"
            "No capture selected yet."
            "</div>"
        )

    file_name = html.escape(Path(uploaded_path).name)
    return (
        "<div class='selected-file-chip'>"
        "<strong>Selected</strong>"
        f"<span>{file_name}</span>"
        "</div>"
    )


def build_error_markdown(exc: Exception) -> str:
    return "\n".join(
        [
            "<div class='report-block'>",
            "## Pipeline Error",
            f"`{type(exc).__name__}`: {html.escape(str(exc))}",
            "</div>",
        ]
    )


def _wrap_report(content: str) -> str:
    return "\n".join(["<div class='report-block'>", content, "</div>"])


def _render_fault_report_sections(sections: list[str], live_text: str = "") -> str:
    content = "\n\n".join([*sections, live_text] if live_text else sections)
    return _wrap_report(content)


def analyze_uploaded_capture_stream(
    uploaded_path: str | None,
    project_root: str,
) -> Iterator[tuple[str, str]]:
    root = Path(project_root).resolve()
    if not uploaded_path:
        yield build_status_markdown("Waiting for upload"), build_idle_report()
        return

    try:
        yield build_status_markdown("Saving upload"), build_idle_report()
        saved_capture_path = save_uploaded_capture(uploaded_path, root)
        yield (
            build_status_markdown("Running preprocessing and ML inference"),
            _wrap_report("## RCA Diagnosis\n\nPreparing the capture for analysis..."),
        )

        config = RAGConfig(
            project_root=root,
            input_path=saved_capture_path,
            model_filename=DEFAULT_MODEL_FILENAME,
        )
        artifacts = run_inference_batch(config.to_inference_config())
        knowledge_index = None
        sections = ["## RCA Diagnosis"]

        for artifact in artifacts:
            prediction_frame = pd.read_csv(artifact.predictions_csv_path)
            result = build_capture_result(artifact, prediction_frame)

            if not result.used_rag:
                sections.append(
                    "The uploaded capture appears normal. No dominant fault signature was detected."
                )
                yield build_status_markdown("Traffic looks normal"), _render_fault_report_sections(sections)
                continue

            if knowledge_index is None:
                yield (
                    build_status_markdown("Loading knowledge base"),
                    _render_fault_report_sections(sections, "Retrieving supporting context..."),
                )
                knowledge_index = load_or_build_knowledge_index(config)

            for index, fault_entry in enumerate(result.fault_entries, start=1):
                retrieved = retrieve_grounding_context(
                    index=knowledge_index,
                    predicted_class=fault_entry.predicted_class,
                    description=fault_entry.description,
                    operator_query=config.query,
                    top_k=config.retrieval_k,
                )

                fault_header = "\n\n".join(
                    [
                        f"### Fault {index}: {fault_entry.predicted_class}",
                        f"*Observed pattern:* {fault_entry.description}",
                    ]
                )
                live_response = ""
                yield (
                    build_status_markdown("Streaming RAG diagnosis"),
                    _render_fault_report_sections([*sections, fault_header], live_response),
                )
                for chunk in stream_grounded_response(
                    config=config,
                    predicted_class=fault_entry.predicted_class,
                    description=fault_entry.description,
                    context=retrieved.prompt_context,
                    query=config.query,
                ):
                    live_response += chunk
                    yield (
                        build_status_markdown("Streaming RAG diagnosis"),
                        _render_fault_report_sections([*sections, fault_header], live_response),
                    )

                sections.extend([fault_header, live_response.strip()])

        yield build_status_markdown("RAG diagnosis completed"), _render_fault_report_sections(sections)
    except Exception as exc:
        yield build_status_markdown("Pipeline failed"), build_error_markdown(exc)


def stage_uploaded_capture(uploaded_path: str | None) -> tuple[str, str, str]:
    if not uploaded_path:
        return (
            build_status_markdown("Waiting for upload"),
            build_idle_report(),
            build_selected_capture_html(None),
        )

    return (
        build_status_markdown("File ready"),
        build_staged_report(uploaded_path),
        build_selected_capture_html(uploaded_path),
    )


def reset_app_state() -> tuple[str, str, str]:
    return (
        build_status_markdown("Ready"),
        build_idle_report(),
        build_selected_capture_html(None),
    )


def build_app(project_root: str | Path | None = None) -> Any:
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "gradio is required for the web app. Install project dependencies before running fiveg-webapp."
        ) from exc

    root = Path(project_root or Path.cwd()).resolve()
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    )

    with gr.Blocks(title="5G RCA Studio") as demo:
        project_root_state = gr.State(str(root))
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <div class="hero-card">
                  <div class="hero-badge">Grounded AI RCA</div>
                  <h1>5G RCA Studio</h1>
                  <p>
                    Upload a PCAP and receive a grounded root-cause analysis streamed back as it is generated.
                  </p>
                </div>
                """
            )

            with gr.Column(elem_classes=["layout-row"]):
                with gr.Column(scale=1, elem_classes=["upload-card"]):
                    with gr.Column(elem_classes=["input-shell"]):
                        gr.HTML(
                            """
                            <div class="input-header">
                              <div class="panel-kicker">Input</div>
                              <div class="panel-title">Upload Network Capture</div>
                              <div class="input-subtitle">
                                Add a PCAP file, then launch the diagnosis when you are ready.
                              </div>
                            </div>
                            """
                        )
                        with gr.Row(elem_classes=["input-controls"]):
                            with gr.Column(scale=3, elem_classes=["input-upload"]):
                                gr.HTML(
                                    """
                                    <div class="upload-hint">Select a capture to analyze.</div>
                                    <div class="upload-dropzone-label">Click to upload or drop file here.</div>
                                    """
                                )
                                upload = gr.File(
                                    label="",
                                    show_label=False,
                                    file_count="single",
                                    file_types=[".pcap", ".pcapng"],
                                    type="filepath",
                                    elem_id="capture-upload",
                                    elem_classes=["upload-widget"],
                                )
                            with gr.Column(scale=2, elem_classes=["input-actions"]):
                                gr.HTML(
                                    """
                                    <div class="input-meta">
                                      <div class="input-meta-label">Workflow</div>
                                      <div class="input-meta-text">
                                        Upload the capture, review the selection, then start the RCA pipeline.
                                      </div>
                                    </div>
                                    """
                                )
                                selected_capture = gr.HTML(
                                    build_selected_capture_html(None)
                                )
                                start_button = gr.Button(
                                    "Start RCA Analysis",
                                    variant="primary",
                                    elem_classes=["start-analysis-button"],
                                )
                        gr.HTML(
                            """
                            <div class="upload-note">
                              The capture will be stored under <code>data/inference</code> before preprocessing, inference, and grounded RAG begin.
                            </div>
                            """
                        )

                with gr.Column(scale=1, elem_classes=["output-card"]):
                    with gr.Column(elem_classes=["output-shell"]):
                        gr.HTML(
                            """
                            <div class="panel-kicker">Output</div>
                            <div class="panel-title">Live Root-Cause Diagnosis</div>
                            """
                        )
                        status = gr.Markdown(
                            build_status_markdown("Ready"),
                            elem_classes=["status-panel"],
                        )
                        report = gr.Markdown(
                            build_idle_report(),
                            elem_classes=["report-panel"],
                        )

            upload.change(
                fn=stage_uploaded_capture,
                inputs=[upload],
                outputs=[status, report, selected_capture],
                api_name="stage_upload",
            )
            start_button.click(
                fn=analyze_uploaded_capture_stream,
                inputs=[upload, project_root_state],
                outputs=[status, report],
                api_name="run_pipeline",
            )
            upload.clear(
                fn=reset_app_state,
                inputs=[],
                outputs=[status, report, selected_capture],
            )

    demo.theme = theme
    demo.css = APP_CSS
    return demo


def main() -> None:
    app = build_app()
    app.queue().launch(theme=app.theme, css=app.css)


if __name__ == "__main__":
    main()
