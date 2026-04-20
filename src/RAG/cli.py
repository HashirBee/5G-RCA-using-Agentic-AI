from __future__ import annotations

import argparse
from pathlib import Path

from RAG.config import RAGConfig
from RAG.pipeline import run_rag_inference_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ML inference and Gemini-grounded RAG analysis for 5G PCAP captures."
    )
    parser.add_argument("--project-root", default=".", help="Project root containing data and models.")
    parser.add_argument("--input", default=None, help="Optional PCAP file or directory. Defaults to data/inference.")
    parser.add_argument(
        "--model",
        default="best_model_extra_trees_tuned.joblib",
        help="Model filename inside models/.",
    )
    parser.add_argument("--window-size", type=float, default=2.0)
    parser.add_argument("--stride", type=float, default=2.0)
    parser.add_argument("--query", default="", help="Optional operator context appended to retrieval and prompting.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of knowledge-base chunks to retrieve per fault.")
    parser.add_argument(
        "--llm-model",
        default="gemini-3-flash-preview",
        help="Gemini model used for grounded response generation.",
    )
    parser.add_argument(
        "--embedding-model",
        default="models/gemini-embedding-001",
        help="Gemini embedding model used for indexing and retrieval.",
    )
    parser.add_argument(
        "--knowledge-base-dir",
        default=None,
        help="Optional knowledge-base documents directory. Defaults to data/knowledge_base/documents.",
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Optional persistent index directory. Defaults to data/knowledge_base/index.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = RAGConfig(
        project_root=Path(args.project_root).resolve(),
        input_path=args.input,
        model_filename=str(args.model),
        window_size_seconds=float(args.window_size),
        stride_seconds=float(args.stride),
        query=str(args.query),
        retrieval_k=int(args.top_k),
        llm_model=str(args.llm_model),
        embedding_model=str(args.embedding_model),
        knowledge_base_dir=args.knowledge_base_dir,
        index_dir=args.index_dir,
    )
    run_rag_inference_batch(config)


if __name__ == "__main__":
    main()
