from __future__ import annotations

import argparse
from pathlib import Path

from .config import PreprocessorConfig
from .pipeline import preprocess_inference_path, preprocess_training_corpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="5G PCAP preprocessing CLI")
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root containing data/training and data/inference.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    training_parser = subparsers.add_parser("training", help="Preprocess labeled training PCAPs.")
    training_parser.add_argument("--window-size", type=float, default=2.0)
    training_parser.add_argument("--stride", type=float, default=2.0)

    inference_parser = subparsers.add_parser("inference", help="Preprocess unlabeled inference PCAPs.")
    inference_parser.add_argument("--input", default=None, help="Optional PCAP file or directory.")
    inference_parser.add_argument("--window-size", type=float, default=2.0)
    inference_parser.add_argument("--stride", type=float, default=2.0)
    return parser


def _build_config(args: argparse.Namespace) -> PreprocessorConfig:
    config = PreprocessorConfig(project_root=Path(args.project_root).resolve())
    config.window_size_seconds = float(args.window_size)
    config.stride_seconds = float(args.stride)
    return config


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = _build_config(args)

    if args.command == "training":
        preprocess_training_corpus(config)
        return

    if args.command == "inference":
        preprocess_inference_path(input_path=args.input, config=config)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
