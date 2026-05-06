from __future__ import annotations

import argparse
from pathlib import Path

from .augmentation import augment_training_corpus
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

    augment_parser = subparsers.add_parser(
        "augment",
        help="Generate a balanced augmented training CSV from training PCAPs.",
    )
    augment_parser.add_argument("--window-size", type=float, default=2.0)
    augment_parser.add_argument("--stride", type=float, default=2.0)
    augment_parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Target number of rows per selected class. Defaults to the largest existing class size.",
    )
    augment_parser.add_argument(
        "--target-class",
        action="append",
        dest="target_classes",
        default=None,
        help="Class label or training folder name to augment. Repeat the flag to target multiple classes.",
    )
    augment_parser.add_argument(
        "--offset-step",
        type=float,
        default=0.25,
        help="Spacing in seconds between additional window origins. Must be smaller than the window size.",
    )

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

    if args.command == "augment":
        augment_training_corpus(
            config,
            target_count=args.target_count,
            target_classes=args.target_classes,
            offset_step_seconds=float(args.offset_step),
        )
        return

    if args.command == "inference":
        preprocess_inference_path(input_path=args.input, config=config)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
