from __future__ import annotations

import argparse
from pathlib import Path

from .config import InferenceConfig
from .pipeline import run_inference_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run 5G PCAP inference on preprocessed capture windows.")
    parser.add_argument("--project-root", default=".", help="Project root containing data and models.")
    parser.add_argument("--input", default=None, help="Optional PCAP file or directory. Defaults to data/inference.")
    parser.add_argument(
        "--model",
        default="best_model_extra_trees_tuned.joblib",
        help="Model filename inside models/.",
    )
    parser.add_argument("--window-size", type=float, default=2.0)
    parser.add_argument("--stride", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = InferenceConfig(
        project_root=Path(args.project_root).resolve(),
        input_path=args.input,
        model_filename=str(args.model),
        window_size_seconds=float(args.window_size),
        stride_seconds=float(args.stride),
    )
    artifacts = run_inference_batch(config)
    for artifact in artifacts:
        print(f"Capture: {artifact.capture_file}")
        print(f"Features CSV: {artifact.features_csv_path}")
        print(f"Predictions CSV: {artifact.predictions_csv_path}")
        print(f"Predicted windows: {artifact.row_count}")


if __name__ == "__main__":
    main()
