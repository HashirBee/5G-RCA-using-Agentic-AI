from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import sys


def print_capture_header(capture_file: str) -> None:
    banner = "=" * 80
    print(banner)
    print(f"Capture: {Path(capture_file).name}")
    print(banner)


def print_normal_traffic_result() -> None:
    print("No fault has been found in the pcaps and traffic seems normal.")
    print()


def print_fault_summary(fault_entries: list[tuple[str, str]]) -> None:
    print(f"Faults detected: {len(fault_entries)}")
    print("-" * 80)
    for index, (predicted_class, description) in enumerate(fault_entries, start=1):
        print(f"{index}. Fault class : {predicted_class}")
        print(f"   Description : {description}")
    print()


def print_fault_section_header(index: int, total: int, predicted_class: str) -> None:
    print(f"[RAG Analysis {index}/{total}] {predicted_class}")
    print("-" * 80)


def stream_to_console(chunks: Iterable[str]) -> None:
    last_chunk = ""
    for chunk in chunks:
        last_chunk = chunk
        sys.stdout.write(chunk)
        sys.stdout.flush()
    if not last_chunk.endswith("\n"):
        sys.stdout.write("\n")
        sys.stdout.flush()
    print()
