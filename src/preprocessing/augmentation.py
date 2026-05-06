from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Iterable

import pandas as pd

from .config import PreprocessorConfig
from .description_rules import build_fault_description
from .schemas import FINAL_TRAINING_COLUMNS, NUMERIC_FEATURE_COLUMNS

DEFAULT_AUGMENTED_TRAINING_CSV_NAME = "training_features_augmented.csv"
DEFAULT_AUGMENTED_AUDIT_CSV_NAME = "training_window_audit_augmented.csv"


RATIO_COLUMNS = {
    "small_packet_ratio",
    "large_packet_ratio",
    "burst_packet_ratio",
    "silent_gap_ratio",
    "new_flow_ratio",
    "top_flow_packet_share",
    "udp_fraction",
    "tcp_fraction",
    "icmp_fraction",
    "other_protocol_fraction",
    "well_known_port_fraction",
    "gtpu_packet_fraction",
    "gtpu_top_teid_share",
    "syn_fraction",
    "ack_fraction",
    "rst_fraction",
    "fin_fraction",
    "psh_fraction",
    "duplicate_packet_ratio",
    "retransmission_like_ratio",
    "out_of_order_like_ratio",
}

COUNT_LIKE_COLUMNS = {
    "window_packet_count",
    "window_byte_count",
    "unique_flow_count",
    "gtpu_teid_count",
    "gtpu_qfi_count",
    "src_ip_unique_count",
    "dst_ip_unique_count",
    "src_port_unique_count",
    "dst_port_unique_count",
}

PROTOCOL_FRACTION_COLUMNS = [
    "udp_fraction",
    "tcp_fraction",
    "icmp_fraction",
    "other_protocol_fraction",
]

ENTROPY_BOUNDS = {
    "src_ip_entropy": "src_ip_unique_count",
    "dst_ip_entropy": "dst_ip_unique_count",
    "src_port_entropy": "src_port_unique_count",
    "dst_port_entropy": "dst_port_unique_count",
}


@dataclass(slots=True)
class AugmentationAuditRecord:
    source_file: str
    window_index: int
    start_time: float
    end_time: float
    packet_count: int
    label: str
    is_augmented: bool
    offset_seconds: float
    augmentation_method: str = "original"
    parent_window_index_left: int | None = None
    parent_window_index_right: int | None = None
    mix_alpha: float | None = None


@dataclass(slots=True)
class AugmentationCandidate:
    row: dict[str, object]
    audit: AugmentationAuditRecord
    offset_seconds: float


def _ensure_training_columns(frame: pd.DataFrame) -> pd.DataFrame:
    for column in FINAL_TRAINING_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0 if column not in {"description", "class"} else ""
    return frame.loc[:, FINAL_TRAINING_COLUMNS]


def _generate_offsets(window_size_seconds: float, offset_step_seconds: float) -> list[float]:
    if offset_step_seconds <= 0:
        raise ValueError("offset_step_seconds must be positive.")
    if offset_step_seconds >= window_size_seconds:
        raise ValueError("offset_step_seconds must be smaller than the window size.")

    offsets: list[float] = []
    current = offset_step_seconds
    while current < window_size_seconds - 1e-9:
        offsets.append(round(current, 6))
        current += offset_step_seconds
    if not offsets:
        raise ValueError("At least one augmentation offset is required.")
    return offsets


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _select_evenly_spaced(items: list[AugmentationCandidate], count: int) -> list[AugmentationCandidate]:
    if count <= 0:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]

    selected_indexes = {
        int(round(((index + 0.5) * len(items) / count) - 0.5))
        for index in range(count)
    }
    while len(selected_indexes) < count:
        selected_indexes.add(len(selected_indexes))
    return [items[index] for index in sorted(selected_indexes)]


def _allocate_bucket_quotas(bucket_sizes: dict[float, int], required_count: int) -> dict[float, int]:
    total_candidates = sum(bucket_sizes.values())
    if required_count > total_candidates:
        raise ValueError(
            f"Requested {required_count} augmented rows, but only {total_candidates} candidate windows are available."
        )

    quotas: dict[float, int] = {}
    remainders: list[tuple[float, float]] = []
    assigned = 0
    for offset in sorted(bucket_sizes):
        size = bucket_sizes[offset]
        exact_quota = (required_count * size) / total_candidates if total_candidates else 0.0
        quota = min(size, int(exact_quota))
        quotas[offset] = quota
        assigned += quota
        remainders.append((exact_quota - quota, offset))

    for _, offset in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if assigned >= required_count:
            break
        if quotas[offset] >= bucket_sizes[offset]:
            continue
        quotas[offset] += 1
        assigned += 1

    return quotas


def _select_augmented_candidates(
    candidates_by_offset: dict[float, list[AugmentationCandidate]],
    required_count: int,
) -> list[AugmentationCandidate]:
    if required_count <= 0:
        return []

    bucket_sizes = {offset: len(candidates) for offset, candidates in candidates_by_offset.items() if candidates}
    quotas = _allocate_bucket_quotas(bucket_sizes, required_count)
    selected: list[AugmentationCandidate] = []
    for offset in sorted(quotas):
        candidates = candidates_by_offset[offset]
        selected.extend(_select_evenly_spaced(candidates, quotas[offset]))
    return sorted(selected, key=lambda candidate: (candidate.audit.source_file, candidate.audit.start_time, candidate.offset_seconds))


def _preferred_offsets_for_additional_rows(
    offsets: list[float],
    base_count: int,
    required_count: int,
) -> list[float]:
    if required_count <= 0:
        return []
    if base_count <= 0:
        return offsets

    estimated_passes = max(1, min(len(offsets), (required_count + base_count - 1) // base_count))
    ordered_offsets = sorted(offsets, key=lambda offset: (abs(offset - 1.0), offset))
    return ordered_offsets[:estimated_passes]


def _normalize_target_classes(config: PreprocessorConfig, target_classes: Iterable[str] | None) -> set[str] | None:
    if target_classes is None:
        return None
    return {config.normalize_class_label(target_class) for target_class in target_classes}


def _load_base_training_data(config: PreprocessorConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    training_csv_path = config.processed_dir / config.training_csv_name
    training_audit_path = config.processed_dir / config.training_audit_csv_name
    if not training_csv_path.exists():
        raise FileNotFoundError(
            f"Base training CSV not found: {training_csv_path}. Run training preprocessing before augmentation."
        )
    if not training_audit_path.exists():
        raise FileNotFoundError(
            f"Base training audit CSV not found: {training_audit_path}. Run training preprocessing before augmentation."
        )

    training_frame = pd.read_csv(training_csv_path)
    audit_frame = pd.read_csv(training_audit_path)
    return _ensure_training_columns(training_frame), audit_frame


def _normalize_protocol_fractions(features: dict[str, float]) -> None:
    protocol_total = sum(max(features[column], 0.0) for column in PROTOCOL_FRACTION_COLUMNS)
    if protocol_total <= 0:
        for column in PROTOCOL_FRACTION_COLUMNS:
            features[column] = 0.0
        return
    for column in PROTOCOL_FRACTION_COLUMNS:
        features[column] = max(features[column], 0.0) / protocol_total


def _apply_feature_constraints(features: dict[str, float], duration_seconds: float) -> dict[str, float]:
    for column in NUMERIC_FEATURE_COLUMNS:
        features[column] = float(features.get(column, 0.0))

    for column in COUNT_LIKE_COLUMNS:
        features[column] = float(max(0, round(features[column])))

    packet_count = max(1, int(round(features["window_packet_count"])))
    byte_count = max(packet_count, int(round(features["window_byte_count"])))
    features["window_packet_count"] = float(packet_count)
    features["window_byte_count"] = float(byte_count)
    features["packets_per_second"] = float(packet_count / duration_seconds)
    features["bytes_per_second"] = float(byte_count / duration_seconds)

    for column in RATIO_COLUMNS:
        features[column] = _clamp(features[column], 0.0, 1.0)
    _normalize_protocol_fractions(features)

    for column in [
        "unique_flow_count",
        "gtpu_teid_count",
        "gtpu_qfi_count",
        "src_ip_unique_count",
        "dst_ip_unique_count",
        "src_port_unique_count",
        "dst_port_unique_count",
    ]:
        features[column] = float(min(int(round(features[column])), packet_count))

    unique_flow_count = max(1, int(round(features["unique_flow_count"])))
    features["unique_flow_count"] = float(unique_flow_count)
    features["packets_per_flow_mean"] = float(packet_count / unique_flow_count)
    features["bytes_per_flow_mean"] = float(byte_count / unique_flow_count)
    features["packets_per_flow_std"] = float(max(0.0, features["packets_per_flow_std"]))

    features["small_packet_ratio"] = _clamp(features["small_packet_ratio"], 0.0, 1.0)
    features["large_packet_ratio"] = _clamp(features["large_packet_ratio"], 0.0, 1.0 - features["small_packet_ratio"])

    features["inter_arrival_mean_ms"] = float(max(0.0, features["inter_arrival_mean_ms"]))
    features["inter_arrival_std_ms"] = float(max(0.0, features["inter_arrival_std_ms"]))
    features["inter_arrival_max_ms"] = float(
        max(features["inter_arrival_mean_ms"], features["inter_arrival_max_ms"], 0.0)
    )
    features["inter_arrival_cv"] = (
        float(features["inter_arrival_std_ms"] / features["inter_arrival_mean_ms"])
        if features["inter_arrival_mean_ms"] > 0
        else 0.0
    )

    min_packet_size = float(max(0.0, features["min_packet_size"]))
    max_packet_size = float(max(min_packet_size, features["max_packet_size"]))
    median_packet_size = _clamp(features["median_packet_size"], min_packet_size, max_packet_size)
    avg_packet_size = _clamp(byte_count / packet_count, min_packet_size, max_packet_size)
    features["min_packet_size"] = min_packet_size
    features["max_packet_size"] = max_packet_size
    features["median_packet_size"] = median_packet_size
    features["avg_packet_size"] = avg_packet_size
    features["packet_size_std"] = float(max(0.0, features["packet_size_std"]))

    features["top_flow_packet_share"] = _clamp(
        features["top_flow_packet_share"],
        1.0 / packet_count,
        1.0,
    )

    if features["gtpu_packet_fraction"] <= 0.0:
        features["gtpu_teid_count"] = 0.0
        features["gtpu_qfi_count"] = 0.0
        features["gtpu_top_teid_share"] = 0.0
    else:
        features["gtpu_top_teid_share"] = _clamp(features["gtpu_top_teid_share"], 0.0, 1.0)

    if features["tcp_fraction"] <= 0.0:
        for column in ["syn_fraction", "ack_fraction", "rst_fraction", "fin_fraction", "psh_fraction"]:
            features[column] = 0.0

    for entropy_column, count_column in ENTROPY_BOUNDS.items():
        unique_count = int(round(features[count_column]))
        upper_bound = math.log2(unique_count) if unique_count > 0 else 0.0
        features[entropy_column] = _clamp(features[entropy_column], 0.0, upper_bound)

    active_protocols = sum(1 for column in PROTOCOL_FRACTION_COLUMNS if features[column] > 0.0)
    protocol_entropy_upper = math.log2(active_protocols) if active_protocols > 0 else 0.0
    features["protocol_entropy"] = _clamp(features["protocol_entropy"], 0.0, protocol_entropy_upper)

    return {column: float(features[column]) for column in NUMERIC_FEATURE_COLUMNS}


def _build_interpolated_candidate(
    left: dict[str, object],
    right: dict[str, object],
    *,
    label: str,
    alpha: float,
    offset_seconds: float,
    duration_seconds: float,
) -> AugmentationCandidate:
    features = {
        column: (1.0 - alpha) * float(left[column]) + alpha * float(right[column])
        for column in NUMERIC_FEATURE_COLUMNS
    }
    constrained = _apply_feature_constraints(features, duration_seconds=duration_seconds)
    source_file = str(left["audit_source_file"])
    row: dict[str, object] = dict(constrained)
    row["description"] = build_fault_description(constrained, source_file=source_file)
    row["class"] = label

    start_time = (1.0 - alpha) * float(left["audit_start_time"]) + alpha * float(right["audit_start_time"])
    end_time = max(
        start_time,
        (1.0 - alpha) * float(left["audit_end_time"]) + alpha * float(right["audit_end_time"]),
    )
    audit = AugmentationAuditRecord(
        source_file=source_file,
        window_index=-1,
        start_time=float(start_time),
        end_time=float(end_time),
        packet_count=int(round(constrained["window_packet_count"])),
        label=label,
        is_augmented=True,
        offset_seconds=offset_seconds,
        augmentation_method="local_linear_interpolation",
        parent_window_index_left=int(left["audit_window_index"]),
        parent_window_index_right=int(right["audit_window_index"]),
        mix_alpha=float(alpha),
    )
    return AugmentationCandidate(row=row, audit=audit, offset_seconds=offset_seconds)


def augment_training_corpus(
    config: PreprocessorConfig | None = None,
    *,
    target_count: int | None = None,
    target_classes: Iterable[str] | None = None,
    offset_step_seconds: float = 0.25,
    output_csv_name: str = DEFAULT_AUGMENTED_TRAINING_CSV_NAME,
    audit_csv_name: str = DEFAULT_AUGMENTED_AUDIT_CSV_NAME,
) -> pd.DataFrame:
    config = config or PreprocessorConfig()
    if not config.training_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {config.training_dir}")

    normalized_target_classes = _normalize_target_classes(config, target_classes)
    class_dirs = [path for path in sorted(config.training_dir.iterdir()) if path.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class folders found in {config.training_dir}")

    offsets = _generate_offsets(config.window_size_seconds, offset_step_seconds)
    base_frame, base_audit_frame = _load_base_training_data(config)
    if len(base_frame) != len(base_audit_frame):
        raise ValueError("Training feature and audit files must contain the same number of rows.")

    class_counts: Counter[str] = Counter(str(value) for value in base_frame["class"])
    audit_with_metadata = base_audit_frame.rename(columns={column: f"audit_{column}" for column in base_audit_frame.columns})
    combined_frame = pd.concat(
        [base_frame.reset_index(drop=True), audit_with_metadata.reset_index(drop=True)],
        axis=1,
    )

    resolved_target_count = target_count if target_count is not None else max(class_counts.values(), default=0)
    augmented_rows = base_frame.to_dict(orient="records")
    augmented_audits = (
        base_audit_frame.assign(
            is_augmented=False,
            offset_seconds=0.0,
            augmentation_method="original",
            parent_window_index_left=pd.NA,
            parent_window_index_right=pd.NA,
            mix_alpha=pd.NA,
        )
        .to_dict(orient="records")
    )

    for label, existing_count in sorted(class_counts.items()):
        if normalized_target_classes is not None and label not in normalized_target_classes:
            continue

        desired_count = max(resolved_target_count, existing_count)
        additional_needed = desired_count - existing_count
        if additional_needed <= 0:
            continue

        selected_offsets = _preferred_offsets_for_additional_rows(offsets, existing_count, additional_needed)
        candidates_by_offset: dict[float, list[AugmentationCandidate]] = {offset: [] for offset in selected_offsets}
        class_frame = combined_frame[combined_frame["class"] == label].copy()
        class_frame.sort_values(["audit_source_file", "audit_start_time"], inplace=True)
        if class_frame.empty:
            continue

        print(f"Augmenting class '{label}' from {len(class_frame)} base windows")
        for source_file, source_group in class_frame.groupby("audit_source_file", sort=True):
            records = source_group.to_dict(orient="records")
            if len(records) == 1:
                records = [records[0], records[0]]
            adjacent_pairs = list(zip(records, records[1:]))
            for offset_seconds in selected_offsets:
                alpha = offset_seconds / config.window_size_seconds
                candidates_by_offset[offset_seconds].extend(
                    [
                        _build_interpolated_candidate(
                            left,
                            right,
                            label=label,
                            alpha=alpha,
                            offset_seconds=offset_seconds,
                            duration_seconds=config.window_size_seconds,
                        )
                        for left, right in adjacent_pairs
                    ]
                )

        selected_candidates = _select_augmented_candidates(candidates_by_offset, additional_needed)
        for candidate in selected_candidates:
            augmented_rows.append(candidate.row)
            augmented_audits.append(asdict(candidate.audit))

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    augmented_frame = _ensure_training_columns(pd.DataFrame(augmented_rows))
    augmented_frame.to_csv(config.processed_dir / output_csv_name, index=False)
    pd.DataFrame(augmented_audits).to_csv(config.processed_dir / audit_csv_name, index=False)
    return augmented_frame
