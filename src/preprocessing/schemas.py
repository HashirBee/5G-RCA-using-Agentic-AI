from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


NUMERIC_FEATURE_COLUMNS = [
    "window_packet_count",
    "window_byte_count",
    "packets_per_second",
    "bytes_per_second",
    "avg_packet_size",
    "median_packet_size",
    "packet_size_std",
    "min_packet_size",
    "max_packet_size",
    "small_packet_ratio",
    "large_packet_ratio",
    "inter_arrival_mean_ms",
    "inter_arrival_std_ms",
    "inter_arrival_max_ms",
    "inter_arrival_cv",
    "burst_packet_ratio",
    "silent_gap_ratio",
    "unique_flow_count",
    "new_flow_ratio",
    "packets_per_flow_mean",
    "packets_per_flow_std",
    "bytes_per_flow_mean",
    "top_flow_packet_share",
    "src_ip_entropy",
    "dst_ip_entropy",
    "src_port_entropy",
    "dst_port_entropy",
    "protocol_entropy",
    "udp_fraction",
    "tcp_fraction",
    "icmp_fraction",
    "other_protocol_fraction",
    "well_known_port_fraction",
    "gtpu_packet_fraction",
    "gtpu_teid_count",
    "gtpu_top_teid_share",
    "gtpu_qfi_count",
    "syn_fraction",
    "ack_fraction",
    "rst_fraction",
    "fin_fraction",
    "psh_fraction",
    "duplicate_packet_ratio",
    "retransmission_like_ratio",
    "out_of_order_like_ratio",
    "src_ip_unique_count",
    "dst_ip_unique_count",
    "src_port_unique_count",
    "dst_port_unique_count",
]

FINAL_TRAINING_COLUMNS = [*NUMERIC_FEATURE_COLUMNS, "description", "class"]
FINAL_INFERENCE_COLUMNS = [*NUMERIC_FEATURE_COLUMNS, "description"]


@dataclass(slots=True)
class FeatureSchema:
    version: str
    window_size_seconds: float
    stride_seconds: float
    numeric_features: list[str]
    training_columns: list[str]
    inference_columns: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_feature_schema(version: str, window_size_seconds: float, stride_seconds: float) -> FeatureSchema:
    return FeatureSchema(
        version=version,
        window_size_seconds=window_size_seconds,
        stride_seconds=stride_seconds,
        numeric_features=list(NUMERIC_FEATURE_COLUMNS),
        training_columns=list(FINAL_TRAINING_COLUMNS),
        inference_columns=list(FINAL_INFERENCE_COLUMNS),
    )


def write_schema_file(schema: FeatureSchema, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(schema.to_dict(), indent=2), encoding="utf-8")
