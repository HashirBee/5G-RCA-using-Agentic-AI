from __future__ import annotations

from collections import Counter, defaultdict
import math
from statistics import mean, median, pstdev

from .pcap_reader import PacketRecord
from .schemas import NUMERIC_FEATURE_COLUMNS
from .windowing import PacketWindow


def _safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(pstdev(values))


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _shannon_entropy(values: list[object]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = sum(counts.values())
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return float(entropy)


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _port_is_well_known(port: int | None) -> bool:
    return port is not None and 0 <= port <= 1023


def extract_window_features(window: PacketWindow) -> dict[str, float]:
    packets = window.packets
    lengths = [float(packet.length) for packet in packets]
    timestamps = [packet.timestamp for packet in packets]
    inter_arrivals_ms = [
        max((timestamps[index] - timestamps[index - 1]) * 1000.0, 0.0)
        for index in range(1, len(timestamps))
    ]
    flows = [packet.flow_key for packet in packets]
    flow_counter = Counter(flows)
    bytes_per_flow: dict[tuple[object, ...], int] = defaultdict(int)
    first_seen_flows: set[tuple[object, ...]] = set()
    src_ips = [packet.src_ip for packet in packets if packet.src_ip]
    dst_ips = [packet.dst_ip for packet in packets if packet.dst_ip]
    src_ports = [packet.src_port for packet in packets if packet.src_port is not None]
    dst_ports = [packet.dst_port for packet in packets if packet.dst_port is not None]
    protocols = [packet.protocol for packet in packets]
    teids = [packet.teid for packet in packets if packet.teid is not None]
    qfis = [packet.qfi for packet in packets if packet.qfi is not None]
    packet_count = len(packets)
    byte_count = sum(int(packet.length) for packet in packets)
    duration = window.duration if window.duration > 0 else 2.0

    duplicate_fingerprints = Counter(packet.fingerprint for packet in packets)
    duplicate_packets = sum(max(count - 1, 0) for count in duplicate_fingerprints.values())

    tcp_packets = [packet for packet in packets if packet.protocol == "TCP"]
    seqs_by_flow: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for packet in packets:
        bytes_per_flow[packet.flow_key] += packet.length
        if packet.flow_key not in first_seen_flows:
            first_seen_flows.add(packet.flow_key)
        if packet.protocol == "TCP" and packet.seq is not None:
            seqs_by_flow[packet.flow_key].append(packet.seq)

    retransmission_like = 0
    out_of_order_like = 0
    for seqs in seqs_by_flow.values():
        seen: set[int] = set()
        previous = None
        for seq in seqs:
            if seq in seen:
                retransmission_like += 1
            if previous is not None and seq < previous:
                out_of_order_like += 1
            seen.add(seq)
            previous = seq

    flow_packet_sizes = list(flow_counter.values())
    flow_byte_sizes = list(bytes_per_flow.values())
    top_flow_packets = max(flow_packet_sizes, default=0)
    top_teid_share = 0.0
    if teids:
        teid_counter = Counter(teids)
        top_teid_share = _ratio(max(teid_counter.values()), len(teids))

    small_packets = sum(1 for size in lengths if size < 200.0)
    large_packets = sum(1 for size in lengths if size > 1200.0)
    burst_packets = sum(1 for delay in inter_arrivals_ms if delay < 10.0)
    silent_gaps = sum(1 for delay in inter_arrivals_ms if delay > 200.0)

    tcp_flag_counts = Counter(
        flag for packet in tcp_packets for flag in packet.tcp_flags
    )

    feature_values = {
        "window_packet_count": float(packet_count),
        "window_byte_count": float(byte_count),
        "packets_per_second": _ratio(packet_count, duration),
        "bytes_per_second": _ratio(byte_count, duration),
        "avg_packet_size": _safe_mean(lengths),
        "median_packet_size": float(median(lengths)) if lengths else 0.0,
        "packet_size_std": _safe_std(lengths),
        "min_packet_size": float(min(lengths)) if lengths else 0.0,
        "max_packet_size": float(max(lengths)) if lengths else 0.0,
        "small_packet_ratio": _ratio(small_packets, packet_count),
        "large_packet_ratio": _ratio(large_packets, packet_count),
        "inter_arrival_mean_ms": _safe_mean(inter_arrivals_ms),
        "inter_arrival_std_ms": _safe_std(inter_arrivals_ms),
        "inter_arrival_max_ms": float(max(inter_arrivals_ms)) if inter_arrivals_ms else 0.0,
        "inter_arrival_cv": _ratio(_safe_std(inter_arrivals_ms), _safe_mean(inter_arrivals_ms)),
        "burst_packet_ratio": _ratio(burst_packets, len(inter_arrivals_ms)),
        "silent_gap_ratio": _ratio(silent_gaps, len(inter_arrivals_ms)),
        "unique_flow_count": float(len(flow_counter)),
        "new_flow_ratio": _ratio(len(first_seen_flows), packet_count),
        "packets_per_flow_mean": _safe_mean([float(size) for size in flow_packet_sizes]),
        "packets_per_flow_std": _safe_std([float(size) for size in flow_packet_sizes]),
        "bytes_per_flow_mean": _safe_mean([float(size) for size in flow_byte_sizes]),
        "top_flow_packet_share": _ratio(top_flow_packets, packet_count),
        "src_ip_entropy": _shannon_entropy(src_ips),
        "dst_ip_entropy": _shannon_entropy(dst_ips),
        "src_port_entropy": _shannon_entropy(src_ports),
        "dst_port_entropy": _shannon_entropy(dst_ports),
        "protocol_entropy": _shannon_entropy(protocols),
        "udp_fraction": _ratio(sum(1 for packet in packets if packet.protocol == "UDP"), packet_count),
        "tcp_fraction": _ratio(sum(1 for packet in packets if packet.protocol == "TCP"), packet_count),
        "icmp_fraction": _ratio(sum(1 for packet in packets if packet.protocol == "ICMP"), packet_count),
        "other_protocol_fraction": _ratio(sum(1 for packet in packets if packet.protocol == "OTHER"), packet_count),
        "well_known_port_fraction": _ratio(
            sum(
                1
                for packet in packets
                if _port_is_well_known(packet.src_port) or _port_is_well_known(packet.dst_port)
            ),
            packet_count,
        ),
        "gtpu_packet_fraction": _ratio(sum(1 for packet in packets if packet.teid is not None), packet_count),
        "gtpu_teid_count": float(len(set(teids))),
        "gtpu_top_teid_share": float(top_teid_share),
        "gtpu_qfi_count": float(len(set(qfis))),
        "syn_fraction": _ratio(tcp_flag_counts.get("S", 0), len(tcp_packets)),
        "ack_fraction": _ratio(tcp_flag_counts.get("A", 0), len(tcp_packets)),
        "rst_fraction": _ratio(tcp_flag_counts.get("R", 0), len(tcp_packets)),
        "fin_fraction": _ratio(tcp_flag_counts.get("F", 0), len(tcp_packets)),
        "psh_fraction": _ratio(tcp_flag_counts.get("P", 0), len(tcp_packets)),
        "duplicate_packet_ratio": _ratio(duplicate_packets, packet_count),
        "retransmission_like_ratio": _ratio(retransmission_like, len(tcp_packets)),
        "out_of_order_like_ratio": _ratio(out_of_order_like, len(tcp_packets)),
        "src_ip_unique_count": float(len(set(src_ips))),
        "dst_ip_unique_count": float(len(set(dst_ips))),
        "src_port_unique_count": float(len(set(src_ports))),
        "dst_port_unique_count": float(len(set(dst_ports))),
    }

    return {
        column: float(feature_values.get(column, 0.0))
        for column in NUMERIC_FEATURE_COLUMNS
    }
