from __future__ import annotations


def build_fault_description(features: dict[str, float]) -> str:
    """Generate deterministic 5G fault narratives from window features.

    The rules are intentionally conservative and map observable packet-level
    signatures to likely fault points. They are informed by:
    - 3GPP TS 23.501 / TS 23.503 QoS monitoring concepts for packet delay,
      data-rate, congestion, and service quality signals.
    - IETF RFC 3393 and RFC 5481 guidance on packet delay variation proxies.
    - Flooding-attack literature emphasizing packet-rate spikes, entropy shifts,
      concentration, and short-packet dominance.
    """

    packets_per_second = features["packets_per_second"]
    bytes_per_second = features["bytes_per_second"]
    inter_arrival_std_ms = features["inter_arrival_std_ms"]
    inter_arrival_cv = features["inter_arrival_cv"]
    burst_packet_ratio = features["burst_packet_ratio"]
    silent_gap_ratio = features["silent_gap_ratio"]
    top_flow_packet_share = features["top_flow_packet_share"]
    src_ip_entropy = features["src_ip_entropy"]
    dst_ip_entropy = features["dst_ip_entropy"]
    small_packet_ratio = features["small_packet_ratio"]
    duplicate_packet_ratio = features["duplicate_packet_ratio"]
    retransmission_like_ratio = features["retransmission_like_ratio"]
    gtpu_packet_fraction = features["gtpu_packet_fraction"]
    gtpu_top_teid_share = features["gtpu_top_teid_share"]
    unique_flow_count = features["unique_flow_count"]

    if (
        packets_per_second >= 500
        and top_flow_packet_share >= 0.45
        and small_packet_ratio >= 0.45
        and (src_ip_entropy <= 1.5 or dst_ip_entropy <= 1.5)
    ):
        return (
            "Potential fault point: anomalous flooding concentration on the 5G user plane or an upstream ingress source. "
            "Explanation: this 2-second window shows an abnormally high packet rate with concentrated flow dominance, "
            "low address diversity, and a high share of small packets, which is consistent with volumetric flooding behavior."
        )

    if (
        bytes_per_second >= 200000
        and inter_arrival_std_ms >= 20
        and inter_arrival_cv >= 1.0
        and (burst_packet_ratio >= 0.5 or silent_gap_ratio >= 0.1)
    ) or (
        retransmission_like_ratio >= 0.05 or duplicate_packet_ratio >= 0.05
    ):
        fault_point = "user-plane queueing or transport bottleneck"
        if gtpu_packet_fraction >= 0.2 and gtpu_top_teid_share >= 0.5:
            fault_point = "dominant GTP-U tunnel experiencing user-plane congestion"
        return (
            f"Potential fault point: {fault_point}. "
            "Explanation: the window combines elevated throughput with strong burstiness or delay-variation proxies, "
            "and may also show retransmission-like or duplicate behavior, which aligns with congestion and queue build-up signatures."
        )

    if gtpu_packet_fraction >= 0.2 and unique_flow_count <= 5 and gtpu_top_teid_share >= 0.6:
        return (
            "Potential fault point: localized tunnel hot-spot in the 5G user plane. "
            "Explanation: GTP-U traffic is present and concentrated in a small number of active flows or TEIDs, "
            "suggesting a tunnel-specific load focus without strong evidence of broad attack traffic."
        )

    return (
        "Potential fault point: no dominant fault signature detected in this window. "
        "Explanation: traffic volume, timing variability, and flow diversity appear comparatively stable, "
        "which is more consistent with normal user-plane behavior than with congestion or flooding."
    )
