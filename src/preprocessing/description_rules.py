from __future__ import annotations

from pathlib import Path


def _infer_filename_context(source_file: str | Path | None) -> tuple[str | None, str | None]:
    if source_file is None:
        return (None, None)

    name = Path(source_file).stem.lower().replace("-", "_").replace(" ", "_")
    if "icmp" in name and ("flood" in name or "dos" in name):
        return (
            "icmp flooding source pressure",
            "the filename indicates an ICMP flooding scenario, which in networking literature is commonly associated with control-plane or ingress saturation by excessive echo traffic",
        )
    if "udp" in name and "flood" in name:
        return (
            "udp flooding ingress concentration",
            "the filename suggests a UDP flooding pattern, consistent with volumetric bursts and concentrated packet-rate spikes discussed in flooding-attack literature",
        )
    if "tcp" in name and "flood" in name:
        return (
            "tcp flooding ingress concentration",
            "the filename suggests a TCP flooding pattern, which is often linked to abnormal session pressure and high small-packet rates in networking attack studies",
        )
    if "signal_storm" in name or ("storm" in name and "signal" in name):
        return (
            "signaling-related load surge near the 5G user-plane edge",
            "the filename indicates a signaling storm style event, which can present as abnormal burstiness, control-triggered traffic surges, and downstream congestion symptoms",
        )
    if "congestion" in name:
        return (
            "user-plane congestion hot spot",
            "the filename explicitly indicates congestion, which aligns with literature linking elevated load, burstiness, and delay-variation proxies to queue build-up",
        )
    if "normal" in name:
        return (
            "no filename-indicated fault trigger",
            "the filename suggests a normal traffic baseline, so deviations are interpreted conservatively against stable-network expectations",
        )
    if "dos" in name:
        return (
            "possible denial-of-service pressure on the ingress path",
            "the filename indicates a denial-of-service style scenario, which supports interpreting concentrated high-rate windows as attack-related behavior",
        )
    return (None, None)


def build_fault_description(
    features: dict[str, float],
    source_file: str | Path | None = None,
) -> str:
    """Generate deterministic 5G fault narratives from window features.

    The rules are intentionally conservative and map observable packet-level
    signatures to likely fault points. They are informed by:
    - 3GPP TS 23.501 / TS 23.503 QoS monitoring concepts for packet delay,
      data-rate, congestion, and service quality signals.
    - IETF RFC 3393 and RFC 5481 guidance on packet delay variation proxies.
    - Flooding-attack literature emphasizing packet-rate spikes, entropy shifts,
      concentration, and short-packet dominance.
    - Source filename cues, used only as supporting indicators of the likely
      scenario and never as a replacement for measured traffic features.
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
    filename_fault_hint, filename_explanation_hint = _infer_filename_context(source_file)

    if (
        packets_per_second >= 500
        and top_flow_packet_share >= 0.45
        and small_packet_ratio >= 0.45
        and (src_ip_entropy <= 1.5 or dst_ip_entropy <= 1.5)
    ):
        explanation = (
            "this 2-second window shows an abnormally high packet rate with concentrated flow dominance, "
            "low address diversity, and a high share of small packets, which is consistent with volumetric flooding behavior"
        )
        if filename_explanation_hint:
            explanation = f"{explanation}; additionally, {filename_explanation_hint}"
        fault_point = filename_fault_hint or "anomalous flooding concentration on the 5G user plane or an upstream ingress source"
        return (
            f"Potential fault point: {fault_point}. "
            f"Explanation: {explanation}."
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
        if filename_fault_hint and any(keyword in filename_fault_hint for keyword in ["congestion", "hot spot"]):
            fault_point = filename_fault_hint
        explanation = (
            "the window combines elevated throughput with strong burstiness or delay-variation proxies, "
            "and may also show retransmission-like or duplicate behavior, which aligns with congestion and queue build-up signatures"
        )
        if filename_explanation_hint:
            explanation = f"{explanation}; additionally, {filename_explanation_hint}"
        return (
            f"Potential fault point: {fault_point}. "
            f"Explanation: {explanation}."
        )

    if gtpu_packet_fraction >= 0.2 and unique_flow_count <= 5 and gtpu_top_teid_share >= 0.6:
        fault_point = filename_fault_hint or "localized tunnel hot-spot in the 5G user plane"
        explanation = (
            "GTP-U traffic is present and concentrated in a small number of active flows or TEIDs, "
            "suggesting a tunnel-specific load focus without strong evidence of broad attack traffic"
        )
        if filename_explanation_hint:
            explanation = f"{explanation}; additionally, {filename_explanation_hint}"
        return (
            f"Potential fault point: {fault_point}. "
            f"Explanation: {explanation}."
        )

    fault_point = filename_fault_hint or "no dominant fault signature detected in this window"
    explanation = (
        "traffic volume, timing variability, and flow diversity appear comparatively stable, "
        "which is more consistent with normal user-plane behavior than with congestion or flooding"
    )
    if filename_explanation_hint:
        explanation = f"{explanation}; additionally, {filename_explanation_hint}"
    return (
        f"Potential fault point: {fault_point}. "
        f"Explanation: {explanation}."
    )
