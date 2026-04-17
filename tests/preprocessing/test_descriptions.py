from preprocessing.description_rules import build_fault_description


def test_description_detects_flooding_signature() -> None:
    description = build_fault_description(
        {
            "packets_per_second": 800.0,
            "bytes_per_second": 90000.0,
            "inter_arrival_std_ms": 5.0,
            "inter_arrival_cv": 0.4,
            "burst_packet_ratio": 0.9,
            "silent_gap_ratio": 0.0,
            "top_flow_packet_share": 0.8,
            "src_ip_entropy": 0.7,
            "dst_ip_entropy": 0.6,
            "small_packet_ratio": 0.8,
            "duplicate_packet_ratio": 0.0,
            "retransmission_like_ratio": 0.0,
            "gtpu_packet_fraction": 0.0,
            "gtpu_top_teid_share": 0.0,
            "unique_flow_count": 1.0,
        }
    )

    assert "flooding" in description.lower()


def test_description_detects_congestion_signature() -> None:
    description = build_fault_description(
        {
            "packets_per_second": 120.0,
            "bytes_per_second": 250000.0,
            "inter_arrival_std_ms": 40.0,
            "inter_arrival_cv": 1.4,
            "burst_packet_ratio": 0.7,
            "silent_gap_ratio": 0.2,
            "top_flow_packet_share": 0.3,
            "src_ip_entropy": 2.2,
            "dst_ip_entropy": 2.0,
            "small_packet_ratio": 0.2,
            "duplicate_packet_ratio": 0.07,
            "retransmission_like_ratio": 0.08,
            "gtpu_packet_fraction": 0.5,
            "gtpu_top_teid_share": 0.6,
            "unique_flow_count": 6.0,
        }
    )

    assert "congestion" in description.lower() or "queue" in description.lower()
