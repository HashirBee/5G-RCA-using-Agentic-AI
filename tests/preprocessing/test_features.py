from pathlib import Path

from preprocessing.features import extract_window_features
from preprocessing.pcap_reader import PacketRecord
from preprocessing.windowing import PacketWindow


def test_extract_window_features_produces_expected_keys() -> None:
    packets = [
        PacketRecord(
            timestamp=0.0,
            length=100,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=1111,
            dst_port=80,
            protocol="TCP",
            tcp_flags={"S", "A"},
            flow_key=("10.0.0.1", "10.0.0.2", 1111, 80, "TCP"),
            teid=None,
            qfi=None,
            payload_size=60,
            fingerprint=("a", 1),
            seq=1,
        ),
        PacketRecord(
            timestamp=0.02,
            length=120,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=1111,
            dst_port=80,
            protocol="TCP",
            tcp_flags={"A"},
            flow_key=("10.0.0.1", "10.0.0.2", 1111, 80, "TCP"),
            teid=None,
            qfi=None,
            payload_size=70,
            fingerprint=("a", 2),
            seq=2,
        ),
    ]
    window = PacketWindow(
        source_file=Path("sample.pcap"),
        window_index=0,
        start_time=0.0,
        end_time=2.0,
        packets=packets,
    )

    features = extract_window_features(window)

    assert features["window_packet_count"] == 2.0
    assert features["tcp_fraction"] == 1.0
    assert features["udp_fraction"] == 0.0
    assert features["packets_per_second"] == 1.0
    assert "gtpu_teid_count" in features
