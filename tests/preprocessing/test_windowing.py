from pathlib import Path

from preprocessing.pcap_reader import PacketRecord
from preprocessing.windowing import build_windows


def _packet(timestamp: float) -> PacketRecord:
    return PacketRecord(
        timestamp=timestamp,
        length=128,
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=1234,
        dst_port=2152,
        protocol="UDP",
        tcp_flags=set(),
        flow_key=("10.0.0.1", "10.0.0.2", 1234, 2152, "UDP"),
        teid=100,
        qfi=9,
        payload_size=100,
        fingerprint=("10.0.0.1", "10.0.0.2", 1234, 2152, "UDP", 128, None),
        seq=None,
    )


def test_build_windows_uses_two_second_boundaries() -> None:
    packets = [_packet(0.1), _packet(0.9), _packet(2.1), _packet(3.8)]
    windows = build_windows(
        packets=packets,
        window_size_seconds=2.0,
        stride_seconds=2.0,
        include_partial_final_window=True,
        source_file=Path("sample.pcap"),
    )

    assert len(windows) == 2
    assert [len(window.packets) for window in windows] == [2, 2]
    assert windows[0].window_index == 0
    assert windows[1].window_index == 1
