from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from scapy.all import PcapNgReader, PcapReader, raw  # type: ignore[import-untyped]
from scapy.layers.inet import ICMP, IP, TCP, UDP  # type: ignore[import-untyped]


@dataclass(slots=True)
class PacketRecord:
    timestamp: float
    length: int
    src_ip: str | None
    dst_ip: str | None
    src_port: int | None
    dst_port: int | None
    protocol: str
    tcp_flags: set[str]
    flow_key: tuple[str | None, str | None, int | None, int | None, str]
    teid: int | None
    qfi: int | None
    payload_size: int
    fingerprint: tuple[object, ...]
    seq: int | None


def _is_pcap(path: Path) -> bool:
    return path.suffix.lower() in {".pcap", ".pcapng", ".cap"}


def iter_capture_files(path: Path, recursive: bool = True) -> list[Path]:
    if path.is_file() and _is_pcap(path):
        return [path]
    pattern = "**/*" if recursive else "*"
    return sorted(
        [candidate for candidate in path.glob(pattern) if candidate.is_file() and _is_pcap(candidate)]
    )


def _extract_gtpu_fields(payload_bytes: bytes) -> tuple[int | None, int | None]:
    if len(payload_bytes) < 8:
        return (None, None)
    if payload_bytes[0] != 0x30 and payload_bytes[0] != 0x34:
        return (None, None)
    if payload_bytes[1] != 0xFF:
        return (None, None)

    teid = int.from_bytes(payload_bytes[4:8], byteorder="big")
    qfi = None
    flags = payload_bytes[0]
    has_extension = bool(flags & 0x04)
    if has_extension and len(payload_bytes) >= 12:
        next_extension_type = payload_bytes[11]
        if next_extension_type == 0x85 and len(payload_bytes) >= 16:
            pdu_session_container = payload_bytes[12:16]
            qfi = pdu_session_container[1] & 0x3F
    return (teid, qfi)


def _read_packet(packet) -> PacketRecord | None:
    timestamp = float(getattr(packet, "time", 0.0))
    packet_bytes = bytes(raw(packet))
    length = len(packet_bytes)
    payload_size = 0
    src_ip = None
    dst_ip = None
    src_port = None
    dst_port = None
    protocol = "OTHER"
    tcp_flags: set[str] = set()
    seq = None

    if IP in packet:
        ip_layer = packet[IP]
        src_ip = getattr(ip_layer, "src", None)
        dst_ip = getattr(ip_layer, "dst", None)
        payload_size = int(getattr(ip_layer, "len", length))

    if TCP in packet:
        tcp_layer = packet[TCP]
        protocol = "TCP"
        src_port = int(tcp_layer.sport)
        dst_port = int(tcp_layer.dport)
        seq = int(getattr(tcp_layer, "seq", 0))
        flags = str(getattr(tcp_layer, "flags", ""))
        tcp_flags = {flag for flag in flags if flag.isalpha()}
    elif UDP in packet:
        udp_layer = packet[UDP]
        protocol = "UDP"
        src_port = int(udp_layer.sport)
        dst_port = int(udp_layer.dport)
    elif ICMP in packet:
        protocol = "ICMP"

    teid = None
    qfi = None
    if protocol == "UDP" and (src_port == 2152 or dst_port == 2152):
        teid, qfi = _extract_gtpu_fields(packet_bytes[-min(len(packet_bytes), 64):])

    flow_key = (src_ip, dst_ip, src_port, dst_port, protocol)
    fingerprint = (src_ip, dst_ip, src_port, dst_port, protocol, length, seq)

    return PacketRecord(
        timestamp=timestamp,
        length=length,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=protocol,
        tcp_flags=tcp_flags,
        flow_key=flow_key,
        teid=teid,
        qfi=qfi,
        payload_size=payload_size,
        fingerprint=fingerprint,
        seq=seq,
    )


def iter_packet_records(path: Path) -> Iterator[PacketRecord]:
    reader_cls = PcapNgReader if path.suffix.lower() == ".pcapng" else PcapReader
    with reader_cls(str(path)) as reader:
        for packet in reader:
            try:
                record = _read_packet(packet)
            except Exception:
                continue
            if record is not None:
                yield record
