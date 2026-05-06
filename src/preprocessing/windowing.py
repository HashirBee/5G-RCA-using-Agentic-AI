from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import math
from pathlib import Path
from typing import Iterable, Iterator

from .pcap_reader import PacketRecord, iter_packet_records


@dataclass(slots=True)
class PacketWindow:
    source_file: Path
    window_index: int
    start_time: float
    end_time: float
    packets: list[PacketRecord]

    @property
    def duration(self) -> float:
        return max(self.end_time - self.start_time, 0.0)


@dataclass(slots=True)
class _ActiveWindow:
    start_time: float
    end_time: float
    window_index: int
    packets: list[PacketRecord]


def iter_windows(
    packets: Iterable[PacketRecord],
    window_size_seconds: float,
    stride_seconds: float,
    include_partial_final_window: bool = True,
    min_packets_per_window: int = 1,
    source_file: Path | None = None,
    origin_time: float | None = None,
) -> Iterator[PacketWindow]:
    packet_iter = iter(packets)
    try:
        first_packet = next(packet_iter)
    except StopIteration:
        return

    if stride_seconds <= 0 or window_size_seconds <= 0:
        raise ValueError("Window size and stride must be positive.")

    origin = first_packet.timestamp if origin_time is None else origin_time
    next_window_start = origin
    next_window_index = 0
    active_windows: list[_ActiveWindow] = []
    last_timestamp = origin

    def open_windows_until(timestamp: float) -> None:
        nonlocal next_window_start, next_window_index
        window_position = math.floor((timestamp - origin) / stride_seconds)
        latest_start = origin + (window_position * stride_seconds)
        while next_window_start <= latest_start + 1e-9:
            active_windows.append(
                _ActiveWindow(
                    start_time=next_window_start,
                    end_time=next_window_start + window_size_seconds,
                    window_index=next_window_index,
                    packets=[],
                )
            )
            next_window_start += stride_seconds
            next_window_index += 1

    def flush_closed_windows(timestamp: float) -> Iterator[PacketWindow]:
        while active_windows and active_windows[0].end_time <= timestamp:
            active = active_windows.pop(0)
            if len(active.packets) >= min_packets_per_window:
                yield PacketWindow(
                    source_file=source_file or Path("<memory>"),
                    window_index=active.window_index,
                    start_time=active.start_time,
                    end_time=active.end_time,
                    packets=active.packets,
                )

    open_windows_until(first_packet.timestamp)
    for packet in chain([first_packet], packet_iter):
        last_timestamp = packet.timestamp
        yield from flush_closed_windows(packet.timestamp)
        open_windows_until(packet.timestamp)
        for active in active_windows:
            if active.start_time <= packet.timestamp < active.end_time:
                active.packets.append(packet)

    if include_partial_final_window:
        for active in active_windows:
            if len(active.packets) >= min_packets_per_window:
                yield PacketWindow(
                    source_file=source_file or Path("<memory>"),
                    window_index=active.window_index,
                    start_time=active.start_time,
                    end_time=min(active.end_time, last_timestamp),
                    packets=active.packets,
                )
    else:
        yield from flush_closed_windows(float("inf"))


def build_windows(
    packets: list[PacketRecord],
    window_size_seconds: float,
    stride_seconds: float,
    include_partial_final_window: bool = True,
    min_packets_per_window: int = 1,
    source_file: Path | None = None,
    origin_time: float | None = None,
) -> list[PacketWindow]:
    return list(
        iter_windows(
            packets=sorted(packets, key=lambda packet: packet.timestamp),
            window_size_seconds=window_size_seconds,
            stride_seconds=stride_seconds,
            include_partial_final_window=include_partial_final_window,
            min_packets_per_window=min_packets_per_window,
            source_file=source_file,
            origin_time=origin_time,
        )
    )


def iter_window_capture_file(
    path: Path,
    window_size_seconds: float,
    stride_seconds: float,
    include_partial_final_window: bool = True,
    min_packets_per_window: int = 1,
    origin_time: float | None = None,
) -> Iterator[PacketWindow]:
    yield from iter_windows(
        packets=iter_packet_records(path),
        window_size_seconds=window_size_seconds,
        stride_seconds=stride_seconds,
        include_partial_final_window=include_partial_final_window,
        min_packets_per_window=min_packets_per_window,
        source_file=path,
        origin_time=origin_time,
    )


def window_capture_file(
    path: Path,
    window_size_seconds: float,
    stride_seconds: float,
    include_partial_final_window: bool = True,
    min_packets_per_window: int = 1,
    origin_time: float | None = None,
) -> list[PacketWindow]:
    return list(
        iter_window_capture_file(
            path=path,
            window_size_seconds=window_size_seconds,
            stride_seconds=stride_seconds,
            include_partial_final_window=include_partial_final_window,
            min_packets_per_window=min_packets_per_window,
            origin_time=origin_time,
        )
    )
