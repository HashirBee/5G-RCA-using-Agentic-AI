from pathlib import Path

from preprocessing.augmentation import (
    AugmentationAuditRecord,
    AugmentationCandidate,
    _allocate_bucket_quotas,
    _generate_offsets,
    _preferred_offsets_for_additional_rows,
    _select_augmented_candidates,
)


def _candidate(start_time: float, offset_seconds: float) -> AugmentationCandidate:
    audit = AugmentationAuditRecord(
        source_file=str(Path("sample.pcap")),
        window_index=int(start_time),
        start_time=start_time,
        end_time=start_time + 2.0,
        packet_count=10,
        label="normal traffic",
        is_augmented=True,
        offset_seconds=offset_seconds,
    )
    return AugmentationCandidate(
        row={"window_packet_count": 10.0, "description": "test", "class": "normal traffic"},
        audit=audit,
        offset_seconds=offset_seconds,
    )


def test_generate_offsets_excludes_zero_and_window_boundary() -> None:
    offsets = _generate_offsets(window_size_seconds=2.0, offset_step_seconds=0.5)
    assert offsets == [0.5, 1.0, 1.5]


def test_allocate_bucket_quotas_preserves_requested_total() -> None:
    quotas = _allocate_bucket_quotas({0.25: 10, 0.5: 20, 0.75: 30}, required_count=12)
    assert sum(quotas.values()) == 12
    assert quotas[0.75] >= quotas[0.5] >= quotas[0.25]


def test_select_augmented_candidates_spreads_choices_across_offsets() -> None:
    candidates_by_offset = {
        0.25: [_candidate(start_time=float(index), offset_seconds=0.25) for index in range(6)],
        0.5: [_candidate(start_time=float(index + 10), offset_seconds=0.5) for index in range(6)],
        0.75: [_candidate(start_time=float(index + 20), offset_seconds=0.75) for index in range(6)],
    }

    selected = _select_augmented_candidates(candidates_by_offset, required_count=6)

    assert len(selected) == 6
    assert {candidate.offset_seconds for candidate in selected} == {0.25, 0.5, 0.75}


def test_preferred_offsets_scale_with_additional_rows_needed() -> None:
    offsets = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]

    assert _preferred_offsets_for_additional_rows(offsets, base_count=1342, required_count=673) == [1.0]
    assert _preferred_offsets_for_additional_rows(offsets, base_count=264, required_count=1751) == [1.0, 0.75, 1.25, 0.5, 1.5, 0.25, 1.75]
