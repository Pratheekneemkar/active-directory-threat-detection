"""Optional, time-bounded EVTX count features without retaining event payloads.

The exported Windows logs are cumulative.  They must never be labelled in bulk
using the directory that contains them: only events inside the corresponding
packet windows contribute to that experiment's features.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Iterator
from xml.etree import ElementTree

import numpy as np
import pandas as pd


CHANNELS = {
    "security": (
        "Security.evtx",
        "Security",
        (4624, 4625, 4634, 4672, 4720, 4724, 4728, 4732, 4738, 4768,
         4769, 4771, 4776, 4662, 5136, 5140, 5145, 5156),
    ),
    "sysmon": (
        "Sysmon-Operational.evtx",
        "Microsoft-Windows-Sysmon/Operational",
        (1, 3, 5, 7, 10, 11, 22),
    ),
    "powershell": (
        "PowerShell-Operational.evtx",
        "Microsoft-Windows-PowerShell/Operational",
        (4103, 4104),
    ),
}

EVENT_FEATURES = tuple(
    f"f_evtx_{alias}_{event_id}"
    for alias, (_, _, event_ids) in CHANNELS.items()
    for event_id in event_ids
)

# EVTX FILETIME values have finer precision than Python's datetime.  Decode
# records close to a bound conservatively so rounding cannot exclude an event.
TIMESTAMP_TOLERANCE_SECONDS = 0.000001


@dataclass(frozen=True)
class EventRecord:
    """Only fields needed for counting and internal record deduplication."""

    timestamp: float
    provider: str
    event_id: int
    channel: str
    computer: str
    record_id: str

    @property
    def identity(self) -> tuple[str, str, str, str, float]:
        # Record IDs alone are reused after log resets and across computers.
        return (self.provider, self.computer, self.channel,
                self.record_id, self.timestamp)


@dataclass(frozen=True)
class _OutsideWindowRecord:
    """Native metadata marker for a record whose XML need not be expanded."""

    timestamp: float
    record_id: int


def _timestamp(value: object) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
    else:
        text = str(value).strip()
        try:
            result = float(text)
        except ValueError:
            instant = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if instant.tzinfo is None:
                raise ValueError("EVTX/window datetime must include a timezone")
            result = instant.astimezone(timezone.utc).timestamp()
    if not np.isfinite(result):
        raise ValueError("EVTX/window timestamp must be finite")
    return result


def parse_event_xml(xml: str) -> EventRecord:
    """Read System metadata only; EventData/UserData never leave this function."""
    element = ElementTree.fromstring(xml)
    system = element.find("{*}System")
    if system is None:
        raise ValueError("EVTX record has no System metadata")

    def required_text(name: str) -> str:
        node = system.find("{*}" + name)
        if node is None or not node.text or not node.text.strip():
            raise ValueError(f"EVTX record has no {name}")
        return node.text.strip()

    provider = system.find("{*}Provider")
    created = system.find("{*}TimeCreated")
    if provider is None or not provider.get("Name"):
        raise ValueError("EVTX record has no Provider name")
    if created is None or not created.get("SystemTime"):
        raise ValueError("EVTX record has no TimeCreated timestamp")
    return EventRecord(
        timestamp=_timestamp(created.attrib["SystemTime"]),
        provider=provider.attrib["Name"],
        event_id=int(required_text("EventID")),
        channel=required_text("Channel"),
        computer=required_text("Computer"),
        record_id=required_text("EventRecordID"),
    )


def _validated_records(log, path: Path):
    """Fail closed when python-evtx would quietly stop on damaged records."""
    header = log.get_file_header()
    # python-evtx's generic verify() rejects valid Windows version 3.2 logs.
    # Validate the supported versions and the checksum independently instead.
    if not (
        header.check_magic()
        and header.major_version() == 3
        and header.minor_version() in (1, 2)
        and header.header_chunk_size() == 4096
        and header.checksum() == header.calculate_checksum()
    ):
        raise ValueError(f"Invalid EVTX header or checksum: {path}")
    chunks = list(log.chunks())
    if len(chunks) != header.chunk_count():
        raise ValueError(f"Truncated EVTX chunks: {path}")
    for chunk_index, chunk in enumerate(chunks):
        if not chunk.verify():
            raise ValueError(f"Invalid EVTX chunk checksum: {path}, chunk {chunk_index}")
        end = chunk.next_record_offset()
        if not 512 <= end <= 65536:
            raise ValueError(f"Invalid EVTX chunk bounds: {path}, chunk {chunk_index}")
        expected = (
            0 if end == 512 else
            chunk.file_last_record_number() - chunk.file_first_record_number() + 1
        )
        if expected < 0:
            raise ValueError(f"Invalid EVTX record range: {path}, chunk {chunk_index}")
        count = 0
        for record in chunk.records():
            count += 1
            yield record
        # Chunk.records() catches InvalidRecordException internally, so a
        # checksum alone does not prove it returned all declared records.
        if count != expected:
            raise ValueError(f"Incomplete EVTX records: {path}, chunk {chunk_index}")


def _decode_record(
    record, start: float | None = None, end: float | None = None,
) -> EventRecord | _OutsideWindowRecord:
    timestamp = _timestamp(record.timestamp())
    if (
        (start is not None and timestamp < start - TIMESTAMP_TOLERANCE_SECONDS)
        or (end is not None and timestamp >= end + TIMESTAMP_TOLERANCE_SECONDS)
    ):
        return _OutsideWindowRecord(timestamp, int(record.record_num()))
    event = parse_event_xml(record.xml())
    if abs(event.timestamp - timestamp) > TIMESTAMP_TOLERANCE_SECONDS:
        raise ValueError("EVTX native timestamp disagrees with XML SystemTime")
    return event


def _iter_evtx_records(
    path: Path, start: float | None = None, end: float | None = None,
) -> Iterator[EventRecord | _OutsideWindowRecord]:
    try:
        from Evtx.Evtx import Evtx
    except ImportError as exc:
        raise ImportError(
            "EVTX support requires the optional dependency: "
            "pip install '.[events]'"
        ) from exc
    try:
        # Some parser versions stop iteration quietly on a non-EVTX input.
        # Reject that case before it can become a plausible all-zero feature.
        with path.open("rb") as source:
            if source.read(8) != b"ElfFile\x00" or path.stat().st_size < 4096:
                raise ValueError(f"Invalid or truncated EVTX file: {path}")
        with Evtx(str(path)) as log:
            for index, record in enumerate(_validated_records(log, path), start=1):
                try:
                    yield _decode_record(record, start, end)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid EVTX metadata in {path.name}, record {index}"
                    ) from exc
    except (ValueError, ImportError):
        raise
    except Exception as exc:
        raise ValueError(f"Cannot read EVTX file: {path}") from exc


def _validate_windows(windows: pd.DataFrame) -> pd.DataFrame:
    required = {"experiment_id", "window_index", "window_start", "window_end"}
    missing = sorted(required.difference(windows.columns))
    if missing:
        raise ValueError(f"Missing EVTX window columns: {missing}")
    if windows.empty:
        raise ValueError("Cannot aggregate EVTX for an empty window table")
    if windows[list(required)].isna().any().any():
        raise ValueError("EVTX window metadata cannot contain missing values")
    if windows.duplicated(["experiment_id", "window_index"]).any():
        raise ValueError("EVTX window keys must be unique")
    result = windows[["experiment_id", "window_index", "window_start", "window_end"]].copy()
    result["experiment_id"] = result["experiment_id"].astype(str)
    if not result["experiment_id"].map(
        lambda value: re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None
    ).all():
        raise ValueError("Experiment IDs must contain only letters, numbers, _ or -")
    for column in ("window_start", "window_end"):
        result[column] = result[column].map(_timestamp)
    if (result["window_end"] <= result["window_start"]).any():
        raise ValueError("EVTX windows must have positive duration")
    ordered = result.sort_values("window_start", kind="stable")
    if (ordered["window_start"].to_numpy()[1:]
            < ordered["window_end"].to_numpy()[:-1]).any():
        raise ValueError(
            "EVTX windows overlap; cumulative records cannot be assigned "
            "unambiguously to experiments"
        )
    return result.reset_index(drop=True)


def aggregate_events(
    telemetry_root: Path, windows: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Return fixed count features plus a payload-free ingestion audit.

    Windows are half-open [window_start, window_end), may be supplied in any
    order, and may use epoch seconds or timezone-aware ISO timestamps.  All
    expected exports must exist.  Missing/corrupt data raises an error instead
    of being indistinguishable from a genuine zero event count. All native
    records are scanned and checked; XML is expanded only for records in the
    capture envelope (plus a conservative timestamp rounding margin).
    """
    bounds = _validate_windows(windows)
    telemetry_root = Path(telemetry_root)
    experiments = sorted(bounds["experiment_id"].unique())
    missing_files = [
        f"Exports/{experiment}/{filename}"
        for experiment in experiments
        for filename, _, _ in CHANNELS.values()
        if not (telemetry_root / "Exports" / experiment / filename).is_file()
    ]
    if missing_files:
        raise FileNotFoundError("Missing EVTX exports: " + ", ".join(missing_files))

    result = bounds[["experiment_id", "window_index"]].copy()
    counts = np.zeros((len(bounds), len(EVENT_FEATURES)), dtype=np.int64)
    feature_index = {feature: index for index, feature in enumerate(EVENT_FEATURES)}
    report = {
        "window_semantics": "half-open [start, end)",
        "deduplication": "provider/computer/channel/record_id/timestamp within experiment",
        "outside_record_deduplication": "native record number/timestamp within each export for records skipped before XML decoding",
        "payloads_retained": False,
        "parsed_records_definition": "native record headers scanned after chunk integrity validation, including records skipped before XML decoding",
        "timestamp_prefilter": "native record timestamp; XML decoded only inside capture envelope or within 1 microsecond of bounds",
        "integrity_validation": "all active chunk checksums and declared record counts; XML/native timestamp agreement for decoded records",
        "feature_count": len(EVENT_FEATURES),
        "missing_files": [],
        "files": [],
        "parsed_records": 0,
        "xml_decoded_records": 0,
        "xml_skipped_records": 0,
        "duplicate_records": 0,
        "out_of_window_records": 0,
        "unselected_event_records": 0,
        "counted_records": 0,
    }
    for experiment in experiments:
        group = bounds.loc[bounds["experiment_id"] == experiment].sort_values(
            "window_start", kind="stable"
        )
        starts = group["window_start"].to_numpy()
        ends = group["window_end"].to_numpy()
        positions = group.index.to_numpy()
        seen = set()
        for alias, (filename, expected_channel, event_ids) in CHANNELS.items():
            path = telemetry_root / "Exports" / experiment / filename
            file_report = {
                "experiment_id": experiment,
                "channel": alias,
                "parsed_records": 0,
                "xml_decoded_records": 0,
                "xml_skipped_records": 0,
                "duplicate_records": 0,
                "out_of_window_records": 0,
                "unselected_event_records": 0,
                "counted_records": 0,
            }
            selected_ids = set(event_ids)
            skipped_seen = set()
            for event in _iter_evtx_records(path, start=float(starts[0]), end=float(ends[-1])):
                file_report["parsed_records"] += 1
                if isinstance(event, _OutsideWindowRecord):
                    file_report["xml_skipped_records"] += 1
                    identity = (event.record_id, event.timestamp)
                    if identity in skipped_seen:
                        file_report["duplicate_records"] += 1
                    else:
                        skipped_seen.add(identity)
                        file_report["out_of_window_records"] += 1
                    continue
                file_report["xml_decoded_records"] += 1
                if event.channel != expected_channel:
                    raise ValueError(
                        f"Unexpected event channel in Exports/{experiment}/{filename}"
                    )
                if event.identity in seen:
                    file_report["duplicate_records"] += 1
                    continue
                seen.add(event.identity)
                position = int(np.searchsorted(starts, event.timestamp, side="right") - 1)
                if position < 0 or event.timestamp >= ends[position]:
                    file_report["out_of_window_records"] += 1
                    continue
                if event.event_id not in selected_ids:
                    file_report["unselected_event_records"] += 1
                    continue
                feature = f"f_evtx_{alias}_{event.event_id}"
                counts[positions[position], feature_index[feature]] += 1
                file_report["counted_records"] += 1
            report["files"].append(file_report)
            for key in ("parsed_records", "xml_decoded_records", "xml_skipped_records",
                        "duplicate_records", "out_of_window_records",
                        "unselected_event_records", "counted_records"):
                report[key] += file_report[key]
    result = pd.concat(
        [result, pd.DataFrame(counts, columns=EVENT_FEATURES)], axis=1
    )
    return result, report
