"""Strict packet ingestion and fixed, non-overlapping capture windows.

Raw identifiers stay in memory for aggregation and never become model inputs.
Labels identify scenario periods, not verified malicious packets.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PACKET_COLUMNS = (
    "frame.number", "frame.time_epoch", "frame.len", "eth.src", "eth.dst",
    "ip.src", "ip.dst", "ip.proto", "tcp.srcport", "tcp.dstport", "tcp.flags",
    "tcp.stream", "udp.srcport", "udp.dstport", "udp.stream", "dns.qry.name",
    "dns.qry.type", "kerberos.msg_type", "ldap.protocolOp", "smb2.cmd",
)


def read_packet_csv(path: Path) -> pd.DataFrame:
    """Read UTF-16 Windows exports or UTF-8, without guessing bad rows away."""
    with path.open("rb") as stream:
        bom = stream.read(4)
    encoding = "utf-16" if bom.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    frame = pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
    missing = set(PACKET_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing packet columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path.name}: empty packet capture")
    for name in ("frame.number", "frame.time_epoch", "frame.len"):
        parsed = pd.to_numeric(frame[name], errors="coerce")
        if not np.isfinite(parsed).all() or (parsed < 0).any():
            raise ValueError(f"{path.name}: invalid {name}")
        frame[name] = parsed
    if frame["frame.number"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate frame numbers")
    if not np.equal(frame["frame.number"], np.floor(frame["frame.number"])).all():
        raise ValueError(f"{path.name}: frame numbers must be integers")
    return frame.sort_values(["frame.time_epoch", "frame.number"], kind="stable").reset_index(drop=True)


def _numbers(series: pd.Series) -> pd.Series:
    # Multi-valued Wireshark fields use commas; use the outermost decoded value.
    return pd.to_numeric(series.astype(str).str.split(",").str[0], errors="coerce")


def _flags(value: str) -> int:
    try:
        return int(str(value).split(",")[0], 0)
    except (ValueError, TypeError):
        return 0


def _aggregate(packets: pd.DataFrame, window_seconds: float) -> dict[str, float]:
    n = len(packets)
    lengths = packets["frame.len"].to_numpy(dtype=float)
    times = packets["frame.time_epoch"].to_numpy(dtype=float)
    tcp = _numbers(packets["tcp.srcport"])
    td = _numbers(packets["tcp.dstport"])
    udp = _numbers(packets["udp.srcport"])
    ud = _numbers(packets["udp.dstport"])
    flags = packets["tcp.flags"].map(_flags).astype("int64")
    ip_proto = _numbers(packets["ip.proto"])
    out = {
        "f_packet_count": float(n),
        "f_byte_count": float(lengths.sum()),
        "f_packets_per_second": n / window_seconds,
        "f_bytes_per_second": float(lengths.sum()) / window_seconds,
        "f_length_mean": float(lengths.mean()) if n else 0.,
        "f_length_std": float(lengths.std()) if n else 0.,
        "f_length_max": float(lengths.max()) if n else 0.,
        "f_iat_mean": float(np.diff(times).mean()) if n > 1 else 0.,
        "f_iat_std": float(np.diff(times).std()) if n > 1 else 0.,
        "f_tcp_count": float((ip_proto == 6).sum()),
        "f_udp_count": float((ip_proto == 17).sum()),
        "f_icmp_count": float(ip_proto.isin([1, 58]).sum()),
        "f_unique_source_count": float(packets.loc[packets["ip.src"] != "", "ip.src"].nunique()),
        "f_unique_destination_count": float(packets.loc[packets["ip.dst"] != "", "ip.dst"].nunique()),
        "f_unique_destination_ports": float(pd.concat([td, ud]).nunique()),
        "f_unique_dns_queries": float(packets.loc[packets["dns.qry.name"] != "", "dns.qry.name"].nunique()),
    }
    for name, bit in (("syn", 2), ("ack", 16), ("rst", 4), ("fin", 1), ("psh", 8)):
        out[f"f_tcp_{name}_count"] = float(((flags & bit) != 0).sum())
    out["f_tcp_syn_without_ack_count"] = float((((flags & 2) != 0) & ((flags & 16) == 0)).sum())
    # Fixed protocol groups, never ephemeral port identities or host addresses.
    for name, ports in {
        "dns": [53], "kerberos": [88, 464], "ldap": [389, 636, 3268, 3269],
        "smb": [139, 445], "rpc": [135], "http": [80, 443],
    }.items():
        out[f"f_{name}_port_count"] = float((tcp.isin(ports) | td.isin(ports) | udp.isin(ports) | ud.isin(ports)).sum())
    for name, column in (("dns", "dns.qry.type"), ("kerberos", "kerberos.msg_type"), ("ldap", "ldap.protocolOp"), ("smb2", "smb2.cmd")):
        out[f"f_{name}_decoded_count"] = float(packets[column].ne("").sum())
    return out


def window_packets(
    packets: pd.DataFrame, run: dict, window_seconds: float = 5.,
    exclude_management: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Keep the complete time grid, including zero-traffic full windows.

    Exclude the last incomplete interval to avoid encoding capture stop times.
    Management RDP/SSH traffic is removed before behavioral aggregation.
    """
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")
    start = float(packets["frame.time_epoch"].min())
    stop = float(packets["frame.time_epoch"].max())
    count = int(math.floor((stop - start) / window_seconds))
    if count < 10:
        raise ValueError(f"{run['experiment_id']}: fewer than 10 complete windows; use a shorter window or collect longer")
    management = pd.Series(False, index=packets.index)
    if exclude_management:
        for column in ("tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport"):
            management |= _numbers(packets[column]).isin([22, 3389])
    kept = packets.loc[~management].copy()
    kept["_window"] = np.floor((kept["frame.time_epoch"] - start) / window_seconds).astype(int)
    grouped = {int(i): p for i, p in kept.groupby("_window", sort=False)}
    empty = packets.iloc[:0]
    rows = []
    for i in range(count):
        row = {
            "experiment_id": run["experiment_id"], "session_id": run["session_id"],
            "window_index": i, "window_start": start + i * window_seconds,
            "window_end": start + (i + 1) * window_seconds,
            "label": int(run["label"]), "attack_type": run["attack_type"],
            "label_quality": "capture_period_weak_label",
        }
        row.update(_aggregate(grouped.get(i, empty), window_seconds))
        rows.append(row)
    result = pd.DataFrame(rows)
    audit = {
        "experiment_id": run["experiment_id"], "session_id": run["session_id"],
        "label": int(run["label"]), "attack_type": run["attack_type"],
        "input_packets": len(packets), "capture_seconds": stop - start,
        "management_packets_excluded": int(management.sum()),
        "complete_windows": count,
        "packets_in_complete_windows": int(result["f_packet_count"].sum()),
        "packets_in_discarded_partial_window": int((kept["_window"] >= count).sum()),
        "empty_windows": int(result["f_packet_count"].eq(0).sum()),
        "packet_observation_policy": "Retain observations; packet CSVs cannot reliably identify PktMon duplicate groups",
    }
    return result, audit


def prepare_dataset(
    telemetry_root: Path, manifest_path: Path, window_seconds: float = 5.,
    exclude_management: bool = True, include_events: bool = False,
) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = manifest.get("runs", [])
    if manifest.get("schema_version") != 1 or not runs:
        raise ValueError("Manifest must have schema_version=1 and non-empty runs")
    ids, sessions = set(), set()
    frames, audits = [], []
    for run in runs:
        required = {"experiment_id", "session_id", "csv", "label", "attack_type"}
        if not required <= set(run):
            raise ValueError(f"Run missing fields: {sorted(required - set(run))}")
        if not run["experiment_id"] or not run["session_id"]:
            raise ValueError("Experiment and session IDs must be non-empty")
        if run["experiment_id"] in ids or run["session_id"] in sessions:
            raise ValueError("Each run must have unique experiment_id and session_id")
        if type(run["label"]) is not int or run["label"] not in (0, 1):
            raise ValueError("Labels must be integer 0 or 1")
        if (run["attack_type"] == "BENIGN") != (run["label"] == 0):
            raise ValueError("BENIGN requires label 0; attack scenarios require label 1")
        ids.add(run["experiment_id"])
        sessions.add(run["session_id"])
        path = (telemetry_root / run["csv"]).resolve()
        if not path.is_relative_to(telemetry_root.resolve()):
            raise ValueError("CSV paths must stay inside the telemetry directory")
        packets = read_packet_csv(path)
        # Validate every supplied label before filtering any observations.
        for column in ("label", "attack_state"):
            if column in packets and not _numbers(packets[column]).eq(run["label"]).all():
                raise ValueError(f"{path.name}: {column} conflicts with manifest")
        if "experiment_id" in packets and not packets["experiment_id"].eq(run["experiment_id"]).all():
            raise ValueError(f"{path.name}: experiment_id conflicts with manifest")
        if "attack_type" in packets:
            normalized = packets["attack_type"].replace("", "BENIGN")
            if not normalized.eq(run["attack_type"]).all():
                raise ValueError(f"{path.name}: attack_type conflicts with manifest")
        original_count = len(packets)
        capture_audit = None
        if run.get("pcapng"):
            from .pcap import duplicate_frame_numbers
            capture = (telemetry_root / run["pcapng"]).resolve()
            if not capture.is_relative_to(telemetry_root.resolve()):
                raise ValueError("PCAPNG paths must stay inside the telemetry directory")
            duplicates, capture_audit = duplicate_frame_numbers(capture)
            expected_frames = set(range(1, capture_audit["packet_count"] + 1))
            if set(packets["frame.number"]) != expected_frames:
                raise ValueError(f"{path.name}: CSV frame numbers do not match PCAPNG")
            packets = packets.loc[~packets["frame.number"].isin(duplicates)].copy()
            capture_audit["source_sha256"] = hashlib.sha256(capture.read_bytes()).hexdigest()
        windows, audit = window_packets(packets, run, window_seconds, exclude_management)
        audit["input_packets"] = original_count
        audit["deduplicated_packets"] = len(packets)
        if capture_audit is not None:
            audit["pcapng"] = capture_audit
            audit["packet_observation_policy"] = capture_audit["policy"]
        audit["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.append(windows)
        audits.append(audit)
    data = pd.concat(frames, ignore_index=True)
    report = {
        "schema_version": 1, "window_seconds": window_seconds,
        "label_quality": "capture_period_weak_label", "runs": audits,
        "total_input_packets": sum(a["input_packets"] for a in audits),
        "total_windows": len(data), "feature_count": sum(c.startswith("f_") for c in data),
        "management_filter": "Exclude TCP/UDP ports 22 and 3389" if exclude_management else "disabled",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "excluded_inputs": manifest.get("excluded", []),
    }
    if include_events:
        from .events import aggregate_events
        event_data, event_audit = aggregate_events(telemetry_root, data)
        data = data.merge(event_data, on=["experiment_id", "window_index"], validate="one_to_one")
        report["events"] = event_audit
        report["feature_count"] = sum(c.startswith("f_") for c in data)
    return data, report
