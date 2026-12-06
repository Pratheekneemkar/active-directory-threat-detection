"""Read PCAPNG packet identity without exposing packet contents.

PktMon can observe the same packet at multiple capture components. The exported
PCAPNG files do not retain component IDs, so this is a conservative, explicitly
time-bounded heuristic: equal captured bytes and lengths within 100 microseconds.
Longer repeated transmissions are retained. CSV features alone are insufficient
for this comparison.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import math
from pathlib import Path
import struct


def _options(body: bytes, endian: str, fail) -> dict[int, list[bytes]]:
    """Parse padded PCAPNG options, rejecting incomplete option values."""
    result: dict[int, list[bytes]] = {}
    position = 0
    while position < len(body):
        if len(body) - position < 4:
            fail("incomplete option header")
        code, length = struct.unpack_from(endian + "HH", body, position)
        position += 4
        if code == 0:
            if length != 0 or any(body[position:]):
                fail("invalid end-of-options marker")
            break
        padded_length = (length + 3) & ~3
        if position + padded_length > len(body):
            fail("truncated option value")
        result.setdefault(code, []).append(body[position:position + length])
        position += padded_length
    return result


def duplicate_frame_numbers(
    path: Path, tolerance_seconds: float = 0.0001,
) -> tuple[set[int], dict]:
    """Return duplicate 1-based Enhanced Packet Block numbers and count audit.

    Decimal and binary ``if_tsresol`` and signed ``if_tsoffset`` are respected,
    with microseconds as the PCAPNG default. Rational timestamps avoid loss of
    nanosecond precision at epoch scale. Deduplication is scoped to a section
    and compares each observation with the last *retained* equal packet.

    Untimed Simple Packet Blocks and obsolete Packet Blocks are rejected rather
    than silently corrupting the CSV frame-number mapping. Malformed/truncated
    files raise ValueError; no incomplete result is returned.
    """
    if not math.isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be finite and non-negative")
    tolerance = Fraction(str(tolerance_seconds))
    path = Path(path)
    duplicates: set[int] = set()
    last_kept: dict[bytes, Fraction] = {}
    interfaces: list[tuple[int, int, int]] = []
    sections = total_interfaces = packets = truncated = kept_truncated = 0
    endian: str | None = None

    with path.open("rb") as stream:
        file_size = path.stat().st_size
        while stream.tell() < file_size:
            position = stream.tell()

            def fail(message: str):
                raise ValueError(f"{path.name}: PCAPNG at byte {position}: {message}")

            header = stream.read(8)
            if len(header) != 8:
                fail("truncated block header")
            is_section = header[:4] == b"\x0a\x0d\x0d\x0a"
            prefix = b""
            if is_section:
                prefix = stream.read(4)
                if prefix == b"\x4d\x3c\x2b\x1a":
                    endian = "<"
                elif prefix == b"\x1a\x2b\x3c\x4d":
                    endian = ">"
                else:
                    fail("invalid or truncated section byte-order magic")
            if endian is None:
                fail("file must begin with a Section Header Block")
            block_type, length = struct.unpack(endian + "II", header)
            minimum = 28 if is_section else 12
            if length < minimum or length % 4:
                fail("invalid block length")
            if position + length > file_size:
                fail("truncated block")
            remainder = stream.read(length - 8 - len(prefix))
            if len(remainder) != length - 8 - len(prefix):
                fail("truncated block")
            if struct.unpack(endian + "I", remainder[-4:])[0] != length:
                fail("block length trailer does not match header")
            body = prefix + remainder[:-4]

            if is_section:
                major, minor = struct.unpack_from(endian + "HH", body, 4)
                if (major, minor) != (1, 0):
                    fail("unsupported PCAPNG section version")
                _options(body[16:], endian, fail)
                interfaces = []
                last_kept = {}
                sections += 1
            elif block_type == 1:  # Interface Description Block
                if len(body) < 8:
                    fail("short Interface Description Block")
                _, _, snaplen = struct.unpack_from(endian + "HHI", body)
                options = _options(body[8:], endian, fail)
                resolution = options.get(9, [b"\x06"])
                if len(resolution) != 1 or len(resolution[0]) != 1:
                    fail("invalid or unknown interface timestamp resolution")
                value = resolution[0][0]
                # Both PCAPNG encodings are exact, including sub-nanosecond
                # resolutions; avoid floating-point timestamp conversion.
                denominator = (2 ** (value & 127)) if value & 128 else (10 ** value)
                offsets = options.get(14, [b"\x00" * 8])
                if len(offsets) != 1 or len(offsets[0]) != 8:
                    fail("invalid interface timestamp offset")
                offset = struct.unpack(endian + "q", offsets[0])[0]
                interfaces.append((denominator, offset, snaplen))
                total_interfaces += 1
            elif block_type == 6:  # Enhanced Packet Block
                if len(body) < 20:
                    fail("short Enhanced Packet Block")
                interface, high, low, captured, original = struct.unpack_from(endian + "IIIII", body)
                if interface >= len(interfaces):
                    fail("packet references an undefined interface")
                denominator, offset, snaplen = interfaces[interface]
                if captured > original or (snaplen and captured > snaplen):
                    fail("invalid captured/original packet lengths")
                padded_length = (captured + 3) & ~3
                if 20 + padded_length > len(body):
                    fail("truncated packet data")
                _options(body[20 + padded_length:], endian, fail)
                packet = body[20:20 + captured]
                timestamp = Fraction((high << 32) | low, denominator) + offset
                digest = hashlib.sha256(struct.pack("!II", captured, original) + packet).digest()
                packets += 1
                is_truncated = captured < original
                truncated += is_truncated
                previous = last_kept.get(digest)
                if previous is not None and 0 <= timestamp - previous <= tolerance:
                    duplicates.add(packets)
                else:
                    last_kept[digest] = timestamp
                    kept_truncated += is_truncated
            elif block_type in (2, 3):
                fail("unsupported Packet Block; timed Enhanced Packet Blocks are required for frame mapping")

    if sections == 0:
        raise ValueError(f"{path.name}: PCAPNG contains no Section Header Block")
    if packets == 0:
        raise ValueError(f"{path.name}: PCAPNG contains no Enhanced Packet Blocks")
    return duplicates, {
        "packet_count": packets,
        "duplicate_packets": len(duplicates),
        "retained_packets": packets - len(duplicates),
        "truncated_packets": truncated,
        "retained_truncated_packets": kept_truncated,
        "section_count": sections,
        "interface_count": total_interfaces,
        "tolerance_seconds": tolerance_seconds,
        "policy": "equal captured bytes and captured/original lengths within tolerance of last retained observation; section scoped",
        "component_metadata_available": False,
        "packet_contents_retained": False,
    }
