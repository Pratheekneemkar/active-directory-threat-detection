"""PCAPNG regression checks for real retransmissions and frame mapping."""

from pathlib import Path
import struct
import tempfile
import unittest

from adlab_ml.pcap import duplicate_frame_numbers


def block(kind, body, endian="<"):
    length = len(body) + 12
    return struct.pack(endian + "II", kind, length) + body + struct.pack(endian + "I", length)


def option(code, data, endian="<"):
    return struct.pack(endian + "HH", code, len(data)) + data + b"\0" * (-len(data) % 4)


def section(endian="<"):
    return block(0x0A0D0D0A, struct.pack(endian + "IHHq", 0x1A2B3C4D, 1, 0, -1), endian)


def interface(endian="<", options=b"", snaplen=0):
    return block(1, struct.pack(endian + "HHI", 1, 0, snaplen) + options, endian)


def packet(timestamp, data=b"packet", original=None, iface=0, endian="<"):
    original = len(data) if original is None else original
    header = struct.pack(endian + "IIIII", iface, timestamp >> 32, timestamp & 0xFFFFFFFF, len(data), original)
    return block(6, header + data + b"\0" * (-len(data) % 4), endian)


class PcapTests(unittest.TestCase):
    def parse(self, data, tolerance=0.0001):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture.pcapng"
            path.write_bytes(data)
            return duplicate_frame_numbers(path, tolerance)

    def test_interleaved_duplicates_and_real_retransmissions(self):
        data = section() + interface()
        data += packet(1_000_000) + packet(1_000_001, b"other") + packet(1_000_004)
        data += packet(1_200_000) + packet(1_200_001)
        duplicates, audit = self.parse(data)
        self.assertEqual(duplicates, {3, 5})
        self.assertEqual(audit["packet_count"], 5)
        self.assertEqual(audit["retained_packets"], 3)
        self.assertFalse(audit["packet_contents_retained"])

    def test_compare_last_retained_observation_and_boundary(self):
        data = section() + interface() + packet(0) + packet(100) + packet(101) + packet(102)
        self.assertEqual(self.parse(data)[0], {2, 4})

    def test_nanoseconds_keep_precision_at_epoch_scale(self):
        opts = option(9, b"\x09") + option(0, b"")
        base = 1_790_000_000_000_000_000
        data = section() + interface(options=opts)
        data += packet(base) + packet(base + 100_000) + packet(base + 100_001)
        self.assertEqual(self.parse(data)[0], {2})

    def test_big_endian_and_interface_timestamp_offsets(self):
        endian = ">"
        options = option(9, b"\x09", endian) + option(14, struct.pack(">q", 1), endian)
        data = section(endian) + interface(endian) + interface(endian, options)
        data += packet(1_000_000, endian=endian)
        data += packet(1_000, iface=1, endian=endian)
        self.assertEqual(self.parse(data)[0], {2})

    def test_binary_timestamp_resolution(self):
        data = section() + interface(options=option(9, b"\x94"))
        data += packet(1 << 20) + packet((1 << 20) + 1)
        self.assertEqual(self.parse(data)[0], {2})

    def test_truncated_packets_and_original_lengths_are_distinct(self):
        data = section() + interface() + packet(0, b"abc", 100)
        data += packet(1, b"abc", 100) + packet(2, b"abc", 101)
        duplicates, audit = self.parse(data)
        self.assertEqual(duplicates, {2})
        self.assertEqual(audit["truncated_packets"], 3)
        self.assertEqual(audit["retained_truncated_packets"], 2)

    def test_new_section_resets_interfaces_and_packet_identity(self):
        data = section() + interface() + packet(0) + section(">") + interface(">") + packet(0, endian=">")
        duplicates, audit = self.parse(data)
        self.assertEqual(duplicates, set())
        self.assertEqual(audit["section_count"], 2)
        self.assertEqual(audit["interface_count"], 2)

    def test_non_monotonic_time_does_not_delete_earlier_packet(self):
        data = section() + interface() + packet(100) + packet(99)
        self.assertEqual(self.parse(data)[0], set())

    def test_malformed_inputs_fail_closed(self):
        valid = section() + interface() + packet(0)
        cases = {
            "truncated block": valid[:-1],
            "trailer": valid[:-4] + b"\0\0\0\0",
            "undefined interface": section() + packet(0),
            "captured/original": section() + interface() + packet(0, b"abc", 2),
            "timestamp resolution": section() + interface(options=option(9, b"\x06\x09")) + packet(0),
            "timestamp offset": section() + interface(options=option(14, b"\0")) + packet(0),
            "byte-order": block(0x0A0D0D0A, b"\0" * 16),
            "Section Header": interface() + packet(0),
            "Packet Block": section() + interface() + block(3, b"\0" * 4),
            "no Enhanced": section() + interface(),
            "no Section": b"",
            "option value": section() + interface(options=struct.pack("<HH", 9, 8)) + packet(0),
            "snap length": section() + interface(snaplen=1) + packet(0),
        }
        for expected, data in cases.items():
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                self.parse(data)

    def test_invalid_tolerance(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tolerance"):
                self.parse(section() + interface() + packet(0), value)


if __name__ == "__main__":
    unittest.main()
