"""Meaningful EVTX boundary, cumulative-log and metadata regression tests."""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from adlab_ml.events import (
    CHANNELS, EVENT_FEATURES, EventRecord, aggregate_events, parse_event_xml,
    _decode_record, _OutsideWindowRecord, _validated_records,
)


class EventMetadataTests(unittest.TestCase):
    def test_parse_namespaced_system_only(self):
        record = parse_event_xml('''
        <Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event">
          <System><Provider Name="Microsoft-Windows-Security-Auditing"/>
          <EventID Qualifiers="0">4625</EventID>
          <TimeCreated SystemTime="2026-10-05T12:00:00.1234567Z"/>
          <EventRecordID>99</EventRecordID><Channel>Security</Channel>
          <Computer>private-domain-controller</Computer></System>
          <EventData><Data Name="Password">do-not-retain</Data></EventData>
        </Event>''')
        self.assertEqual(record.event_id, 4625)
        self.assertEqual(record.record_id, "99")
        self.assertAlmostEqual(record.timestamp, 1791201600.123456, places=5)
        self.assertNotIn("do-not-retain", repr(record))

    def test_missing_timestamp_and_timezone_rejected(self):
        for timestamp in ("", "2026-10-05T12:00:00"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                parse_event_xml(
                    '<Event><System><Provider Name="p"/><EventID>1</EventID>'
                    f'<TimeCreated SystemTime="{timestamp}"/>'
                    '<EventRecordID>1</EventRecordID><Channel>Security</Channel>'
                    '<Computer>c</Computer></System></Event>'
                )


class EventIntegrityTests(unittest.TestCase):
    @staticmethod
    def log(minor=2):
        header = Mock()
        header.check_magic.return_value = True
        header.major_version.return_value = 3
        header.minor_version.return_value = minor
        header.header_chunk_size.return_value = 4096
        header.checksum.return_value = 123
        header.calculate_checksum.return_value = 123
        header.chunk_count.return_value = 1
        chunk = Mock()
        chunk.verify.return_value = True
        chunk.next_record_offset.return_value = 600
        chunk.file_first_record_number.return_value = 5
        chunk.file_last_record_number.return_value = 6
        chunk.records.return_value = iter(("record-a", "record-b"))
        log = Mock()
        log.get_file_header.return_value = header
        log.chunks.return_value = iter((chunk,))
        return log, header, chunk

    def test_supported_32_export_passes_explicit_checksum_validation(self):
        log, _, _ = self.log()
        self.assertEqual(list(_validated_records(log, Path("example.evtx"))),
                         ["record-a", "record-b"])

    def test_bad_header_checksum_and_truncated_chunks_fail(self):
        log, header, _ = self.log()
        header.calculate_checksum.return_value = 999
        with self.assertRaisesRegex(ValueError, "header or checksum"):
            list(_validated_records(log, Path("example.evtx")))
        log, header, _ = self.log()
        header.chunk_count.return_value = 2
        with self.assertRaisesRegex(ValueError, "Truncated EVTX chunks"):
            list(_validated_records(log, Path("example.evtx")))

    def test_bad_chunk_checksum_and_silently_missing_records_fail(self):
        log, _, chunk = self.log()
        chunk.verify.return_value = False
        with self.assertRaisesRegex(ValueError, "chunk checksum"):
            list(_validated_records(log, Path("example.evtx")))
        log, _, chunk = self.log()
        chunk.records.return_value = iter(("record-a",))
        with self.assertRaisesRegex(ValueError, "Incomplete EVTX records"):
            list(_validated_records(log, Path("example.evtx")))


class EventTimestampPrefilterTests(unittest.TestCase):
    @staticmethod
    def record(timestamp, xml_timestamp=None):
        record = Mock()
        record.timestamp.return_value = datetime.fromtimestamp(timestamp, timezone.utc)
        record.record_num.return_value = 99
        text = datetime.fromtimestamp(
            timestamp if xml_timestamp is None else xml_timestamp, timezone.utc
        ).isoformat()
        record.xml.return_value = (
            '<Event><System><Provider Name="p"/><EventID>4625</EventID>'
            f'<TimeCreated SystemTime="{text}"/>'
            '<EventRecordID>99</EventRecordID><Channel>Security</Channel>'
            '<Computer>c</Computer></System></Event>'
        )
        return record

    def test_native_outside_records_skip_xml_but_keep_audit_marker(self):
        for timestamp in (-1.0, 30.0):
            with self.subTest(timestamp=timestamp):
                record = self.record(timestamp)
                event = _decode_record(record, start=0.0, end=20.0)
                self.assertIsInstance(event, _OutsideWindowRecord)
                self.assertEqual(event.timestamp, timestamp)
                record.xml.assert_not_called()

    def test_in_range_records_decode_and_verify_xml_timestamp(self):
        record = self.record(10.0)
        event = _decode_record(record, start=0.0, end=20.0)
        self.assertIsInstance(event, EventRecord)
        record.xml.assert_called_once()
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _decode_record(self.record(10.0, xml_timestamp=11.0), start=0.0, end=20.0)

    def test_near_bounds_decode_conservatively(self):
        for timestamp in (-0.0000005, 20.0):
            with self.subTest(timestamp=timestamp):
                record = self.record(timestamp)
                self.assertIsInstance(_decode_record(record, start=0.0, end=20.0), EventRecord)
                record.xml.assert_called_once()


class EventAggregationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for experiment in ("B01", "R01"):
            directory = self.root / "Exports" / experiment
            directory.mkdir(parents=True)
            for filename, _, _ in CHANNELS.values():
                (directory / filename).touch()
        self.windows = pd.DataFrame([
            {"experiment_id": "R01", "window_index": 0,
             "window_start": 20.0, "window_end": 30.0},
            {"experiment_id": "B01", "window_index": 1,
             "window_start": 10.0, "window_end": 20.0},
            {"experiment_id": "B01", "window_index": 0,
             "window_start": 0.0, "window_end": 10.0},
        ])

    @staticmethod
    def event(timestamp, record_id, event_id=4625):
        return EventRecord(timestamp, "provider", event_id, "Security", "dc", str(record_id))

    def test_cumulative_exports_are_clipped_and_duplicates_removed(self):
        # The later export repeats all earlier records, as wevtutil commonly does.
        earlier = [self.event(-1, 1), self.event(0, 2), self.event(10, 3),
                   self.event(19.9, 4), self.event(20, 5), self.event(19.9, 4),
                   self.event(8, 6, 9999)]
        later = earlier + [self.event(20.5, 7), self.event(30, 8)]

        def records(path, start=None, end=None):
            if path.name != "Security.evtx":
                return iter(())
            return iter(earlier if path.parent.name == "B01" else later)

        with patch("adlab_ml.events._iter_evtx_records", side_effect=records):
            features, audit = aggregate_events(self.root, self.windows)
        by_key = features.set_index(["experiment_id", "window_index"])
        self.assertEqual(by_key.loc[("B01", 0), "f_evtx_security_4625"], 1)
        self.assertEqual(by_key.loc[("B01", 1), "f_evtx_security_4625"], 2)
        self.assertEqual(by_key.loc[("R01", 0), "f_evtx_security_4625"], 2)
        self.assertEqual(audit["duplicate_records"], 2)
        self.assertEqual(audit["counted_records"], 5)
        self.assertEqual(audit["unselected_event_records"], 1)
        self.assertEqual(list(features.columns[2:]), list(EVENT_FEATURES))
        self.assertFalse(audit["payloads_retained"])
        self.assertEqual(features["experiment_id"].tolist(), ["R01", "B01", "B01"])

    def test_skipped_xml_records_still_count_as_parsed_outside_records(self):
        def records(path, start=None, end=None):
            if path.name != "Security.evtx":
                return iter(())
            self.assertIsNotNone(start)
            self.assertIsNotNone(end)
            return iter((_OutsideWindowRecord(-1.0, 9),
                         _OutsideWindowRecord(-1.0, 9)))

        with patch("adlab_ml.events._iter_evtx_records", side_effect=records):
            features, audit = aggregate_events(self.root, self.windows)
        self.assertEqual(audit["parsed_records"], 4)
        self.assertEqual(audit["xml_skipped_records"], 4)
        self.assertEqual(audit["xml_decoded_records"], 0)
        self.assertEqual(audit["out_of_window_records"], 2)
        self.assertEqual(audit["duplicate_records"], 2)
        self.assertEqual(features[list(EVENT_FEATURES)].to_numpy().sum(), 0)

    def test_missing_file_is_an_error_not_zero_events(self):
        (self.root / "Exports" / "B01" / "Security.evtx").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "B01/Security.evtx"):
            aggregate_events(self.root, self.windows)

    def test_overlap_is_rejected_before_reading_exports(self):
        self.windows.loc[0, "window_start"] = 19.0
        with self.assertRaisesRegex(ValueError, "overlap"):
            aggregate_events(self.root, self.windows)

    def test_parser_failure_propagates(self):
        with patch("adlab_ml.events._iter_evtx_records", side_effect=ValueError("corrupt")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                aggregate_events(self.root, self.windows)

    def test_iso_windows_and_empty_input_validation(self):
        iso = pd.DataFrame([{
            "experiment_id": "B01", "window_index": 0,
            "window_start": "1970-01-01T00:00:00Z",
            "window_end": "1970-01-01T00:00:10Z",
        }])
        with patch("adlab_ml.events._iter_evtx_records", return_value=iter(())):
            features, _ = aggregate_events(self.root, iso)
        self.assertEqual(features[list(EVENT_FEATURES)].to_numpy().sum(), 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            aggregate_events(self.root, iso.iloc[:0])


if __name__ == "__main__":
    unittest.main()
