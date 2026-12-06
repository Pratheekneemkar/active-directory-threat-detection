import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from adlab_ml.dataset import PACKET_COLUMNS, prepare_dataset, read_packet_csv, window_packets


def packet_frame(times):
    rows = []
    for i, timestamp in enumerate(times, 1):
        row = dict.fromkeys(PACKET_COLUMNS, "")
        row.update({"frame.number": i, "frame.time_epoch": timestamp, "frame.len": 100,
                    "ip.src": "10.0.0.1", "ip.dst": "10.0.0.2", "ip.proto": "6",
                    "tcp.srcport": "50000", "tcp.dstport": "389", "tcp.flags": "0x0002"})
        rows.append(row)
    return pd.DataFrame(rows)


RUN = {"experiment_id": "B01", "session_id": "B01", "label": 0, "attack_type": "BENIGN"}


class DatasetTests(unittest.TestCase):
    def test_encodings_and_invalid_required_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.csv"
            source = packet_frame([1, 2])
            for encoding in ("utf-16", "utf-8-sig"):
                source.to_csv(path, index=False, encoding=encoding)
                self.assertEqual(len(read_packet_csv(path)), 2)
            source.loc[0, "frame.len"] = -1
            source.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "invalid frame.len"):
                read_packet_csv(path)

    def test_half_open_empty_windows_and_management(self):
        source = packet_frame([0, 5, 10, 50.1])
        source.loc[1, "tcp.dstport"] = "3389"
        windows, audit = window_packets(source, RUN, 5)
        self.assertEqual(len(windows), 10)
        self.assertEqual(windows.loc[0, "f_packet_count"], 1)
        self.assertEqual(windows.loc[1, "f_packet_count"], 0)
        self.assertEqual(windows.loc[2, "f_packet_count"], 1)
        self.assertEqual(audit["management_packets_excluded"], 1)
        self.assertEqual(audit["packets_in_discarded_partial_window"], 1)
        self.assertEqual(windows.loc[0, "f_tcp_syn_without_ack_count"], 1)
        self.assertLessEqual(windows["window_end"].max(), source["frame.time_epoch"].max())

    def test_identifiers_do_not_become_features(self):
        source = packet_frame([0, 1, 50.1])
        original, _ = window_packets(source, RUN)
        source["ip.src"] = "192.0.2.10"
        source["ip.dst"] = "192.0.2.20"
        source["tcp.srcport"] = "60000"
        source["frame.number"] += 1000
        modified, _ = window_packets(source, RUN)
        pd.testing.assert_frame_equal(original, modified)

    def test_labels_and_manifest_paths_fail_on_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = packet_frame([0, 50.1])
            source["label"] = "1"
            source.to_csv(root / "B01.csv", index=False)
            manifest = root / "manifest.json"
            run = {**RUN, "csv": "B01.csv"}
            manifest.write_text(json.dumps({"schema_version": 1, "runs": [run]}))
            with self.assertRaisesRegex(ValueError, "conflicts"):
                prepare_dataset(root, manifest)
            source["label"] = "0"
            source["attack_type"] = "NMAP_RECON"
            source.to_csv(root / "B01.csv", index=False)
            run["pcapng"] = "missing.pcapng"
            manifest.write_text(json.dumps({"schema_version": 1, "runs": [run]}))
            with self.assertRaisesRegex(ValueError, "attack_type conflicts"):
                prepare_dataset(root, manifest)
            run["csv"] = "../outside.csv"
            manifest.write_text(json.dumps({"schema_version": 1, "runs": [run]}))
            with self.assertRaisesRegex(ValueError, "inside"):
                prepare_dataset(root, manifest)


if __name__ == "__main__":
    unittest.main()
