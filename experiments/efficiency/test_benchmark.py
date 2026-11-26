"""CPU checks for immutable outputs, common cohort, and reporting."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmark as bench


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def rows(self):
        return [dict(dataset="voc21", dataset_index=i, task_id=f"voc21_{i:06d}",
                     rgb_path=str(self.root / f"{i}.png"), image_hw=[20 + i, 40],
                     image_sha256="a" * 64) for i in range(3)]

    def test_manifest_scope_and_duplicate(self):
        rows = self.rows()
        path = self.root / "registration.json"
        with patch.object(bench, "COUNTS", dict(voc21=3)):
            bench.publish(path, dict(scope_id="full8", datasets=dict(voc21=dict(rows=rows[::-1]))))
            self.assertEqual(bench.read_roster(path)["voc21"], rows)
            path.unlink()
            bench.publish(path, dict(scope_id="full8", datasets=dict(voc21=dict(rows=[rows[0]] * 3))))
            with self.assertRaisesRegex(ValueError, "INVALID_RGB_ROSTER_ROW"):
                bench.read_roster(path)

    def test_scope_selection_and_frozen_input(self):
        rows = self.rows()
        self.assertEqual(bench.select_rows(rows, "smoke", 1), [rows[0], rows[-1]])
        self.assertEqual(bench.select_rows(rows, "full8", 1), rows)
        path = Path(rows[0]["rgb_path"])
        path.write_bytes(b"unaltered")
        rows[0]["image_sha256"] = bench.sha(path)
        bench.verify_rgb(rows[0])
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "INPUT_RGB_SHA_MISMATCH"):
            bench.verify_rgb(rows[0])

    def test_receipt_append_only_and_identity(self):
        row = self.rows()[0]
        path = self.root / "receipts" / f"{row['task_id']}.json"
        data = dict(task_id=row["task_id"], job_id="same", rgb_sha256=row["image_sha256"],
                    seconds=1, start_allocated=1, peak_allocated=2, peak_reserved=3,
                    prediction_sha256="b" * 64, attempt="abc")
        self.assertIsNone(bench.read_receipt(self.root, row, "same"))
        bench.publish(path, data)
        self.assertEqual(bench.read_receipt(self.root, row, "same"), data)
        with self.assertRaises(FileExistsError):
            bench.publish(path, {})
        with self.assertRaisesRegex(ValueError, "RECEIPT_INVALID"):
            bench.read_receipt(self.root, row, "different")
        self.assertEqual(bench.load(path), data)

    def test_report_uses_only_completed_methods(self):
        out = self.root / "full8"
        rows = self.rows()
        session = {"scope": "full8"}
        bench.bind(out / "session.json", session)
        bench.bind(out / "rgb_roster.json", dict(voc21=rows))
        with patch.object(bench, "COUNTS", dict(voc21=3)):
            for method in ("cass", "sam3"):
                folder = out / method / "voc21"
                job = dict(method=method, dataset="voc21", roster_id=bench.digest(rows), scope="full8",
                           session_id=bench.digest(session), warmup=1)
                bench.publish(folder / "job.json", job)
                bench.publish(folder / "attempts/abc.json", dict(job_id=bench.digest(job), torch="mock",
                    cuda="mock", init_seconds=0.1, gpu=dict(uuid="gpu", driver="mock", model="mock")))
                bench.publish(folder / "attempts/abc_warmup.json", dict(seconds=0.2, images=1))
                for j, row in enumerate(rows if method == "cass" else rows[:1], 1):
                    bench.publish(folder / "receipts" / f"{row['task_id']}.json", dict(
                        task_id=row["task_id"], job_id=bench.digest(job), rgb_sha256=row["image_sha256"],
                        seconds=j, start_allocated=1, peak_allocated=2, peak_reserved=3,
                        prediction_sha256="b" * 64, attempt="abc"))
            bench.collect(out, True)
        with (out / "evaluation/efficiency_full8.csv").open() as stream:
            result, = csv.DictReader(stream)
        self.assertEqual(result["method"], "cass")
        self.assertEqual(float(result["mean_s"]), 2)
        self.assertEqual(float(result["fps"]), 0.5)
        self.assertEqual(float(result["p95_s"]), 2.9)


if __name__ == "__main__":
    unittest.main()
