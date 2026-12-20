"""Regression tests for the local, shareable checkcrossversions log."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] /
                                        "tools" / "checkcrossversions"), *sys.path]):
    import checkcrossversions as checks
    import public_log as log


def report():
    return dict(timestamp="2026-01-03T11:58:20.123456+01:00", subject="PRIVATE-ID",
                ref="private/local/ref", inputs="e" * 64, commit="1" * 40,
                head="2" * 40, base="3" * 64, candidate="4" * 64, mode="working",
                status="DA RIVEDERE", checks={
                    side: dict(highpass=[0.1, 0.1], warnings=["PRIVATE WARNING"],
                               signals={s: dict(identical_array=True, sha256="f" * 64)
                                        for s in log.STAGES}) for side in log.SIDES})


class PublicLogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "unitTest" / "README.md"
        self.path.parent.mkdir()
        self.path.write_text(log.TITLE + "\n\n" + log.DIVIDER, encoding="utf-8")
        self.r = report()

    def test_append_once_without_sensitive_fields(self):
        self.assertTrue(log.append_comparison(self.root, self.r))
        self.assertFalse(log.append_comparison(self.root, self.r))
        data = self.path.read_text(encoding="utf-8")
        self.assertEqual(data.count("12/12 Match"), 1)
        self.assertIn("working / `44444444`", data)
        self.assertNotRegex(data, r"(?i)private|[a-f0-9]{20,}|DA RIVEDERE")
        self.r["timestamp"] = "2026-01-03T11:58:22+01:00"
        self.assertTrue(log.append_comparison(self.root, self.r))
        self.assertEqual(self.path.read_text(encoding="utf-8").count("12/12 Match"), 2)

    def test_report_changed_filters_and_stages(self):
        self.r["checks"]["REST"]["highpass"][1] = 0.5
        for stage in ("clean", "ica", "final"):
            self.r["checks"]["REST"]["signals"][stage]["identical_array"] = False
        row = log.comparison_row(self.r)
        self.assertIn("0.1 → 0.5/0.1/0.1", row)
        self.assertIn("1/4 (Δ clean, ica, final) | 4/4 | 4/4", row)
        self.assertIn("9/12 Different", row)

    def test_reject_incomplete_or_unexpected_fields(self):
        old = self.path.read_bytes()
        for key, value in (("commit", "private"), ("head", "path"), ("mode", "path"),
                           ("timestamp", "n/a"), ("base", "a" * 63 + "|")):
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                log.append_comparison(self.root, {**self.r, "mode": "head", key: value})
        signals = self.r["checks"]["DX"]["signals"]
        signals["raw"]["identical_array"] = "false"
        with self.assertRaises(ValueError):
            log.append_comparison(self.root, self.r)
        del signals["raw"]
        with self.assertRaises(ValueError):
            log.append_comparison(self.root, self.r)
        self.assertEqual(old, self.path.read_bytes())

    def test_refuse_conflicts_and_unrelated_files(self):
        log.append_comparison(self.root, self.r)
        self.r["mode"] = "head"
        with self.assertRaises(ValueError):
            log.append_comparison(self.root, self.r)
        self.path.write_text("unrelated", encoding="utf-8")
        with self.assertRaises(ValueError):
            log.append_comparison(self.root, self.r)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "unrelated")

    def test_manual_check_automatically_logs_completed_report(self):
        config = self.root / "cfg.json"
        config.write_text(json.dumps({"repo":str(self.root)}), encoding="utf-8")
        archive = self.root / "archive"
        archive.mkdir()
        with mock.patch.object(checks, "archive_root", return_value=archive), \
                mock.patch.object(checks, "prepare", side_effect=lambda cfg, run, *args: run.mkdir()), \
                mock.patch.object(checks.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                mock.patch.object(checks, "finish", return_value=self.r):
            checks.checkcrossversions(config)
        self.assertEqual(self.path.read_text(encoding="utf-8").count("12/12 Match"), 1)


if __name__ == "__main__":
    unittest.main()
