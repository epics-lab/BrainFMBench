import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


VALIDATOR = Path(__file__).resolve().parents[1] / "scripts" / "validate_extract.py"


class SubjectCoverageTests(unittest.TestCase):
    def run_validator(self, csv_text):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission = root / "test-model"
            submission.mkdir()
            (submission / "model.yaml").write_text(
                "name: Test model\nauthors: [Test]\npreprocessing: raw\n"
                "embedding_dim: 1\ndatasets: [NKI]\ntasks: [age]\nweightless: true\n",
                encoding="utf-8",
            )
            (submission / "weights.txt").touch()
            (submission / "extract.py").write_text(
                "def extract(input_dir, output_csv, weights_dir):\n"
                "    with open(output_csv, 'w') as output:\n"
                f"        output.write({csv_text!r})\n",
                encoding="utf-8",
            )
            return subprocess.run(
                [sys.executable, str(VALIDATOR), str(submission)],
                capture_output=True,
                text=True,
                timeout=30,
                # Keep the validator's temporary files inside the test directory for cleanup.
                env={**os.environ, "TMPDIR": directory, "TEMP": directory, "TMP": directory},
            )

    def assert_rejected(self, data, *messages):
        result = self.run_validator("subject_id,f0\n" + data)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        for message in messages:
            self.assertIn(message, result.stdout)

    def test_rejects_csv_missing_a_test_subject(self):
        self.assert_rejected("SUB01,0.5\n", "missing subject IDs: ['SUB02']")

    def test_rejects_same_row_count_with_a_different_subject(self):
        self.assert_rejected("SUB01,0.5\nSUB03,0.6\n",
                             "missing subject IDs: ['SUB02']", "unexpected subject IDs: ['SUB03']")

    def test_rejects_duplicate_subject(self):
        for data in ("SUB01,0.5\nSUB01,0.6\n", "SUB01,0.5\nSUB02,0.6\nSUB01,0.7\n"):
            with self.subTest(data=data):
                self.assert_rejected(data, "duplicate subject IDs: ['SUB01']")

    def test_rejects_extra_subject(self):
        self.assert_rejected("SUB01,0.5\nSUB02,0.6\nSUB03,0.7\n", "unexpected subject IDs: ['SUB03']")

    def test_rejects_row_with_empty_fields(self):
        self.assert_rejected("SUB01,0.5\nSUB02,0.6\n,\n", "unexpected subject IDs: ['']")

    def test_reports_all_missing_subjects_for_blank_data(self):
        self.assert_rejected("\n", "missing subject IDs: ['SUB01', 'SUB02']")

    def test_checks_width_of_second_row(self):
        for row, width in (("SUB02", 0), ("SUB02,0.6,0.7", 2)):
            with self.subTest(row=row):
                self.assert_rejected(f"SUB01,0.5\n{row}\n", f"SUB02 has {width} feature cols, expected 1")

    def test_checks_numeric_values_in_second_row(self):
        self.assert_rejected("SUB01,0.5\nSUB02,abc\n", "SUB02 feature values are not numeric")

    def test_checks_finite_values_in_second_row(self):
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                self.assert_rejected(f"SUB01,0.5\nSUB02,{value}\n", "SUB02 feature values are not finite")

    def test_accepts_both_subjects_in_reverse_order(self):
        result = self.run_validator("subject_id,f0\nSUB02,0.5\nSUB01,0.6\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_ignores_blank_lines_in_data(self):
        result = self.run_validator("subject_id,f0\nSUB01,0.5\n\nSUB02,0.6\n\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("2 rows x 1 features", result.stdout)


if __name__ == "__main__":
    unittest.main()
