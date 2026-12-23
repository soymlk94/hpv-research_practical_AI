"""Prevent stale or inconsistent results from passing the report audit."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hpvstudy.data import load_endpoints
from hpvstudy.inference import RESULTS, ROOT
from hpvstudy.timing_report import get_curves
from verify_project import extract_cells, run_check


class AuditTests(unittest.TestCase):
    """Recalculate key claims and challenge the validation logic."""

    def test_source_cells(self) -> None:
        """Ensure all report code can also be parsed as a module for mypy."""
        source = extract_cells()
        self.assertIn("report.show_replication()", source)
        compile(source, "report_cells.py", "exec")

    def test_skipped_failure(self) -> None:
        """A missing Python runtime check cannot earn a passing run."""
        with patch("verify_project.subprocess.run") as runner:
            runner.return_value.returncode = 0
            runner.return_value.stdout = "Ran 10 tests\nOK (skipped=1)"
            self.assertFalse(run_check(["unittest"])[0])

    def test_broken_archives(self) -> None:
        """Reject nonfinite labels, duplicate time points and partition contamination."""
        annual = pd.read_csv(ROOT / "data/annual.csv")
        for column, value in [("cancer", np.nan), ("year", 1), ("split", "test")]:
            invalid = annual.copy()
            invalid.loc[0, column] = value
            with (
                patch("hpvstudy.data.pd.read_csv", return_value=invalid),
                self.assertRaises(ValueError),
            ):
                load_endpoints()

    def test_reported_metrics(self) -> None:
        """Recompute every held-out error from saved observations."""
        rows = pd.read_csv(RESULTS / "predictions.csv")
        for metric in pd.read_csv(RESULTS / "metrics.csv").itertuples():
            group = rows.loc[rows.split == metric.split]
            errors = group[metric.method].to_numpy() - group.cancer.to_numpy()
            self.assertAlmostEqual(np.mean(abs(errors)), metric.mae)
            self.assertAlmostEqual(np.mean(errors**2), metric.mse)
            self.assertAlmostEqual(max(abs(errors)), metric.worst)

    def test_followup_ordering(self) -> None:
        """Check the reported late sign changes using the annual solver outputs."""
        matched = get_curves("matched")
        for pathway, crossing in [("teen_two", 34), ("adult_two", 16)]:
            difference = matched.early_one - matched[pathway]
            self.assertLess(difference.loc[crossing - 1], 0)
            self.assertGreater(difference.loc[crossing], 0)
            self.assertTrue((difference.loc[crossing:] > 0).all())
