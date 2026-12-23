"""Regression tests for the simulation design, decisions and deployment boundary."""

import json
import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from hpvstudy.data import FIELDS, compare_extremes, label_contrast, load_endpoints
from hpvstudy.inference import RESULTS, build_features, check_output, normalize_inputs, predict


class StudyTests(unittest.TestCase):
    """Protect the train/test separation and physical interpretation."""

    def test_partitions(self) -> None:
        """Keep every allocation for a clearance setting in one partition."""
        data = load_endpoints()
        self.assertEqual(data.groupby("split").size().to_dict(), {"train": 40, "validation": 10, "test": 15})
        self.assertEqual(data.groupby("gap_per_year").split.nunique().max(), 1)

    def test_baseline(self) -> None:
        """Reproduce the original annual solver checkpoint."""
        data = load_endpoints()
        row = data.loc[(data.gap_per_year == 0.05) & (data.rate_per_year == 0.05)]
        self.assertAlmostEqual(row.cancer.item(), 0.392335238, places=7)

    def test_domains(self) -> None:
        """Reject drift, corrupted values and malformed arrays."""
        for values in ([[0.06, 0.05]], [[0, 0.09]], [[np.nan, 0.02]], [[0]], []):
            with self.assertRaises(ValueError):
                normalize_inputs(np.array(values))
        for value in [np.inf, -0.01, 1.5]:
            with self.assertRaises(ValueError):
                check_output(np.array([value]))

    def test_ties(self) -> None:
        """Keep a near tie distinct from a sign reversal."""
        self.assertEqual(
            [label_contrast(value) for value in (-0.002, 0.001, 0.002)], ["lower", "close", "higher"]
        )

    def test_contrast(self) -> None:
        """A positive contrast means more cumulative onset in the high-rate run."""
        table = pd.DataFrame({"gap_per_year": [0, 0], "rate_per_year": [0.08, 0.02], "cancer": [0.4, 0.39]})
        self.assertAlmostEqual(compare_extremes(table, "cancer").delta.item(), 0.01)

    def test_frozen_outputs(self) -> None:
        """Check all predictions against the frozen coefficients."""
        data = pd.read_csv(RESULTS / "predictions.csv")
        fit = json.loads((RESULTS / "fit.json").read_text())
        features = build_features(data[FIELDS].to_numpy(), fit["degree"])
        np.testing.assert_allclose(
            features @ fit["coefficients"] + fit["intercept"], data.surface, atol=1e-12
        )

    @unittest.skipUnless(find_spec("onnxruntime"), "Requires Python ONNX Runtime")
    def test_portable_model(self) -> None:
        """Compare ONNX predictions against the archived reference."""
        data = pd.read_csv(RESULTS / "predictions.csv")
        np.testing.assert_allclose(predict(data[FIELDS].to_numpy()), data.surface, rtol=0, atol=1e-6)
