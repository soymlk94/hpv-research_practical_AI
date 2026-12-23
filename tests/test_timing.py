"""Check enrollment invariants and the matched-coefficient control."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from hpvstudy.inference import RESULTS
from hpvstudy.timing import MASS_PER_YEAR, enroll
from hpvstudy.timing_report import get_curves


class TimingTests(unittest.TestCase):
    """Validate the timing comparison separately from the surrogate."""

    def test_transfer(self) -> None:
        """Ensure no person moves between age or severity cells."""
        model = SimpleNamespace(age=np.arange(30) + 0.5, da=1, dx=0.5)
        state = np.zeros((6, 30, 2))
        state[-1] = 0.03
        original = state.sum(axis=0)
        enroll(state, model, "early_one")
        np.testing.assert_allclose(state.sum(axis=0), original)
        self.assertAlmostEqual(state[0, 9:12].sum() * model.dx, MASS_PER_YEAR)
        self.assertEqual(state[0, 12:].sum() + state[0, :9].sum(), 0)

    def test_archive(self) -> None:
        """Check all annual trajectories and cumulative enrollment."""
        data = pd.read_csv(RESULTS / "timing.csv")
        self.assertEqual(len(data), 400)
        self.assertLess(data.mass_error.max(), 1e-9)
        self.assertTrue((data.groupby(["mode", "arm"]).cumulative_onset.diff().dropna() >= 0).all())
        treated = data.loc[data.arm != "no_new"]
        np.testing.assert_allclose(treated.enrolled, treated.year * MASS_PER_YEAR)

    def test_equal_dynamics(self) -> None:
        """When the early groups behave identically, their total outcomes must coincide."""
        curves = get_curves("matched")
        np.testing.assert_allclose(curves.early_one, curves.early_two, atol=1e-11, rtol=0)
