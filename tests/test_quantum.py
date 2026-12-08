# -*- coding: utf-8 -*-
"""Two-mode squeezing: twin beams are quieter than shot noise."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.quantum import (  # noqa: E402
    gain_to_squeezing,
    photon_difference_variance,
    shot_noise_variance,
    squeezing_db,
)


class TestTwoModeSqueezing(unittest.TestCase):
    def test_zero_gain_is_zero_squeezing(self):
        self.assertAlmostEqual(gain_to_squeezing(1.0), 0.0, places=9)
        self.assertAlmostEqual(squeezing_db(1.0), 0.0, places=9)

    def test_gain_squeezes_the_quadrature(self):
        self.assertLess(squeezing_db(4.0), -10.0)
        self.assertLess(squeezing_db(20.0), squeezing_db(4.0))

    def test_twin_beams_beat_shot_noise(self):
        difference, mean = photon_difference_variance(4.0)
        shot = shot_noise_variance(4.0)
        self.assertGreater(difference, 0.0)
        self.assertLess(difference, 0.25 * shot)


class TestNormalisation(unittest.TestCase):
    def test_vacuum_difference_variance_is_half(self):
        """Two vacuum inputs: Var(|a|^2 - |a'|^2) = 2 * (1/2)^2 = 1/2."""
        diff, mean = photon_difference_variance(1.0, runs=40000)
        self.assertAlmostEqual(diff, 0.5, delta=0.05)
        self.assertAlmostEqual(mean, 0.5, delta=0.03)

    def test_mean_is_sinh_squared_plus_half(self):
        for gain in (2.0, 4.0, 11.0):
            _, mean = photon_difference_variance(gain, runs=40000)
            expected = np.sinh(gain_to_squeezing(gain)) ** 2 + 0.5
            self.assertAlmostEqual(mean / expected, 1.0, delta=0.03)

    def test_readout_ratio_matches_squeezing_db(self):
        """The UI used to print a ratio 3 dB off from squeezing_db()."""
        for gain in (4.0, 11.0, 50.0):
            diff, _ = photon_difference_variance(gain, runs=40000)
            shot = shot_noise_variance(gain, runs=40000)
            db = 10.0 * np.log10(diff / shot)
            self.assertAlmostEqual(db, squeezing_db(gain), delta=0.3)


if __name__ == "__main__":
    unittest.main()
