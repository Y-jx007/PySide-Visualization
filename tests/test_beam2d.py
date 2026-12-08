# -*- coding: utf-8 -*-
"""Cascaded chi-2: the sign of the mismatch decides focusing or defocusing."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.beam2d import CascadedBeam  # noqa: E402


def run(detune, kappa=1.0, steps=None):
    beam = CascadedBeam(detune=detune, kappa=kappa)
    beam.reset()
    beam.step(beam.steps if steps is None else steps)
    return beam


class TestCascadedLens(unittest.TestCase):
    def test_mismatch_sign_changes_the_picture(self):
        """abs(detune) used to make +dk and -dk the same image."""
        plus = run(40.0).phase_map()[-1]
        minus = run(-40.0).phase_map()[-1]
        self.assertGreater(float(np.max(np.abs(plus - minus))), 0.02)

    def test_nonlinear_phase_flips_sign_with_the_mismatch(self):
        """One step, subtract the kappa=0 diffraction: phi_nl = -kappa^2 I dz / dk."""
        def phase(detune, kappa):
            beam = CascadedBeam(detune=detune, kappa=kappa)
            beam.reset()
            beam.step(1)
            return np.angle(beam.field)

        base = phase(40.0, 0.0)
        plus = np.angle(np.exp(1j * (phase(40.0, 1.0) - base)))
        minus = np.angle(np.exp(1j * (phase(-40.0, 1.0) - base)))
        centre = plus.size // 2
        self.assertLess(float(plus[centre]), -1e-5)
        self.assertGreater(float(minus[centre]), 1e-5)


if __name__ == "__main__":
    unittest.main()
