# -*- coding: utf-8 -*-
"""Sum-frequency generation: Manley-Rowe invariants and phase matching."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.mixing import (  # noqa: E402
    PulseSHG,
    SFGMap,
    cascaded_phase_shift,
    fwm_conjugate,
    propagate_fwm,
    propagate_sfg,
)


class TestSumFrequency(unittest.TestCase):
    def run_case(self, detune, kappa=1.0, length=2.0, samples=400):
        a1, a2, a3, history = propagate_sfg(
            np.array([float(detune)]), length=length, samples=samples, kappa=kappa
        )
        return (float(np.abs(a1[0]) ** 2), float(np.abs(a2[0]) ** 2),
                float(np.abs(a3[0]) ** 2), history)

    def test_photon_flux_invariants(self):
        for detune in (0.0, 7.0):
            n1, n2, n3, _ = self.run_case(detune)
            self.assertAlmostEqual(n1 + n3, 1.0, places=9)
            self.assertAlmostEqual(n2 + n3, 0.36, places=9)

    def test_phase_matching_converts_more(self):
        _, _, matched, _ = self.run_case(0.0)
        _, _, mismatched, _ = self.run_case(7.0)
        self.assertGreater(matched, mismatched)

    def test_conversion_is_bounded_by_the_weaker_pump(self):
        _, _, _, history = self.run_case(0.0, length=4.0, samples=600)
        peak = float(np.max(history[:, 0]))
        self.assertGreater(peak, 0.3)
        self.assertLessEqual(peak, 0.36 + 1e-6)

    def test_zero_coupling_does_nothing(self):
        _, _, n3, _ = self.run_case(0.0, kappa=0.0)
        self.assertEqual(n3, 0.0)




class TestFourWaveMixing(unittest.TestCase):
    def gain(self, detune, pump=0.6, kappa=1.0, length=2.0):
        """Conjugate amplitude |A4(L)|/|A3(0)| (can exceed 1 with gain)."""
        return float(fwm_conjugate(np.array([float(detune)]), pump=pump,
                                   kappa=kappa, length=length)[0])

    def test_phase_matched_conjugate_is_converted(self):
        self.assertGreater(self.gain(0.0), 0.5)

    def test_probe_minus_conjugate_is_the_conserved_quantity(self):
        """|A3|^2 - |A4|^2 is constant; the pump makes the sum grow."""
        a3, a4, _ = propagate_fwm(np.array([0.0]), length=2.0, samples=2000,
                                  kappa=1.0, pump=0.6, seed=1e-6)
        n3 = float(np.abs(a3[0]) ** 2)
        n4 = float(np.abs(a4[0]) ** 2)
        self.assertAlmostEqual((n3 - n4) / 1e-12, 1.0, places=6)
        self.assertGreater((n3 + n4) / 1e-12, 1.1)

    def test_mismatch_suppresses_the_conversion(self):
        self.assertGreater(self.gain(0.0), 10.0 * self.gain(30.0))

    def test_conversion_grows_with_the_pump(self):
        self.assertGreater(self.gain(0.0, pump=0.6), self.gain(0.0, pump=0.2))

    def test_no_pump_no_conversion(self):
        self.assertAlmostEqual(self.gain(0.0, pump=0.0), 0.0, places=9)

    def test_conversion_is_seed_independent(self):
        """The old result divided by a 1e-3-seeded A4 and grew like 1/seed."""
        a = float(fwm_conjugate(np.array([0.0]), seed=1e-6)[0])
        b = float(fwm_conjugate(np.array([0.0]), seed=1e-3)[0])
        self.assertAlmostEqual(a, b, places=9)



class TestPulseSHG(unittest.TestCase):
    def run_case(self, walk, steps=120):
        pulse = PulseSHG(walk=walk)
        pulse.step(steps)
        return pulse.efficiency(), pulse.shift()

    def test_matched_pulse_converts(self):
        efficiency, _ = self.run_case(0.0)
        self.assertGreater(efficiency, 0.1)

    def test_no_walk_means_no_time_shift(self):
        _, shift = self.run_case(0.0)
        self.assertAlmostEqual(shift, 0.0, places=6)

    def test_walk_off_delays_the_harmonic(self):
        _, shift = self.run_case(0.4)
        self.assertLess(shift, -0.05)

    def test_walk_off_costs_efficiency(self):
        matched, _ = self.run_case(0.0)
        walked, _ = self.run_case(0.8)
        self.assertLess(walked, matched)

    def test_manley_rowe_energy_is_conserved(self):
        pulse = PulseSHG(points=128, length=1.0, steps=100,
                         kappa=1.0, walk=0.2)
        before = (float(np.sum(np.abs(pulse.a1) ** 2))
                  + 2.0 * float(np.sum(np.abs(pulse.a2) ** 2)))
        pulse.step(100)
        after = (float(np.sum(np.abs(pulse.a1) ** 2))
                 + 2.0 * float(np.sum(np.abs(pulse.a2) ** 2)))
        self.assertLess(abs(after - before) / before, 1e-9)

    def test_kerr_spm_is_optional_and_conservative(self):
        plain = PulseSHG(points=128, length=1.0, steps=100, walk=0.2)
        plain.step(100)
        kerr = PulseSHG(points=128, length=1.0, steps=100, walk=0.2,
                        gamma=0.5)
        before = (float(np.sum(np.abs(kerr.a1) ** 2))
                  + 2.0 * float(np.sum(np.abs(kerr.a2) ** 2)))
        kerr.step(100)
        after = (float(np.sum(np.abs(kerr.a1) ** 2))
                 + 2.0 * float(np.sum(np.abs(kerr.a2) ** 2)))
        self.assertLess(abs(after - before) / before, 1e-9)
        self.assertGreater(float(np.max(np.abs(kerr.a1 - plain.a1))), 1e-4)

    def test_efficiency_is_an_energy_fraction(self):
        """L=3 + depleted pump used to print 265% because of the old ratio."""
        pulse = PulseSHG(points=256, length=3.0, steps=120, kappa=1.0)
        pulse.reset()
        pulse.step(120)
        converted = 2.0 * float(np.sum(np.abs(pulse.a2) ** 2))
        self.assertLessEqual(pulse.efficiency(), 1.0)
        self.assertGreater(pulse.efficiency(), 0.5)
        self.assertAlmostEqual(pulse.efficiency(), converted / pulse.energy0,
                               places=12)


class TestFwmMap(unittest.TestCase):
    def test_map_reports_a_conjugate_ratio(self):
        model = SFGMap(branch="四波混频")
        peak = model.peak()
        self.assertGreater(peak, 0.1)
        self.assertTrue(np.isfinite(peak))



class TestCascadedChi2(unittest.TestCase):
    def shift(self, detune):
        phase, _ = cascaded_phase_shift(detune=detune)
        return abs(phase)

    def test_badly_matched_chi2_leaves_a_kerr_phase(self):
        self.assertGreater(self.shift(20.0), 1e-3)

    def test_phase_falls_off_like_one_over_dk(self):
        self.assertAlmostEqual(self.shift(20.0) / self.shift(80.0), 4.0, delta=0.35)

    def test_coefficient_is_kappa_squared_over_two_dk(self):
        """The UI used to claim kappa^2/dk; the coupled equations give kappa^2/(2 dk)."""
        kappa, detune, length = 1.0, 40.0, 2.0
        phase, _ = cascaded_phase_shift(kappa=kappa, detune=detune, length=length,
                                        pump=1.0)
        expected = -kappa ** 2 * length / (2.0 * detune)
        self.assertAlmostEqual(phase / expected, 1.0, delta=0.02)

    def test_no_coupling_no_phase(self):
        phase, _ = cascaded_phase_shift(detune=40.0, kappa=0.0)
        self.assertAlmostEqual(phase, 0.0, places=12)

if __name__ == "__main__":
    unittest.main()
