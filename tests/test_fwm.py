# -*- coding: utf-8 -*-
"""Degenerate FWM validation: undepleted pump, Manley-Rowe, linear limit."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.coupled import (  # noqa: E402
    NumericalDivergence, fwm_system,
)


class TestFWMAnalytic(unittest.TestCase):
    def test_undepleted_pump_gives_cosh_sinh(self):
        kappa, pump, signal, length = 1.0, 0.9, 0.02, 1.0
        sim = fwm_system(n=8, extent=8.0, kappa=kappa, detune=0.0, dz=0.002,
                         coef1=0.0, coef2=0.0, coef3=0.0,
                         amplitude_pump=pump, amplitude_signal=signal)
        sim.step(int(round(length / 0.002)))
        g = kappa * pump ** 2
        expected_s = signal * np.cosh(g * length)
        expected_i = 1j * signal * np.sinh(g * length)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(1) - expected_s))),
                        2e-3)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(2) - expected_i))),
                        2e-3)

    def test_spm_only_gives_the_expected_nonlinear_phase(self):
        pump, gamma = 0.9, 1.0
        sim = fwm_system(n=8, extent=8.0, kappa=0.0, gamma=gamma,
                         detune=0.0, dz=0.002,
                         coef1=0.0, coef2=0.0, coef3=0.0,
                         amplitude_pump=pump, amplitude_signal=0.0)
        sim.step(500)                       # z = 1
        expected = pump * np.exp(1j * gamma * pump ** 2)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(0) - expected))),
                        1e-10)
        self.assertEqual(float(np.max(np.abs(sim.to_numpy(1)))), 0.0)
        self.assertEqual(float(np.max(np.abs(sim.to_numpy(2)))), 0.0)

    def test_xpm_phase_of_signal(self):
        pump, signal, gamma = 0.9, 0.002, 1.0
        sim = fwm_system(n=8, extent=8.0, kappa=0.0, gamma=gamma,
                         detune=0.0, dz=0.002,
                         coef1=0.0, coef2=0.0, coef3=0.0,
                         amplitude_pump=pump, amplitude_signal=signal)
        sim.step(500)                       # z = 1
        theta = gamma * pump ** 2
        self.assertLess(
            float(np.max(np.abs(sim.to_numpy(0)
                                - pump * np.exp(1j * theta)))), 2e-5)
        self.assertLess(
            float(np.max(np.abs(sim.to_numpy(1)
                                - signal * np.exp(2j * theta)))), 2e-5)
        self.assertEqual(float(np.max(np.abs(sim.to_numpy(2)))), 0.0)

    def test_full_model_still_conserves_manley_rowe(self):
        sim = fwm_system(n=64, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=2.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        q_p2s = sim.total((1.0, 2.0, 0.0))
        q_si = sim.total((0.0, 1.0, -1.0))
        sim.step(100)
        self.assertLess(abs(sim.total((1.0, 2.0, 0.0)) - q_p2s) / q_p2s,
                        1e-9)
        self.assertLess(abs(sim.total((0.0, 1.0, -1.0)) - q_si) / abs(q_si),
                        1e-9)

    def test_saturation_suppresses_the_collapse_and_keeps_mr(self):
        sim = fwm_system(n=128, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=0.0, dz=0.01,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.85, amplitude_signal=0.09,
                         saturation=2.0)
        q_p2s = sim.total((1.0, 2.0, 0.0))
        q_si = sim.total((0.0, 1.0, -1.0))
        sim.step(200)
        self.assertTrue(np.isfinite(sim.to_numpy(0)).all())
        self.assertLess(abs(sim.total((1.0, 2.0, 0.0)) - q_p2s) / q_p2s,
                        1e-6)
        self.assertLess(abs(sim.total((0.0, 1.0, -1.0)) - q_si) / abs(q_si),
                        1e-6)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(0)))), 20.0)

    def test_gamma_dispersion_keeps_manley_rowe(self):
        sim = fwm_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05,
                         gamma_p=0.5, gamma_s=1.0, gamma_i=1.5)
        q_p2s = sim.total((1.0, 2.0, 0.0))
        q_si = sim.total((0.0, 1.0, -1.0))
        sim.step(100)
        self.assertLess(abs(sim.total((1.0, 2.0, 0.0)) - q_p2s) / q_p2s,
                        1e-9)
        self.assertLess(abs(sim.total((0.0, 1.0, -1.0)) - q_si) / abs(q_si),
                        1e-9)

    def test_rk4_error_falls_with_dz(self):
        def run(dz):
            sim = fwm_system(n=8, extent=8.0, kappa=1.0, detune=0.0, dz=dz,
                             coef1=0.0, coef2=0.0, coef3=0.0,
                             amplitude_pump=0.9, amplitude_signal=0.02)
            sim.step(int(round(1.0 / dz)))
            return sim

        ref = run(0.0005)
        errors = []
        for dz in (0.02, 0.01, 0.005):
            sim = run(dz)
            errors.append(max(
                float(np.max(np.abs(sim.to_numpy(0) - ref.to_numpy(0)))),
                float(np.max(np.abs(sim.to_numpy(1) - ref.to_numpy(1)))),
                float(np.max(np.abs(sim.to_numpy(2) - ref.to_numpy(2)))),
            ))
        self.assertGreater(errors[0] / errors[1], 8.0)
        self.assertGreater(errors[1] / errors[2], 8.0)


class TestFWMConservation(unittest.TestCase):
    def test_manley_rowe_and_energy_are_conserved(self):
        sim = fwm_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        q_p2s = sim.total((1.0, 2.0, 0.0))
        q_si = sim.total((0.0, 1.0, -1.0))
        photons = sim.total((1.0, 1.0, 1.0))
        energy = sim.total((1.0, 0.8, 1.2))
        sim.step(100)
        self.assertLess(abs(sim.total((1.0, 2.0, 0.0)) - q_p2s) / q_p2s,
                        1e-9)
        self.assertLess(abs(sim.total((0.0, 1.0, -1.0)) - q_si) / abs(q_si),
                        1e-9)
        self.assertLess(abs(sim.total((1.0, 1.0, 1.0)) - photons) / photons,
                        1e-9)
        self.assertLess(abs(sim.total((1.0, 0.8, 1.2)) - energy) / energy,
                        1e-9)

    def test_zero_coupling_is_linear_and_idler_stays_zero(self):
        sim = fwm_system(n=64, extent=16.0, kappa=0.0, detune=0.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        initial_p = sim.to_numpy(0).copy()
        initial_s = sim.to_numpy(1).copy()
        k2 = sim.fields[0].k2
        sim.step(100)                       # z = 0.5
        exact_p = np.fft.ifft2(np.fft.fft2(initial_p) * np.exp(-0.5j * k2 * 0.5))
        exact_s = np.fft.ifft2(np.fft.fft2(initial_s) * np.exp(-0.5j * k2 * 0.5))
        self.assertLess(float(np.max(np.abs(sim.to_numpy(0) - exact_p))), 1e-12)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(1) - exact_s))), 1e-12)
        self.assertEqual(float(np.max(np.abs(sim.to_numpy(2)))), 0.0)


class TestFWMAdaptiveStep(unittest.TestCase):
    def test_phase_limit_advances_one_full_dz(self):
        sim = fwm_system(n=32, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=0.0, dz=0.01,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.85, amplitude_signal=0.09)
        z0, steps0 = sim.z, sim.steps
        sim.step(1, phase_limit=0.02)
        self.assertAlmostEqual(sim.z - z0, sim.dz, places=12)
        self.assertGreater(sim.steps - steps0, 1)

    def test_failed_tick_rolls_back_the_whole_call(self):
        sim = fwm_system(n=32, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=0.0, dz=0.01,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.85, amplitude_signal=0.09)
        sim.max_abs = 0.5
        z0, steps0 = sim.z, sim.steps
        with self.assertRaises(NumericalDivergence):
            sim.step(3, phase_limit=0.02)
        self.assertEqual(sim.z, z0)
        self.assertEqual(sim.steps, steps0)
        self.assertTrue(np.isfinite(sim.to_numpy(0)).all())

    def test_phase_limited_substeps_keep_manley_rowe(self):
        sim = fwm_system(n=64, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=2.0, dz=0.01,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        q_p2s = sim.total((1.0, 2.0, 0.0))
        q_si = sim.total((0.0, 1.0, -1.0))
        sim.step(100, phase_limit=0.02)
        self.assertLess(abs(sim.total((1.0, 2.0, 0.0)) - q_p2s) / q_p2s,
                        1e-6)
        self.assertLess(abs(sim.total((0.0, 1.0, -1.0)) - q_si) / abs(q_si),
                        1e-6)


class TestFWMFullStrang(unittest.TestCase):
    def test_full_solver_is_second_order(self):
        def run(dz):
            sim = fwm_system(n=32, extent=16.0, kappa=1.0, gamma=0.5,
                             detune=2.0, dz=dz, width=2.0, gaussian=True,
                             amplitude_pump=0.85, amplitude_signal=0.09)
            sim.step(int(round(1.0 / dz)))
            return sim

        ref = run(0.00125)
        errors = []
        for dz in (0.02, 0.01, 0.005):
            sim = run(dz)
            errors.append(max(
                float(np.max(np.abs(sim.to_numpy(i) - ref.to_numpy(i))))
                for i in range(3)
            ))
        self.assertGreater(errors[0] / errors[1], 3.0)
        self.assertGreater(errors[1] / errors[2], 3.0)


class TestFWMRunawayGuard(unittest.TestCase):
    def test_runaway_field_raises_instead_of_overflowing(self):
        sim = fwm_system(n=32, extent=16.0, kappa=1.0, gamma=1.0,
                         detune=0.0, dz=0.01,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.85, amplitude_signal=0.07)
        sim.max_abs = 2.0
        with self.assertRaises(NumericalDivergence):
            sim.step(300)
        self.assertTrue(sim.diverged)
        # The failing step is rolled back, leaving finite fields.
        self.assertTrue(np.isfinite(sim.to_numpy(0)).all())
        self.assertLess(sim.steps, 300)


class TestFWMBackend(unittest.TestCase):
    def test_numpy_and_torch_match_three_fields(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        cpu = fwm_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        gpu = fwm_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True,
                         amplitude_pump=0.9, amplitude_signal=0.05)
        gpu.enable_torch(device="cpu")
        gpu.warm_torch()
        cpu.step(50)
        gpu.step(50)
        for index in range(3):
            diff = float(np.max(np.abs(gpu.to_numpy(index) - cpu.to_numpy(index))))
            self.assertLess(diff, 1e-11)
