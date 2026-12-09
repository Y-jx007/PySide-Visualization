# -*- coding: utf-8 -*-
"""SFG validation: analytic uniform solution, Manley-Rowe, linear limit."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.coupled import sfg_system  # noqa: E402


def analytic_uniform(kappa, amplitude, length):
    s = kappa * amplitude * length
    return (amplitude / np.cosh(s),
            amplitude / np.cosh(s),
            1j * amplitude * np.tanh(s))


class TestSFGAnalytic(unittest.TestCase):
    def run_case(self, kappa, amplitude, length, dz=0.002):
        sim = sfg_system(n=8, extent=8.0, kappa=kappa, detune=0.0, dz=dz,
                         coef1=0.0, coef2=0.0, coef3=0.0,
                         amplitude1=amplitude, amplitude2=amplitude)
        sim.step(int(round(length / dz)))
        return sim

    def test_uniform_sum_frequency_matches_sech_tanh(self):
        for kappa, amplitude, length in ((1.0, 0.7, 2.0),
                                         (0.6, 1.1, 3.0),
                                         (1.5, 0.4, 1.0)):
            sim = self.run_case(kappa, amplitude, length)
            expected = analytic_uniform(kappa, amplitude, length)
            for index, target in enumerate(expected):
                self.assertLess(
                    float(np.max(np.abs(sim.to_numpy(index) - target))), 1e-12)

    def test_conversion_efficiency_is_tanh_squared(self):
        kappa, amplitude, length = 1.0, 0.7, 2.0
        sim = self.run_case(kappa, amplitude, length)
        p1 = float(np.sum(np.abs(sim.to_numpy(0)) ** 2))
        p3 = float(np.sum(np.abs(sim.to_numpy(2)) ** 2))
        eta = p3 / (p1 + p3)
        self.assertLess(abs(eta - np.tanh(kappa * amplitude * length) ** 2),
                        1e-12)

    def test_rk4_error_falls_by_sixteen(self):
        errors = []
        for dz in (0.02, 0.01, 0.005):
            sim = self.run_case(1.0, 0.7, 2.0, dz=dz)
            expected = analytic_uniform(1.0, 0.7, 2.0)
            errors.append(max(float(np.max(np.abs(sim.to_numpy(i) - target)))
                              for i, target in enumerate(expected)))
        self.assertGreater(errors[0] / errors[1], 8.0)
        self.assertGreater(errors[1] / errors[2], 8.0)


class TestSFGConservation(unittest.TestCase):
    def test_manley_rowe_and_energy_are_conserved(self):
        sim = sfg_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True, amplitude1=0.8,
                         amplitude2=0.6)
        q1 = sim.total((1.0, 0.0, 1.0))
        q2 = sim.total((0.0, 1.0, 1.0))
        energy = sim.total((1.0, 1.0, 2.0))
        sim.step(100)
        self.assertLess(abs(sim.total((1.0, 0.0, 1.0)) - q1) / q1, 1e-9)
        self.assertLess(abs(sim.total((0.0, 1.0, 1.0)) - q2) / q2, 1e-9)
        self.assertLess(abs(sim.total((1.0, 1.0, 2.0)) - energy) / energy,
                        1e-9)

    def test_zero_coupling_is_linear_diffraction(self):
        sim = sfg_system(n=64, extent=16.0, kappa=0.0, detune=0.0, dz=0.005,
                         width=2.0, gaussian=True, amplitude1=0.8,
                         amplitude2=0.6)
        initial1 = sim.to_numpy(0).copy()
        initial2 = sim.to_numpy(1).copy()
        k2 = sim.fields[0].k2
        sim.step(100)                       # z = 0.5
        exact1 = np.fft.ifft2(np.fft.fft2(initial1) * np.exp(-0.5j * k2 * 0.5))
        exact2 = np.fft.ifft2(np.fft.fft2(initial2) * np.exp(-0.5j * k2 * 0.5))
        self.assertLess(float(np.max(np.abs(sim.to_numpy(0) - exact1))), 1e-12)
        self.assertLess(float(np.max(np.abs(sim.to_numpy(1) - exact2))), 1e-12)
        self.assertEqual(float(np.max(np.abs(sim.to_numpy(2)))), 0.0)


class TestSFGBackend(unittest.TestCase):
    def test_numpy_and_torch_match_three_fields(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        cpu = sfg_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True, amplitude1=0.8,
                         amplitude2=0.6)
        gpu = sfg_system(n=64, extent=16.0, kappa=1.0, detune=2.0, dz=0.005,
                         width=2.0, gaussian=True, amplitude1=0.8,
                         amplitude2=0.6)
        gpu.enable_torch(device="cpu")
        gpu.warm_torch()
        cpu.step(50)
        gpu.step(50)
        for index in range(3):
            diff = float(np.max(np.abs(gpu.to_numpy(index) - cpu.to_numpy(index))))
            self.assertLess(diff, 1e-11)
