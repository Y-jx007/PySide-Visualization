# -*- coding: utf-8 -*-
"""Coupled two-field NLSE: plane-wave SHG, Manley-Rowe, cascade and 2-D limits."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.coupled import (  # noqa: E402
    CoupledNLSE,
    Field,
    SHGCoupling,
    grid,
    shg_system,
)
from support.physics.mixing import cascaded_phase_shift  # noqa: E402
from support.physics.shg import propagate  # noqa: E402


def plane_wave(detune=0.0, kappa=1.0, length=2.0, dz=0.002, n=8, amplitude=1.0):
    x, k2 = grid(n, 8.0)
    a1 = Field(np.full((n, n), complex(amplitude)), k2, 0.0)
    a2 = Field(np.zeros((n, n), dtype=np.complex128), k2, 0.0)
    sim = CoupledNLSE([a1, a2], [SHGCoupling(0, 1, kappa, detune)], dz=dz)
    sim.step(int(round(length / dz)))
    return a1.psi[0, 0], a2.psi[0, 0]


def width(field):
    """Second-moment radius, same definition as nls.NLSE.width()."""
    intensity = np.abs(field.psi) ** 2
    n = field.psi.shape[0]
    x = (np.arange(n) - n // 2) * (16.0 / n)
    X, Y = np.meshgrid(x, x, indexing="xy")
    return float(np.sqrt(np.sum(intensity * (X ** 2 + Y ** 2)) / intensity.sum()))


class TestPlaneWaveSHG(unittest.TestCase):
    def test_matches_the_reference_solver(self):
        for detune in (0.0, 5.0):
            a1, a2 = plane_wave(detune=detune, dz=0.002)
            r1, r2, _ = propagate(np.array([detune]), length=2.0,
                                  samples=4000, kappa=1.0)
            self.assertAlmostEqual(abs(a1 - r1[0]), 0.0, places=6)
            # propagate() returns the rotating-frame a2 = A2 e^{-i dk z}.
            self.assertAlmostEqual(abs(a2 * np.exp(-1j * detune * 2.0) - r2[0]),
                                   0.0, places=6)

    def test_zero_detune_converts_to_the_reference_efficiency(self):
        _, a2 = plane_wave(detune=0.0, dz=0.002)
        r1, r2, _ = propagate(np.array([0.0]), length=2.0, samples=4000)
        self.assertGreater(abs(a2) ** 2, 0.1)
        self.assertAlmostEqual(abs(a2) ** 2 / abs(r2[0]) ** 2, 1.0, places=5)

    def test_zero_coupling_leaves_the_harmonic_empty(self):
        _, a2 = plane_wave(kappa=0.0)
        self.assertEqual(abs(a2), 0.0)


class TestLargeMismatch(unittest.TestCase):
    def test_reproduces_the_cascaded_chi2_phase(self):
        kappa, detune, length = 0.1, 20.0, 2.0
        a1, _ = plane_wave(detune=detune, kappa=kappa, length=length, dz=0.002)
        expected, _ = cascaded_phase_shift(kappa=kappa, detune=detune,
                                           length=length, pump=1.0)
        self.assertAlmostEqual(-np.angle(a1) / expected, 1.0, delta=0.02)


class TestManleyRowe(unittest.TestCase):
    def run_case(self, dz, gaussian, length=2.0):
        if gaussian:
            sim = shg_system(n=32, extent=8.0, kappa=1.0, detune=0.0, dz=dz,
                             coef1=0.5, coef2=0.25, amplitude1=1.0,
                             width=1.0, gaussian=True)
        else:
            sim = shg_system(n=8, extent=8.0, kappa=1.0, detune=0.0, dz=dz,
                             coef1=0.0, coef2=0.0)
        start = sim.total((1.0, 2.0))
        worst = 0.0
        for _ in range(int(round(length / dz))):
            sim.step(1)
            worst = max(worst, abs(sim.total((1.0, 2.0)) - start) / start)
        return worst

    def test_drift_converges_with_the_step_size(self):
        drifts = [self.run_case(dz, gaussian=True) for dz in (0.04, 0.02, 0.01)]
        self.assertGreater(drifts[0], drifts[1])
        self.assertGreater(drifts[1], drifts[2])
        # Strang splitting with diffraction is O(h^2): halving should ~quarter it.
        self.assertLess(drifts[1] / drifts[0], 0.6)
        self.assertLess(drifts[2], 1e-4)

    def test_plane_wave_is_also_conserved(self):
        drifts = [self.run_case(dz, gaussian=False) for dz in (0.04, 0.02, 0.01)]
        self.assertLess(drifts[-1], 1e-8)


class TestTwoDimensional(unittest.TestCase):
    def test_each_field_uses_its_own_diffraction_coefficient(self):
        x, k2 = grid(64, 16.0)
        X, Y = np.meshgrid(x, x, indexing="xy")
        envelope = np.exp(-(X ** 2 + Y ** 2) / (2.0 * 1.6 ** 2))
        fast = Field(envelope.astype(np.complex128), k2, 0.5, "fast")
        slow = Field(envelope.astype(np.complex128), k2, 0.25, "slow")
        sim = CoupledNLSE([fast, slow], [], dz=0.01)
        sim.step(200)                       # z = 2
        w0, z = 1.6, 2.0
        expected_fast = np.sqrt(w0 ** 2 + (2.0 * 0.5 * z / w0) ** 2)
        expected_slow = np.sqrt(w0 ** 2 + (2.0 * 0.25 * z / w0) ** 2)
        self.assertAlmostEqual(width(fast) / expected_fast, 1.0, delta=0.03)
        self.assertAlmostEqual(width(slow) / expected_slow, 1.0, delta=0.03)
        self.assertGreater(width(fast), width(slow) * 1.15)

    def test_zero_coupling_equals_linear_propagation(self):
        x, k2 = grid(48, 12.0)
        X, Y = np.meshgrid(x, x, indexing="xy")
        envelope = (np.exp(-(X ** 2 + Y ** 2) / (2.0 * 1.2 ** 2))
                    * np.exp(1j * 0.7 * X)).astype(np.complex128)
        f1 = Field(envelope.copy(), k2, 0.5, "a")
        f2 = Field(envelope.copy(), k2, 0.25, "b")
        sim = CoupledNLSE([f1, f2], [], dz=0.01)
        sim.step(100)                       # z = 1
        for f in (f1, f2):
            exact = np.fft.ifft2(np.fft.fft2(envelope)
                                 * np.exp(-1j * f.coef * k2 * 1.0))
            self.assertLess(float(np.max(np.abs(f.psi - exact))), 1e-12)


class TestMakerFringe(unittest.TestCase):
    def efficiency(self, detune):
        _, a2 = plane_wave(detune=detune, kappa=0.05, length=2.0, dz=0.002)
        return float(abs(a2) ** 2)

    def test_peak_at_zero_and_zero_at_two_pi_over_l(self):
        matched = self.efficiency(0.0)
        first_zero = self.efficiency(2.0 * np.pi / 2.0)
        self.assertGreater(matched, 10.0 * first_zero)
        self.assertGreater(self.efficiency(0.4 * np.pi), matched * 0.5)


class TestValidation(unittest.TestCase):
    def base(self, n=8):
        x, k2 = grid(n, 8.0)
        return [Field(np.ones((n, n), dtype=np.complex128), k2, 0.0),
                Field(np.zeros((n, n), dtype=np.complex128), k2, 0.0)]

    def test_rejects_mismatched_shapes(self):
        f1, f2 = self.base()
        f2.psi = np.zeros((4, 4), dtype=np.complex128)
        with self.assertRaises(ValueError):
            CoupledNLSE([f1, f2], [], dz=0.1)

    def test_rejects_k2_shape_mismatch(self):
        f1, f2 = self.base()
        f1.k2 = np.zeros((4, 4))
        with self.assertRaises(ValueError):
            CoupledNLSE([f1, f2], [], dz=0.1)

    def test_rejects_out_of_range_coupling(self):
        f1, f2 = self.base()
        with self.assertRaises(ValueError):
            CoupledNLSE([f1, f2], [SHGCoupling(0, 2)], dz=0.1)

    def test_rejects_nonpositive_dz(self):
        f1, f2 = self.base()
        for bad in (0.0, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                CoupledNLSE([f1, f2], [], dz=bad)

    def test_rejects_diffraction_without_k2(self):
        psi = np.ones((8, 8), dtype=np.complex128)
        with self.assertRaises(ValueError):
            CoupledNLSE([Field(psi, None, 0.5)], [], dz=0.1)

    def test_rejects_nonfinite_coupling(self):
        f1, f2 = self.base()
        with self.assertRaises(ValueError):
            CoupledNLSE([f1, f2], [SHGCoupling(0, 1, kappa=float("nan"))], dz=0.1)

    def test_rejects_real_field(self):
        x, k2 = grid(8, 8.0)
        with self.assertRaises(TypeError):
            CoupledNLSE([Field(np.ones((8, 8)), k2, 0.0)], [], dz=0.1)


class TestSeeding(unittest.TestCase):
    def test_add_seed_only_touches_the_target_field(self):
        sim = shg_system(n=16, extent=8.0, gaussian=True)
        p0, p1 = sim.power(0), sim.power(1)
        sim.add_seed(0, np.full((16, 16), 0.1 + 0j))
        self.assertGreater(sim.power(0), p0)
        self.assertAlmostEqual(sim.power(1), p1)


class TestTorchBackend(unittest.TestCase):
    def test_enable_torch_matches_numpy(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        kw = dict(n=32, extent=8.0, kappa=1.0, detune=2.0, dz=0.01,
                  width=1.0, gaussian=True)
        cpu = shg_system(**kw)
        gpu = shg_system(**kw)
        self.assertTrue(gpu.enable_torch(device=device))
        self.assertEqual(gpu.backend, "torch")
        self.assertTrue(gpu.warm_torch())
        self.assertTrue(gpu.torch_ready)
        cpu.step(20)
        gpu.step(20)
        for i in (0, 1):
            self.assertLess(
                float(np.max(np.abs(cpu.to_numpy(i) - gpu.to_numpy(i)))),
                1e-11,
            )

    def test_torch_switch_is_idempotent(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        sim = shg_system(n=16, extent=8.0, gaussian=True)
        self.assertTrue(sim.enable_torch(device="cpu"))
        self.assertTrue(sim.enable_torch(device="cpu"))
        self.assertEqual(sim.backend, "torch")

    def test_add_seed_after_enable_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        sim = shg_system(n=16, extent=8.0, gaussian=True)
        sim.enable_torch(device="cpu")
        before = sim.power(0)
        sim.add_seed(0, np.full((16, 16), 0.1 + 0j))
        self.assertGreater(sim.power(0), before)


if __name__ == "__main__":
    unittest.main()
