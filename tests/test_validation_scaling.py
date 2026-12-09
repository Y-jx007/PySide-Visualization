# -*- coding: utf-8 -*-
"""Lightweight guards for the spatial/backend/boundary validation scripts."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.nls import NLSE  # noqa: E402
from support.physics.coupled import shg_system  # noqa: E402


def resample(psi, n_out):
    n = psi.shape[0]
    if n == n_out:
        return psi
    spec = np.fft.fftshift(np.fft.fft2(psi))
    if n_out > n:
        pad = np.zeros((n_out, n_out), dtype=np.complex128)
        s = (n_out - n) // 2
        pad[s:s + n, s:s + n] = spec
        return np.fft.ifft2(np.fft.ifftshift(pad)) * (n_out / n) ** 2
    s = (n - n_out) // 2
    return np.fft.ifft2(np.fft.ifftshift(spec[s:s + n_out, s:s + n_out]))


def rel(a, b):
    return float(np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()))


def run_nls(n, steps, lattice=False):
    sim = NLSE(size=n, extent=32.0, dt=0.02, model="纯 Kerr")
    sim.reset("单束", 0.8, 0.0)
    if lattice:
        sim.set_potential(-0.8 * (np.cos(np.pi * sim.X / 4.0) ** 2
                                  + np.cos(np.pi * sim.Y / 4.0) ** 2))
    sim.step(steps)
    return sim


class TestSpatialConvergence(unittest.TestCase):
    def test_pure_kerr_complex_error_falls(self):
        ref = run_nls(256, 100)
        ref_psi = ref.psi.copy()
        e128 = rel(resample(run_nls(128, 100).psi, 256), ref_psi)
        e192 = rel(resample(run_nls(192, 100).psi, 256), ref_psi)
        self.assertGreater(e128, e192)
        self.assertLess(e192, 1e-4)

    def test_lattice_needs_the_fine_grid(self):
        ref = run_nls(384, 150, lattice=True)
        ref_psi = ref.psi.copy()
        e192 = rel(resample(run_nls(192, 150, lattice=True).psi, 384), ref_psi)
        e384 = rel(ref.psi, ref_psi)
        self.assertLess(e384, 1e-12)      # self-reference, sanity
        self.assertGreater(e192, 1e-2)
        # 384 against 256 is the meaningful check; 192 is visibly wrong.
        e256 = rel(resample(run_nls(256, 150, lattice=True).psi, 384), ref_psi)
        self.assertLess(e256, 5e-2)

    def test_shg_eta_converges_with_resolution(self):
        def run(n):
            sim = shg_system(n=n, extent=16.0, kappa=1.0, detune=2.0,
                             dz=0.005, width=2.0, gaussian=True)
            sim.step(200)
            return sim

        ref = run(192)
        p1 = float(np.sum(np.abs(ref.to_numpy(0)) ** 2))
        p2 = float(np.sum(np.abs(ref.to_numpy(1)) ** 2))
        eta_ref = 2.0 * p2 / (p1 + 2.0 * p2)
        for n, limit in ((96, 1e-2), (128, 2e-3)):
            sim = run(n)
            a1 = sim.to_numpy(0)
            a2 = sim.to_numpy(1)
            e1 = rel(resample(a1, 192), ref.to_numpy(0))
            self.assertLess(e1, limit)
            p1 = float(np.sum(np.abs(a1) ** 2))
            p2 = float(np.sum(np.abs(a2) ** 2))
            eta = 2.0 * p2 / (p1 + 2.0 * p2)
            self.assertLess(abs(eta - eta_ref), 5e-3)


class TestBackendAgreement(unittest.TestCase):
    def test_numpy_and_torch_match(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        cpu = NLSE(size=96, dt=0.02, model="纯 Kerr")
        cpu.reset("单束", 0.8, 0.0)
        gpu = NLSE(size=96, dt=0.02, model="纯 Kerr")
        gpu.psi = cpu.psi.copy()
        gpu.enable_torch(device="cpu")
        gpu.warm_torch()
        cpu.step(50)
        gpu.step(50)
        self.assertLess(rel(gpu.psi, cpu.psi), 1e-11)


class TestBoundaryEffect(unittest.TestCase):
    @staticmethod
    def simulate(extent, x0, steps=100):
        n = int(round(extent * 12.0))
        sim = NLSE(size=n, extent=float(extent), dt=0.02, model="纯 Kerr")
        psi = 0.8 * np.exp(-((sim.X - x0) ** 2 + sim.Y ** 2) / 8.0)
        sim.psi = psi.astype(np.complex128)
        sim.step(steps)
        return sim

    def test_centre_is_domain_independent(self):
        small = self.simulate(16.0, 0.0)
        large = self.simulate(32.0, 0.0)
        c_small, c_large = small.n // 2, large.n // 2
        a = small.psi[c_small - 24:c_small + 24, c_small - 24:c_small + 24]
        b = large.psi[c_large - 24:c_large + 24, c_large - 24:c_large + 24]
        self.assertLess(float(np.max(np.abs(a - b))), 1e-3)

    def test_edge_packet_shows_periodic_wrap(self):
        small = self.simulate(16.0, 6.0)
        large = self.simulate(32.0, 6.0)
        s_idx = int(round(small.n / 2 + 6.0 * 12.0))
        l_idx = int(round(large.n / 2 + 6.0 * 12.0))
        a = small.psi[s_idx - 24:s_idx + 24, small.n // 2 - 24:small.n // 2 + 24]
        b = large.psi[l_idx - 24:l_idx + 24, large.n // 2 - 24:large.n // 2 + 24]
        error = float(np.max(np.abs(a - b)))
        self.assertGreater(error, 0.0)
        self.assertLess(error, 5e-2)
