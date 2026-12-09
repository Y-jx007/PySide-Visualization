# -*- coding: utf-8 -*-
"""2-D conservation / resolution / boundary guards for SFG, DFG, FWM."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.coupled import (  # noqa: E402
    dfg_system, fwm_system, sfg_system,
)

WEIGHTS = {
    "sfg": ((1, 0, 1), (0, 1, 1), (1, 1, 2)),
    "dfg": ((1, 1, 0), (1, 0, 1), (2, 1, 1)),
    "fwm": ((1, 2, 0), (0, 1, -1), (1, 1, 1)),
}


def build(kind, n, extent=16.0):
    if kind == "sfg":
        return sfg_system(n=n, extent=extent, kappa=1.0, detune=2.0, dz=0.005,
                          width=2.0, gaussian=True, amplitude1=0.8,
                          amplitude2=0.6)
    if kind == "dfg":
        return dfg_system(n=n, extent=extent, kappa=1.0, detune=2.0, dz=0.005,
                          width=2.0, gaussian=True, amplitude_pump=0.9,
                          amplitude_signal=0.2)
    return fwm_system(n=n, extent=extent, kappa=1.0, detune=2.0, dz=0.005,
                      width=2.0, gaussian=True, amplitude_pump=0.9,
                      amplitude_signal=0.05)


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


class TestThreeFieldConservation(unittest.TestCase):
    def test_all_invariants_hold_on_2d_gaussians(self):
        for kind in ("sfg", "dfg", "fwm"):
            sim = build(kind, 128)
            q0 = [sim.total(w) for w in WEIGHTS[kind]]
            sim.step(100)
            for weight, before in zip(WEIGHTS[kind], q0):
                after = sim.total(weight)
                self.assertLess(abs(after - before) / max(abs(before), 1e-30),
                                1e-9, kind)


class TestThreeFieldResolution(unittest.TestCase):
    def test_complex_field_error_falls_with_resolution(self):
        for kind in ("sfg", "dfg", "fwm"):
            ref = build(kind, 128)
            ref.step(100)
            ref_fields = [ref.to_numpy(i) for i in range(3)]
            errors = []
            for n in (64, 96):
                sim = build(kind, n)
                sim.step(100)
                errors.append(max(
                    float(np.linalg.norm(
                        (resample(sim.to_numpy(i), 128) - ref_fields[i]).ravel()))
                    / np.linalg.norm(ref_fields[i].ravel())
                    for i in range(3)
                ))
            self.assertGreater(errors[0], errors[1], kind)
            self.assertLess(errors[1], 1e-3, kind)


class TestThreeFieldBoundary(unittest.TestCase):
    def test_centre_is_domain_independent(self):
        for kind in ("sfg", "dfg", "fwm"):
            small = build(kind, 96, extent=16.0)
            large = build(kind, 192, extent=32.0)
            small.step(100)
            large.step(100)
            cs, cl = small.fields[0].psi.shape[0] // 2, \
                large.fields[0].psi.shape[0] // 2
            for i in range(3):
                a = small.to_numpy(i)[cs - 24:cs + 24, cs - 24:cs + 24]
                b = large.to_numpy(i)[cl - 24:cl + 24, cl - 24:cl + 24]
                self.assertLess(float(np.max(np.abs(a - b))), 5e-3,
                                f"{kind} field {i}")
