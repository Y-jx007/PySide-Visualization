# -*- coding: utf-8 -*-
"""Multi-field coupled NLSE: the 2-D generalization of the SHG equations.

For the fundamental A1 and the harmonic A2 (both (n, n) complex arrays):

    dA1/dz = i D1 lap(A1) + i kappa A2 A1* e^{-i dk z}
    dA2/dz = i D2 lap(A2) + i (kappa/2) A1^2 e^{+i dk z}

D = 1/(2k) is the paraxial diffraction coefficient.  The coupling is integrated
with RK4 at the four stage times (the e^{+-i dk z} factors are evaluated at
z, z+h/2, z+h/2, z+h), and the diffraction is advanced by half a step before
and after -- the same Strang layout as nls.NLSE, so the splitting error is
O(h^2) and the coupling integration error O(h^4).

Two limits are regression-tested:

* plane wave (D = 0)  -> must reproduce shg.propagate()
* |dk| >> kappa sqrt(I) -> must reproduce mixing.cascaded_phase_shift()

NumPy only for now.  The GUI phase will mirror nls.NLSE's torch backend; the
field/coupling split is deliberately independent of the array module so that
swap stays local to _diffract() and the FFT calls.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def grid(n=128, extent=16.0):
    """Return (x, k2) for an n x n periodic box of side `extent`."""
    dx = float(extent) / int(n)
    x = (np.arange(int(n)) - int(n) // 2) * dx
    wave = 2.0 * np.pi * np.fft.fftfreq(int(n), d=dx)
    kx, ky = np.meshgrid(wave, wave, indexing="xy")
    return x, kx ** 2 + ky ** 2


@dataclass
class Field:
    """One complex envelope on the shared grid."""

    psi: np.ndarray
    k2: np.ndarray | None = None
    coef: float = 0.0          # 1/(2k); 0 disables diffraction
    name: str = ""


class Coupling:
    """Base class: add d(psi_i)/dz contributions to `out`."""

    def accumulate(self, arrays, z, out):
        raise NotImplementedError


class SHGCoupling(Coupling):
    """dA1 = i kappa A2 A1* e^{-i dk z},  dA2 = i (kappa/2) A1^2 e^{+i dk z}."""

    def __init__(self, i1=0, i2=1, kappa=1.0, detune=0.0):
        self.i1 = int(i1)
        self.i2 = int(i2)
        self.kappa = float(kappa)
        self.detune = float(detune)

    def accumulate(self, arrays, z, out):
        a1 = arrays[self.i1]
        a2 = arrays[self.i2]
        phase = np.exp(-1j * self.detune * z)
        out[self.i1] += 1j * self.kappa * a2 * np.conj(a1) * phase
        out[self.i2] += 0.5j * self.kappa * a1 * a1 * np.conj(phase)


class CoupledNLSE:
    """Fields + couplings advanced by half-diffraction / RK4 / half-diffraction."""

    def __init__(self, fields, couplings, dz=0.01, z=0.0):
        self.fields = list(fields)
        self.couplings = list(couplings)
        self.dz = float(dz)
        self.z = float(z)
        self.steps = 0
        if not self.fields:
            raise ValueError("need at least one field")

    # ---------- linear part ----------
    def _diffract(self, half_dz):
        for f in self.fields:
            if f.coef and f.k2 is not None:
                f.psi = np.fft.ifft2(
                    np.fft.fft2(f.psi) * np.exp(-1j * f.coef * f.k2 * half_dz)
                )

    # ---------- nonlinear part ----------
    def _rhs(self, arrays, z):
        out = [np.zeros_like(a) for a in arrays]
        for c in self.couplings:
            c.accumulate(arrays, z, out)
        return out

    def _couple(self, h):
        y0 = [f.psi for f in self.fields]
        k1 = self._rhs(y0, self.z)
        y2 = [a + 0.5 * h * b for a, b in zip(y0, k1)]
        k2 = self._rhs(y2, self.z + 0.5 * h)
        y3 = [a + 0.5 * h * b for a, b in zip(y0, k2)]
        k3 = self._rhs(y3, self.z + 0.5 * h)
        y4 = [a + h * b for a, b in zip(y0, k3)]
        k4 = self._rhs(y4, self.z + h)
        for i, f in enumerate(self.fields):
            f.psi = y0[i] + (h / 6.0) * (
                k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]
            )

    def step(self, count=1):
        h = self.dz
        for _ in range(int(count)):
            self._diffract(0.5 * h)
            self._couple(h)
            self._diffract(0.5 * h)
            self.z += h
            self.steps += 1
        return [f.psi for f in self.fields]

    # ---------- observables ----------
    def power(self, index):
        """Photon flux of one field (sum |psi|^2; area factor cancels in ratios)."""
        return float(np.sum(np.abs(self.fields[index].psi) ** 2))

    def total(self, weights):
        """sum(weights[i] * power(i)), e.g. (1, 2) for SHG's Manley-Rowe."""
        return float(sum(w * self.power(i) for i, w in enumerate(weights)))


def shg_system(n=128, extent=16.0, kappa=1.0, detune=0.0, dz=0.01,
               coef1=0.5, coef2=0.25, amplitude1=1.0, width=1.6,
               gaussian=False):
    """Convenience builder: fundamental (optionally Gaussian) + empty harmonic.

    Defaults give k1 = 1, k2 = 2 in the dimensionless units of `coupled.grid`,
    so the harmonic diffracts half as fast as the fundamental.
    """
    x, k2 = grid(n, extent)
    if gaussian:
        X, Y = np.meshgrid(x, x, indexing="xy")
        psi1 = amplitude1 * np.exp(-(X ** 2 + Y ** 2) / (2.0 * width ** 2))
    else:
        psi1 = np.full((int(n), int(n)), complex(amplitude1))
    psi1 = psi1.astype(np.complex128)
    psi2 = np.zeros_like(psi1)
    return CoupledNLSE(
        [Field(psi1, k2, coef1, "fundamental"),
         Field(psi2, k2, coef2, "second_harmonic")],
        [SHGCoupling(0, 1, kappa=kappa, detune=detune)],
        dz=dz,
    )
