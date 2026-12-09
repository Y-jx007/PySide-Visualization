# -*- coding: utf-8 -*-
"""Multi-field coupled NLSE: SHG, SFG, DFG and degenerate FWM in 2-D.

SHG (fundamental A1, harmonic A2):

    dA1/dz = i D1 lap(A1) + i kappa A2 A1* e^{-i dk z}
    dA2/dz = i D2 lap(A2) + i (kappa/2) A1^2 e^{+i dk z}

SFG (inputs A1, A2 at w1, w2; output A3 at w3 = w1 + w2):

    dA1/dz = i D1 lap(A1) + i kappa A3 A2* e^{-i dk z}
    dA2/dz = i D2 lap(A2) + i kappa A3 A1* e^{-i dk z}
    dA3/dz = i D3 lap(A3) + i kappa A1 A2  e^{+i dk z}

DFG (pump Ap at wp = ws + wi; signal As, idler Ai):

    dAp/dz = i Dp lap(Ap) + i kappa As Ai  e^{+i dk z}
    dAs/dz = i Ds lap(As) + i kappa Ap Ai* e^{-i dk z}
    dAi/dz = i Di lap(Ai) + i kappa Ap As* e^{-i dk z}

FWM (degenerate, 2 wp = ws + wi, no SPM/XPM):

    dAp/dz = +2 i kappa Ap* As Ai e^{+i dk z}
    dAs/dz =   i kappa Ap^2 Ai* e^{-i dk z}
    dAi/dz =   i kappa Ap^2 As* e^{-i dk z}

with dk = k3 - k1 - k2 for SFG, dk = kp - ks - ki for DFG, and
dk = ks + ki - 2 kp for FWM.  The SFG coefficients have no 1/2: the 1/2 in
SHG is the degenerate-pump symmetry factor.  Photon-flux normalization gives
P1+P3, P2+P3 and w1 P1 + w2 P2 + w3 P3 as the conserved SFG quantities; DFG
conserves Pp+Ps, Pp+Pi, Ps-Pi and wp Pp + ws Ps + wi Pi; FWM conserves
Pp+2Ps, Ps-Pi and wp Pp + ws Ps + wi Pi (with 2 wp = ws + wi).

D = 1/(2k) is the paraxial diffraction coefficient.  The coupling is integrated
with RK4 at the four stage times (the e^{+-i dk z} factors are evaluated at
z, z+h/2, z+h/2, z+h), and the diffraction is advanced by half a step before
and after -- the same Strang layout as nls.NLSE, so the splitting error is
O(h^2) and the coupling integration error O(h^4).

All array work goes through support.physics.array_backend: the coupling models
receive an `ops` object and never import numpy themselves, so the same physics
runs on NumPy or on torch (CUDA) without a second implementation.  The solver
state stays on the GPU between steps; to_numpy() is only for display/readout.
Construct the fields as NumPy arrays, then call enable_torch() to move them.

Two limits are regression-tested:

* plane wave (D = 0)  -> must reproduce shg.propagate()
* |dk| >> kappa sqrt(I) -> must reproduce mixing.cascaded_phase_shift()
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from support.physics.array_backend import NumpyOps, TorchOps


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


class NumericalDivergence(RuntimeError):
    """Raised when a coupled step produces non-finite or runaway fields."""


class Coupling:
    """Base class: add d(psi_i)/dz contributions to `out`."""

    indices: tuple = ()

    def accumulate(self, arrays, z, out, ops):
        raise NotImplementedError


class SHGCoupling(Coupling):
    """dA1 = i kappa A2 A1* e^{-i dk z},  dA2 = i (kappa/2) A1^2 e^{+i dk z}."""

    def __init__(self, i1=0, i2=1, kappa=1.0, detune=0.0):
        self.i1 = int(i1)
        self.i2 = int(i2)
        self.indices = (self.i1, self.i2)
        self.kappa = float(kappa)
        self.detune = float(detune)

    def accumulate(self, arrays, z, out, ops):
        a1 = arrays[self.i1]
        a2 = arrays[self.i2]
        phase = cmath.exp(-1j * self.detune * z)
        inverse = cmath.exp(1j * self.detune * z)
        out[self.i1] += 1j * self.kappa * a2 * ops.conj(a1) * phase
        out[self.i2] += 0.5j * self.kappa * a1 * a1 * inverse


class SFGCoupling(Coupling):
    """Non-degenerate sum-frequency generation, w3 = w1 + w2.

        dA1/dz = i D1 lap(A1) + i kappa A3 A2* e^{-i dk z}
        dA2/dz = i D2 lap(A2) + i kappa A3 A1* e^{-i dk z}
        dA3/dz = i D3 lap(A3) + i kappa A1 A2  e^{+i dk z}

    with dk = k3 - k1 - k2.  All three fields use photon-flux normalization,
    so one SFG event removes one photon from each input and creates one at w3:

        P1 + P3 = const,  P2 + P3 = const,
        w1 P1 + w2 P2 + w3 P3 = const.

    There is deliberately no 1/2 here: A1 and A2 are distinct fields.  The
    1/2 in SHGCoupling is the degenerate-pump symmetry factor and must not be
    copied into this three-wave process.
    """

    def __init__(self, i1=0, i2=1, i3=2, kappa=1.0, detune=0.0):
        self.i1 = int(i1)
        self.i2 = int(i2)
        self.i3 = int(i3)
        self.indices = (self.i1, self.i2, self.i3)
        self.kappa = float(kappa)
        self.detune = float(detune)

    def accumulate(self, arrays, z, out, ops):
        a1 = arrays[self.i1]
        a2 = arrays[self.i2]
        a3 = arrays[self.i3]
        phase = cmath.exp(-1j * self.detune * z)
        inverse = cmath.exp(1j * self.detune * z)
        out[self.i1] += 1j * self.kappa * a3 * ops.conj(a2) * phase
        out[self.i2] += 1j * self.kappa * a3 * ops.conj(a1) * phase
        out[self.i3] += 1j * self.kappa * a1 * a2 * inverse


class DFGCoupling(Coupling):
    """Difference-frequency generation, wp = ws + wi.

        dAp/dz = i Dp lap(Ap) + i kappa As Ai  e^{+i dk z}
        dAs/dz = i Ds lap(As) + i kappa Ap Ai* e^{-i dk z}
        dAi/dz = i Di lap(Ai) + i kappa Ap As* e^{-i dk z}

    with dk = kp - ks - ki.  One pump photon becomes one signal plus one
    idler photon, so the conserved combinations are

        Pp + Ps,  Pp + Pi,  Ps - Pi,
        wp Pp + ws Ps + wi Pi.

    Pp + Ps is conserved because the pump loses exactly what the signal gains;
    Ps + Pi is not conserved (both grow together).
    """

    def __init__(self, ip=0, isig=1, iidler=2, kappa=1.0, detune=0.0):
        self.ip = int(ip)
        self.isig = int(isig)
        self.iidler = int(iidler)
        self.indices = (self.ip, self.isig, self.iidler)
        self.kappa = float(kappa)
        self.detune = float(detune)

    def accumulate(self, arrays, z, out, ops):
        ap = arrays[self.ip]
        a_s = arrays[self.isig]
        a_i = arrays[self.iidler]
        phase = cmath.exp(-1j * self.detune * z)
        inverse = cmath.exp(1j * self.detune * z)
        out[self.ip] += 1j * self.kappa * a_s * a_i * inverse
        out[self.isig] += 1j * self.kappa * ap * ops.conj(a_i) * phase
        out[self.iidler] += 1j * self.kappa * ap * ops.conj(a_s) * phase


class FWMCoupling(Coupling):
    """Degenerate four-wave mixing: 2 wp = ws + wi.

        dAp/dz = i Dp lap(Ap) + i gamma(|Ap|^2 + 2|As|^2 + 2|Ai|^2) Ap
                 + 2 i kappa Ap* As Ai e^{+i dk z}
        dAs/dz = i Ds lap(As) + i gamma(2|Ap|^2 + |As|^2 + 2|Ai|^2) As
                 + i kappa Ap^2 Ai* e^{-i dk z}
        dAi/dz = i Di lap(Ai) + i gamma(2|Ap|^2 + 2|As|^2 + |Ai|^2) Ai
                 + i kappa Ap^2 As* e^{-i dk z}

    with dk = ks + ki - 2 kp.  gamma = 0 recovers the interaction-only model;
    gamma > 0 adds SPM (coefficient 1) and XPM (coefficient 2).  In the UI
    gamma is set equal to kappa, i.e. one common chi(3) coefficient.

    Two pump photons are destroyed per event, one signal and one idler photon
    are created:

        Pp + 2 Ps = const,  Ps - Pi = const,
        wp Pp + ws Ps + wi Pi = const.

    The factor 2 and the conjugate in the pump equation are required by this
    photon bookkeeping; they are not copied from SHG/SFG.  SPM/XPM are
    phase-only, so they do not change the Manley-Rowe combinations.
    """

    def __init__(self, ip=0, isig=1, iidler=2, kappa=1.0, detune=0.0,
                 gamma=0.0, gamma_p=None, gamma_s=None, gamma_i=None,
                 saturation=None):
        self.ip = int(ip)
        self.isig = int(isig)
        self.iidler = int(iidler)
        self.indices = (self.ip, self.isig, self.iidler)
        self.kappa = float(kappa)
        self.detune = float(detune)
        self.gamma = float(gamma)
        self.gamma_p = float(gamma if gamma_p is None else gamma_p)
        self.gamma_s = float(gamma if gamma_s is None else gamma_s)
        self.gamma_i = float(gamma if gamma_i is None else gamma_i)
        self.saturation = (None if saturation is None
                           else float(saturation))

    def _effective(self, intensity):
        if self.saturation is None or self.saturation <= 0.0:
            return intensity
        return intensity / (1.0 + intensity / self.saturation)

    def accumulate(self, arrays, z, out, ops):
        ap = arrays[self.ip]
        a_s = arrays[self.isig]
        a_i = arrays[self.iidler]
        phase = cmath.exp(-1j * self.detune * z)
        inverse = cmath.exp(1j * self.detune * z)
        ip = self._effective(ap * ops.conj(ap))
        isig = self._effective(a_s * ops.conj(a_s))
        iid = self._effective(a_i * ops.conj(a_i))
        if self.gamma_p:
            out[self.ip] += 1j * self.gamma_p * (
                ip + 2.0 * isig + 2.0 * iid) * ap
        if self.gamma_s:
            out[self.isig] += 1j * self.gamma_s * (
                2.0 * ip + isig + 2.0 * iid) * a_s
        if self.gamma_i:
            out[self.iidler] += 1j * self.gamma_i * (
                2.0 * ip + 2.0 * isig + iid) * a_i
        out[self.ip] += 2j * self.kappa * ops.conj(ap) * a_s * a_i * inverse
        out[self.isig] += 1j * self.kappa * ap * ap * ops.conj(a_i) * phase
        out[self.iidler] += 1j * self.kappa * ap * ap * ops.conj(a_s) * phase


class CoupledNLSE:
    """Fields + couplings advanced by half-diffraction / RK4 / half-diffraction."""

    def __init__(self, fields, couplings, dz=0.01, z=0.0, max_abs=None):
        self.fields = list(fields)
        self.couplings = list(couplings)
        self.dz = float(dz)
        self.z = float(z)
        self.max_abs = None if max_abs is None else float(max_abs)
        self.diverged = False
        self.steps = 0
        self.backend = "numpy"
        self.ops = NumpyOps()
        self._torch = None
        self._device = None
        self._warm = False
        self._validate()

    # ---------- validation ----------
    def _validate(self):
        if not self.fields:
            raise ValueError("need at least one field")
        if not hasattr(self.fields[0].psi, "shape"):
            raise TypeError("psi must be an array")
        shape = self.fields[0].psi.shape
        if len(shape) < 1:
            raise ValueError("field arrays must have at least one dimension")
        for f in self.fields:
            if f.psi.shape != shape:
                raise ValueError(
                    "all fields must share the same grid shape: %s vs %s"
                    % (tuple(f.psi.shape), tuple(shape))
                )
            if f.k2 is not None and f.k2.shape != shape:
                raise ValueError("k2 shape must match psi shape")
            if f.coef and f.k2 is None:
                raise ValueError("a diffracting field needs k2")
            if not math.isfinite(float(f.coef)):
                raise ValueError("coef must be finite")
            if not self.ops.is_complex(f.psi):
                raise TypeError("psi must be a complex array")
        for c in self.couplings:
            for index in c.indices:
                if not 0 <= int(index) < len(self.fields):
                    raise ValueError("coupling index %r out of range" % (index,))
            if len(c.indices) >= 2 and len(set(c.indices)) != len(c.indices):
                raise ValueError("coupling indices must be distinct")
            if not math.isfinite(float(getattr(c, "kappa", 0.0))):
                raise ValueError("kappa must be finite")
            if not math.isfinite(float(getattr(c, "detune", 0.0))):
                raise ValueError("detune must be finite")
            for name in ("gamma", "gamma_p", "gamma_s", "gamma_i"):
                if not math.isfinite(float(getattr(c, name, 0.0))):
                    raise ValueError("%s must be finite" % name)
            sat = getattr(c, "saturation", None)
            if sat is not None and (not math.isfinite(float(sat))
                                    or float(sat) <= 0.0):
                raise ValueError("saturation must be finite and > 0")
        if not math.isfinite(self.dz) or self.dz <= 0.0:
            raise ValueError("dz must be finite and > 0")

    # ---------- backend ----------
    @property
    def torch_ready(self):
        return self.backend == "torch" and self._warm

    def enable_torch(self, device=None):
        """Move the state to torch (CUDA by default); keep numpy fallback on failure."""
        if self.backend == "torch":
            return True
        try:
            import torch
        except ImportError:
            return False
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)
        for f in self.fields:
            f.psi = torch.as_tensor(f.psi, dtype=torch.complex128, device=dev)
            if f.k2 is not None:
                f.k2 = torch.as_tensor(f.k2, dtype=torch.float64, device=dev)
        self._torch = torch
        self._device = dev
        self.ops = TorchOps(torch, dev)
        self.backend = "torch"
        self._warm = False
        return True

    def warm_torch(self):
        """Warm cuFFT plans and elementwise kernels without touching the state.

        The dummy fields go through the real split step, not just an FFT:
        torch.exp() on a 640^2 complex128 tensor is what made the first real
        step take ~350 ms even after a naive FFT-only warm-up.
        """
        if self.backend != "torch":
            return False
        saved = self.fields
        self.fields = [Field(self.ops.zeros_like(f.psi), f.k2, f.coef, f.name)
                       for f in saved]
        saved_z, saved_steps = self.z, self.steps
        try:
            h = self.dz
            self._diffract(0.5 * h)
            self._couple(h)
            self._diffract(0.5 * h)
        finally:
            self.fields = saved
            self.z = saved_z
            self.steps = saved_steps
        self.ops.synchronize()
        self._warm = True
        return True

    # ---------- linear part ----------
    def _diffract(self, half_dz):
        for f in self.fields:
            if f.coef and f.k2 is not None:
                phase = self.ops.exp(self.ops.to_complex(
                    -1j * f.coef * f.k2 * half_dz
                ))
                f.psi = self.ops.ifft2(self.ops.fft2(f.psi) * phase)

    # ---------- nonlinear part ----------
    def _rhs(self, arrays, z):
        out = [self.ops.zeros_like(a) for a in arrays]
        for c in self.couplings:
            c.accumulate(arrays, z, out, self.ops)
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

    def step(self, count=1, phase_limit=None):
        # A UI tick is atomic: save once, restore the whole call on failure.
        saved = None
        if self.max_abs is not None:
            saved = [(f.psi.clone() if hasattr(f.psi, "detach")
                      else f.psi.copy()) for f in self.fields]
            saved_z, saved_steps = self.z, self.steps
        try:
            for _ in range(int(count)):
                remaining = self.dz
                while remaining > 1e-14:
                    h = (remaining if phase_limit is None
                         else min(remaining, self._phase_limited_dz(phase_limit)))
                    if h < 1e-8:
                        raise NumericalDivergence(
                            "adaptive substep collapsed below 1e-8")
                    self._diffract(0.5 * h)
                    self._couple(h)
                    self._diffract(0.5 * h)
                    self.z += h
                    self.steps += 1
                    remaining -= h
                    self._check_finite()
        except NumericalDivergence:
            if saved is not None:
                for f, old in zip(self.fields, saved):
                    f.psi = old
                self.z, self.steps = saved_z, saved_steps
            raise
        return [f.psi for f in self.fields]

    def _phase_limited_dz(self, phase_limit):
        """Choose a substep from the strongest local nonlinear rate.

        SPM/XPM scales as gamma A^2; FWM as kappa A^2 (the pump term carries
        an extra factor 2).  The old kappa*A estimate had the wrong amplitude
        order and could under-resolve the FWM terms.
        """
        max_amp = 0.0
        for f in self.fields:
            if hasattr(f.psi, "detach"):
                amp = float(f.psi.abs().max().item())
            else:
                amp = float(np.max(np.abs(f.psi)))
            max_amp = max(max_amp, amp)
        gamma_max = 0.0
        kappa_max = 0.0
        for c in self.couplings:
            for name in ("gamma", "gamma_p", "gamma_s", "gamma_i"):
                gamma_max = max(gamma_max, abs(float(getattr(c, name, 0.0))))
            kappa_max = max(kappa_max, abs(float(getattr(c, "kappa", 0.0))))
        rate = (gamma_max + 2.0 * kappa_max) * max_amp ** 2
        return float(phase_limit) / max(rate, 1e-12)

    def _check_finite(self):
        for f in self.fields:
            if hasattr(f.psi, "detach"):
                torch = self._torch
                finite = bool(torch.isfinite(f.psi).all().item())
                maxv = float(f.psi.abs().max().item())
            else:
                finite = bool(np.isfinite(f.psi).all())
                maxv = float(np.max(np.abs(f.psi)))
            if not finite:
                self.diverged = True
                raise NumericalDivergence("coupled field became non-finite")
            if self.max_abs is not None and maxv > self.max_abs:
                self.diverged = True
                raise NumericalDivergence(
                    "coupled field exceeded max_abs=%.3g" % self.max_abs)

    # ---------- observables ----------
    def power(self, index):
        """Photon flux of one field (sum |psi|^2; area factor cancels in ratios)."""
        return self.ops.abs2_sum(self.fields[index].psi)

    def total(self, weights):
        """sum(weights[i] * power(i)), e.g. (1, 2) for SHG's Manley-Rowe."""
        return float(sum(w * self.power(i) for i, w in enumerate(weights)))

    def to_numpy(self, index):
        """Export one field for display/readout; keeps the solver state on device."""
        return self.ops.to_numpy(self.fields[index].psi)

    def add_seed(self, index, envelope):
        """Add a numpy envelope (e.g. a clicked Gaussian) to one field."""
        self.fields[index].psi = (
            self.fields[index].psi + self.ops.from_numpy(envelope)
        )


def shg_system(n=128, extent=16.0, kappa=1.0, detune=0.0, dz=0.01,
               coef1=0.5, coef2=0.25, amplitude1=1.0, width=1.6,
               gaussian=False):
    """Convenience builder: fundamental (optionally Gaussian) + empty harmonic."""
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


def sfg_system(n=128, extent=16.0, kappa=1.0, detune=0.0, dz=0.01,
               coef1=0.5, coef2=0.5, coef3=0.25,
               amplitude1=1.0, amplitude2=1.0, width=1.6, gaussian=False):
    """Two pump fields A1, A2 and an initially empty sum-frequency field A3."""
    x, k2 = grid(n, extent)
    if gaussian:
        X, Y = np.meshgrid(x, x, indexing="xy")
        shape = np.exp(-(X ** 2 + Y ** 2) / (2.0 * width ** 2))
        psi1 = amplitude1 * shape
        psi2 = amplitude2 * shape
    else:
        psi1 = np.full((int(n), int(n)), complex(amplitude1))
        psi2 = np.full((int(n), int(n)), complex(amplitude2))
    psi1 = psi1.astype(np.complex128)
    psi2 = psi2.astype(np.complex128)
    psi3 = np.zeros_like(psi1)
    return CoupledNLSE(
        [Field(psi1, k2, coef1, "A1"),
         Field(psi2, k2, coef2, "A2"),
         Field(psi3, k2, coef3, "A3")],
        [SFGCoupling(0, 1, 2, kappa=kappa, detune=detune)],
        dz=dz,
    )


def dfg_system(n=128, extent=16.0, kappa=1.0, detune=0.0, dz=0.01,
               coef1=0.5, coef2=0.5, coef3=0.5,
               amplitude_pump=1.0, amplitude_signal=0.05,
               width=1.6, gaussian=False):
    """Pump + signal inputs and an initially empty idler for DFG."""
    x, k2 = grid(n, extent)
    if gaussian:
        X, Y = np.meshgrid(x, x, indexing="xy")
        shape = np.exp(-(X ** 2 + Y ** 2) / (2.0 * width ** 2))
        psi_p = amplitude_pump * shape
        psi_s = amplitude_signal * shape
    else:
        psi_p = np.full((int(n), int(n)), complex(amplitude_pump))
        psi_s = np.full((int(n), int(n)), complex(amplitude_signal))
    psi_p = psi_p.astype(np.complex128)
    psi_s = psi_s.astype(np.complex128)
    return CoupledNLSE(
        [Field(psi_p, k2, coef1, "pump"),
         Field(psi_s, k2, coef2, "signal"),
         Field(np.zeros_like(psi_p), k2, coef3, "idler")],
        [DFGCoupling(0, 1, 2, kappa=kappa, detune=detune)],
        dz=dz,
    )


def fwm_system(n=128, extent=16.0, kappa=1.0, detune=0.0, dz=0.01,
               coef1=0.5, coef2=0.5, coef3=0.5,
               amplitude_pump=1.0, amplitude_signal=0.05,
               width=1.6, gaussian=False, gamma=0.0,
               gamma_p=None, gamma_s=None, gamma_i=None, saturation=None):
    """Degenerate FWM: pump + signal inputs, idler initially empty.

    gamma > 0 enables SPM (1x) and XPM (2x) with the same magnitude as kappa
    when callers pass gamma=kappa; the default keeps the interaction-only
    model for backward-compatible tests.
    """
    x, k2 = grid(n, extent)
    if gaussian:
        X, Y = np.meshgrid(x, x, indexing="xy")
        shape = np.exp(-(X ** 2 + Y ** 2) / (2.0 * width ** 2))
        psi_p = amplitude_pump * shape
        psi_s = amplitude_signal * shape
    else:
        psi_p = np.full((int(n), int(n)), complex(amplitude_pump))
        psi_s = np.full((int(n), int(n)), complex(amplitude_signal))
    psi_p = psi_p.astype(np.complex128)
    psi_s = psi_s.astype(np.complex128)
    return CoupledNLSE(
        [Field(psi_p, k2, coef1, "pump"),
         Field(psi_s, k2, coef2, "signal"),
         Field(np.zeros_like(psi_p), k2, coef3, "idler")],
        [FWMCoupling(0, 1, 2, kappa=kappa, detune=detune, gamma=gamma,
                     gamma_p=gamma_p, gamma_s=gamma_s, gamma_i=gamma_i,
                     saturation=saturation)],
        dz=dz,
    )
