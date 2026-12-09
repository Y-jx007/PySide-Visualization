# -*- coding: utf-8 -*-
"""Three-wave mixing with photon-flux amplitudes (SFG; DFG is the same system
run with the idler seeded instead of the signal).

With a_i normalised so that n_i = |a_i|^2 is a photon flux, one event eats one
w1 photon and one w2 photon and makes one w3 photon, so the couplings are all
the same kappa and the invariants are n1 + n3 and n2 + n3:

    da1/dz = i kappa a3 a2* e^{+i dk z}
    da2/dz = i kappa a3 a1* e^{+i dk z}
    da3/dz = i kappa a1 a2  e^{-i dk z}        dk = k3 - k1 - k2
"""
import numpy as np

from support.physics.shg import propagate

# 四波混频的探针振幅。共轭转换率 = |a4|^2 / _FWM_SEED^2，与种子大小无关。
_FWM_SEED = 1e-6


def _rhs(a1, a2, a3, kappa, detune, z):
    up = 1j * kappa * np.exp(1j * detune * z)
    down = 1j * kappa * np.exp(-1j * detune * z)
    return up * a3 * np.conj(a2), up * a3 * np.conj(a1), down * a1 * a2


def propagate_sfg(delta_k, length=2.0, samples=400, kappa=1.0,
                  seed1=1.0, seed2=0.6, seed3=0.0):
    """Integrate the three envelopes over z; returns (a1, a2, a3, history)."""
    detune = np.asarray(delta_k, dtype=float)
    dz = length / float(samples)
    a1 = np.full(detune.shape, complex(seed1))
    a2 = np.full(detune.shape, complex(seed2))
    a3 = np.full(detune.shape, complex(seed3))
    history = [np.abs(a3) ** 2]
    z = 0.0
    for _ in range(int(samples)):
        b1, b2, b3 = _rhs(a1, a2, a3, kappa, detune, z)
        c1, c2, c3 = _rhs(a1 + 0.5 * dz * b1, a2 + 0.5 * dz * b2, a3 + 0.5 * dz * b3,
                          kappa, detune, z + 0.5 * dz)
        d1, d2, d3 = _rhs(a1 + 0.5 * dz * c1, a2 + 0.5 * dz * c2, a3 + 0.5 * dz * c3,
                          kappa, detune, z + 0.5 * dz)
        e1, e2, e3 = _rhs(a1 + dz * d1, a2 + dz * d2, a3 + dz * d3,
                          kappa, detune, z + dz)
        a1 = a1 + dz * (b1 + 2.0 * c1 + 2.0 * d1 + e1) / 6.0
        a2 = a2 + dz * (b2 + 2.0 * c2 + 2.0 * d2 + e2) / 6.0
        a3 = a3 + dz * (b3 + 2.0 * c3 + 2.0 * d3 + e3) / 6.0
        z += dz
        history.append(np.abs(a3) ** 2)
    return a1, a2, a3, np.array(history)

class SFGMap:
    """n3(z) for a fan of mismatches: the same diagram, for sum frequency."""

    def __init__(self, mismatches=241, samples=360, length=2.0, kappa=1.0,
                 span=20.0, seed2=0.6, branch="和频"):
        self.mismatches = int(mismatches)
        self.samples = int(samples)
        self.length = float(length)
        self.kappa = float(kappa)
        self.span = float(span)
        self.seed2 = float(seed2)
        self.branch = branch
        self.delta_k = np.linspace(-self.span, self.span, self.mismatches)
        self.configure()

    def configure(self, length=None, kappa=None, span=None, seed2=None):
        if length is not None:
            self.length = float(length)
        if kappa is not None:
            self.kappa = float(kappa)
        if span is not None:
            self.span = float(span)
            self.delta_k = np.linspace(-self.span, self.span, self.mismatches)
        if seed2 is not None:
            self.seed2 = float(seed2)
        if self.branch == "四波混频":
            _, a4, history = propagate_fwm(
                self.delta_k, length=self.length, samples=self.samples,
                kappa=self.kappa, pump=self.seed2,
            )
            self.map = history.T
            # 共轭/探针 = |a4|^2 / |a3(0)|^2；未耗尽泵浦会供能，所以它可以
            # 超过 1（探针被放大）。这个模型守恒的是 |a3|^2 - |a4|^2。
            self._exit = np.abs(a4) ** 2 / _FWM_SEED ** 2
            return self.map
        if self.branch == "差频":
            a1, a2, a3, history = propagate_dfg(
                self.delta_k, length=self.length, samples=self.samples,
                kappa=self.kappa, seed3=self.seed2,
            )
        else:
            a1, a2, a3, history = propagate_sfg(
                self.delta_k, length=self.length, samples=self.samples,
                kappa=self.kappa, seed2=self.seed2,
            )
        self.map = history.T                      # (dk, z), like SHGMap
        # 和频看的是 ω₃，差频看的是闲频 ω₂（不能都画 a3，否则差频会显示
        # 信号从 0.25 长到 1.25，看起来像"效率 175%"）
        self._exit = np.abs(a2) ** 2 if self.branch == "差频" else np.abs(a3) ** 2
        return self.map

    def efficiency(self):
        """Exit-face number: signal/idler photon flux, or FWM |A4|^2/|A3(0)|^2."""
        return self._exit

    def peak(self):
        return float(np.max(self._exit))

    def peak_efficiency(self):
        return self.peak()

    def render(self, floor_db=30.0):
        from support.physics.nls import PALETTE, palette_lut
        field = np.clip(self.map, 0.0, None)
        reference = float(field.max())
        if reference <= 0.0:
            return np.full(self.map.shape + (3,), 250, dtype=np.uint8)
        db = 10.0 * np.log10(np.clip(field / reference, 1e-12, 1.0))
        norm = np.clip((db + floor_db) / floor_db, 0.0, 1.0)
        return palette_lut(PALETTE, gamma=1.0)[(norm * 255.0).astype(np.uint8)]

def _rhs_dfg(a1, a2, a3, kappa, detune, z):
    """Difference frequency: one w1 photon splits into w2 + w3 (w1 = w2 + w3)."""
    up = 1j * kappa * np.exp(1j * detune * z)
    down = 1j * kappa * np.exp(-1j * detune * z)
    return up * a2 * a3, down * a1 * np.conj(a3), down * a1 * np.conj(a2)


def propagate_dfg(delta_k, length=2.0, samples=400, kappa=1.0,
                  seed1=1.0, seed3=0.5):
    """Integrate the DFG branch; returns (a1, a2, a3, history of |a2|^2)."""
    detune = np.asarray(delta_k, dtype=float)
    dz = length / float(samples)
    a1 = np.full(detune.shape, complex(seed1))
    a2 = np.zeros(detune.shape, dtype=np.complex128)
    a3 = np.full(detune.shape, complex(seed3))
    history = [np.abs(a2) ** 2]
    z = 0.0
    for _ in range(int(samples)):
        b = _rhs_dfg(a1, a2, a3, kappa, detune, z)
        c = _rhs_dfg(a1 + 0.5 * dz * b[0], a2 + 0.5 * dz * b[1], a3 + 0.5 * dz * b[2],
                     kappa, detune, z + 0.5 * dz)
        d = _rhs_dfg(a1 + 0.5 * dz * c[0], a2 + 0.5 * dz * c[1], a3 + 0.5 * dz * c[2],
                     kappa, detune, z + 0.5 * dz)
        e = _rhs_dfg(a1 + dz * d[0], a2 + dz * d[1], a3 + dz * d[2],
                     kappa, detune, z + dz)
        a1 = a1 + dz * (b[0] + 2.0 * c[0] + 2.0 * d[0] + e[0]) / 6.0
        a2 = a2 + dz * (b[1] + 2.0 * c[1] + 2.0 * d[1] + e[1]) / 6.0
        a3 = a3 + dz * (b[2] + 2.0 * c[2] + 2.0 * d[2] + e[2]) / 6.0
        z += dz
        history.append(np.abs(a2) ** 2)
    return a1, a2, a3, np.array(history)

def _rhs_fwm(a3, a4, kappa, pump, detune, z):
    """Two pumps (undepleted) plus probe a3 and conjugate a4.

    dA3/dz = i kappa (|A1|^2 + |A2|^2) A3 + i kappa A1 A2 A4* e^{+i dk z}
    dA4/dz = i kappa (|A1|^2 + |A2|^2) A4 + i kappa A1 A2 A3* e^{+i dk z}
    """
    shift = 1j * kappa * (2.0 * pump * pump)
    coupling = 1j * kappa * pump * pump * np.exp(1j * detune * z)
    return shift * a3 + coupling * np.conj(a4), shift * a4 + coupling * np.conj(a3)


def fwm_conjugate(delta_k, length=2.0, samples=200, kappa=1.0, pump=0.6,
                  seed=_FWM_SEED):
    """Conjugate amplitude |A4(L)| / |A3(0)| when only the probe is seeded.

    The undepleted pump supplies energy, so the squared ratio can exceed 1:
    the conserved quantity of this two-mode system is |A3|^2 - |A4|^2, not
    the sum.  It is *not* the parametric amplitude gain either: at zero
    mismatch the XPM term (2*kappa*P^2) cancels the coupling (kappa*P^2), so
    the probe gain only slightly exceeds 1.  Seeding A4 with seed*1e-3 and
    dividing by it -- the old behaviour -- produced a seed-dependent "gain"
    in the hundreds.
    """
    detune = np.asarray(delta_k, dtype=float)
    dz = length / float(samples)
    a3 = np.full(detune.shape, complex(seed))
    a4 = np.zeros(detune.shape, dtype=np.complex128)
    z = 0.0
    for _ in range(int(samples)):
        b3, b4 = _rhs_fwm(a3, a4, kappa, pump, detune, z)
        c3, c4 = _rhs_fwm(a3 + 0.5 * dz * b3, a4 + 0.5 * dz * b4, kappa, pump,
                          detune, z + 0.5 * dz)
        d3, d4 = _rhs_fwm(a3 + 0.5 * dz * c3, a4 + 0.5 * dz * c4, kappa, pump,
                          detune, z + 0.5 * dz)
        e3, e4 = _rhs_fwm(a3 + dz * d3, a4 + dz * d4, kappa, pump, detune, z + dz)
        a3 = a3 + dz * (b3 + 2.0 * c3 + 2.0 * d3 + e3) / 6.0
        a4 = a4 + dz * (b4 + 2.0 * c4 + 2.0 * d4 + e4) / 6.0
        z += dz
    return np.abs(a4) / seed

def propagate_fwm(delta_k, length=2.0, samples=200, kappa=1.0, pump=0.6,
                  seed=_FWM_SEED):
    """Same as fwm_conjugate but keeps |A4|^2 at every step (for the map)."""
    detune = np.asarray(delta_k, dtype=float)
    dz = length / float(samples)
    a3 = np.full(detune.shape, complex(seed))
    a4 = np.zeros(detune.shape, dtype=np.complex128)
    history = [np.abs(a4) ** 2]
    z = 0.0
    for _ in range(int(samples)):
        b3, b4 = _rhs_fwm(a3, a4, kappa, pump, detune, z)
        c3, c4 = _rhs_fwm(a3 + 0.5 * dz * b3, a4 + 0.5 * dz * b4, kappa, pump,
                          detune, z + 0.5 * dz)
        d3, d4 = _rhs_fwm(a3 + 0.5 * dz * c3, a4 + 0.5 * dz * c4, kappa, pump,
                          detune, z + 0.5 * dz)
        e3, e4 = _rhs_fwm(a3 + dz * d3, a4 + dz * d4, kappa, pump, detune, z + dz)
        a3 = a3 + dz * (b3 + 2.0 * c3 + 2.0 * d3 + e3) / 6.0
        a4 = a4 + dz * (b4 + 2.0 * c4 + 2.0 * d4 + e4) / 6.0
        z += dz
        history.append(np.abs(a4) ** 2)
    return a3, a4, np.array(history)

class PulseSHG:
    """SHG of a pulse: dispersion, group-velocity walk-off and pump depletion.

    The nonlinear coupling is integrated with RK4 at the stage times; the
    linear dispersion/walk-off is a symmetric half step before and after.
    """

    def __init__(self, points=256, window=8.0, length=1.0, steps=120,
                 kappa=1.0, delta_k=0.0, walk=0.0, beta1=0.05, beta2=0.10,
                 gamma=0.0):
        self.n = int(points)
        self.window = float(window)
        self.dt = self.window / self.n
        self.length = float(length)
        self.steps = int(steps)
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.delta_k = float(delta_k)
        self.walk = float(walk)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.dz = self.length / self.steps
        self.t = (np.arange(self.n) - self.n // 2) * self.dt
        self.omega = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dt)
        self.reset()

    def reset(self, width=1.2, amplitude=1.0):
        self.a1 = amplitude * np.exp(-self.t ** 2 / (2.0 * width ** 2))
        self.a2 = np.zeros(self.n, dtype=np.complex128)
        self.z = 0.0
        self.energy0 = float(np.sum(np.abs(self.a1) ** 2))
        self.history = [np.abs(self.a2) ** 2]

    def _dispersion(self, beta):
        return np.exp(-0.5j * beta * self.omega ** 2 * self.dz)

    def _linear_half(self, half):
        lin1 = np.exp(-0.5j * self.beta1 * self.omega ** 2 * half)
        lin2 = (np.exp(-0.5j * self.beta2 * self.omega ** 2 * half)
                * np.exp(1j * self.walk * self.omega * half))
        self.a1 = np.fft.ifft(np.fft.fft(self.a1) * lin1)
        self.a2 = np.fft.ifft(np.fft.fft(self.a2) * lin2)

    def _src(self, a1, a2, z):
        phase = np.exp(-1j * self.delta_k * z)
        src1 = 1j * self.kappa * a2 * np.conj(a1) * np.conj(phase)
        src2 = 0.5j * self.kappa * a1 * a1 * phase
        if self.gamma:
            i1 = np.abs(a1) ** 2
            i2 = np.abs(a2) ** 2
            src1 = src1 + 1j * self.gamma * (i1 + 2.0 * i2) * a1
            src2 = src2 + 1j * self.gamma * (2.0 * i1 + i2) * a2
        return src1, src2

    def step(self, count=1):
        h = self.dz
        for _ in range(int(count)):
            self._linear_half(0.5 * h)
            a1, a2 = self.a1, self.a2
            k1 = self._src(a1, a2, self.z)
            k2 = self._src(a1 + 0.5 * h * k1[0], a2 + 0.5 * h * k1[1],
                           self.z + 0.5 * h)
            k3 = self._src(a1 + 0.5 * h * k2[0], a2 + 0.5 * h * k2[1],
                           self.z + 0.5 * h)
            k4 = self._src(a1 + h * k3[0], a2 + h * k3[1], self.z + h)
            self.a1 = a1 + (h / 6.0) * (k1[0] + 2.0 * k2[0]
                                        + 2.0 * k3[0] + k4[0])
            self.a2 = a2 + (h / 6.0) * (k1[1] + 2.0 * k2[1]
                                        + 2.0 * k3[1] + k4[1])
            self._linear_half(0.5 * h)
            self.z += h
            self.history.append(np.abs(self.a2) ** 2)
        return self.a2

    def map(self):
        """|A2(t)|^2 at every step: rows are z, columns are time."""
        return np.array(self.history)

    def efficiency(self):
        """Converted energy fraction 2*sum|a2|^2 / N0, always in 0..1.

        The old ratio divided by the *instantaneous* pump, which shrinks as
        the pump depletes; at L=3 it printed 265% "conversion".
        """
        converted = 2.0 * float(np.sum(np.abs(self.a2) ** 2))
        return float(min(converted / max(self.energy0, 1e-30), 1.0))

    def shift(self):
        """Mean time offset of the harmonic relative to the pump (walk-off)."""
        i2 = np.abs(self.a2) ** 2
        total = float(np.sum(i2))
        return float(np.sum(i2 * self.t) / total) if total > 0 else 0.0

def cascaded_phase_shift(kappa=1.0, detune=40.0, length=2.0, pump=1.0,
                         samples=400):
    """Effective chi-3 from a badly phase-matched chi-2: the pump gets a phase.

    For large dk the harmonic never builds up, but it still acts back on the
    fundamental, leaving a Kerr-like phase shift dphi = -(kappa^2/dk) * I * L.
    This is the second face of the multi-mode story: the same crystal is chi-2
    locally and chi-3 effectively.
    """
    a1, a2, _ = propagate(np.array([float(detune)]), length=length,
                          samples=samples, kappa=kappa, amplitude=pump)
    return float(-np.angle(a1[0])), float(np.abs(a2[0]) ** 2)
