# -*- coding: utf-8 -*-
"""Temporal nonlinear Schrodinger equation: self-phase modulation and solitons.

    i dA/dz + 1/2 beta2 d^2A/dt^2 + gamma |A|^2 A = 0

Sign convention: beta2 > 0 in this equation means anomalous dispersion in the
usual fibre convention (where the equation is i A_z = (beta2/2) A_tt - gamma
|A|^2 A).  With beta2 = +1, gamma = 1, a sech pulse A0 sech(t/T0) is exactly
the N-soliton when A0 T0 = N (since N^2 = gamma P0 T0^2 / |beta2|): N = 1
propagates unchanged, N = 2 breathes with period pi/2, and the spectrum
broadens through self-phase modulation as N grows.

Spatial and temporal NLSE are the same equation with the transverse coordinate
replaced by (retarded) time, so this module reuses the palette and split-step
ideas of nls.py.

The optional Raman term uses the delayed response.  With the
e^{+i(kz - omega t)} convention used here, its effective nonlinear response is

    N = I + f_R (I - h_R * I)

so that the measured self-frequency shift is red for f_R > 0.  Equivalently
R_eff = (1 + f_R) delta(t) - f_R h_R(t); this is the sign convention paired
with the +i gamma N A term below.  h_R is the standard damped-sine response
(tau1, tau2).

Self-steepening is the conservative term on the left-hand side,

    i A_z + ... + gamma N A - i gamma s d_t(|A|^2 A) = 0,
    A_z = i gamma N A + gamma s d_t(|A|^2 A).

With either enabled the nonlinear step is RK4; without them the original fast
split-step is used unchanged.
"""
from __future__ import annotations

import numpy as np

from support.physics.nls import PALETTE, palette_lut


class TemporalNLSE:
    """One transverse dimension is time; the marching direction is distance z."""

    def __init__(self, points=512, window=16.0, beta2=1.0, gamma=1.0,
                 dz=0.02, rows=512, raman=0.0, self_steepening=0.0,
                 tau1=0.2, tau2=0.6, backend="numpy"):
        self.n = int(points)
        self.window = float(window)
        self.dt = self.window / self.n
        self.beta2 = float(beta2)
        self.gamma = float(gamma)
        self.dz = float(dz)
        # 拉曼延迟响应所占比例 f_R；0 关闭。
        self.raman = float(raman)
        self.self_steepening = float(self_steepening)
        self.tau1 = float(tau1)
        self.tau2 = float(tau2)
        self._raman_H = None
        self.rows = int(rows)
        self.t = (np.arange(self.n) - self.n // 2) * self.dt
        omega = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dt)
        self.omega = omega
        self._dispersion = np.exp(-0.5j * self.beta2 * omega ** 2 * self.dz)
        self.field = np.zeros(self.n, dtype=np.complex128)
        # 预分配的水落图缓冲：新行从底部进，旧行整体上移（比每帧重建便宜）
        self._buffer = np.zeros((self.rows, self.n))
        self.filled = 0
        self.steps = 0
        self.backend = backend
        self._torch = None
        self._torch_warm = False
        self._torch_device = None
        self._torch_disp = None
        self._torch_disp_dz = None
        self._torch_H = None
        self._torch_half = None
        self.reset(2.0, 1.0)

    # ---------- 可选 torch 后端 ----------
    @property
    def torch_ready(self):
        return self._torch is not None and self._torch_warm

    def enable_torch(self, device=None):
        if self._torch is not None:
            self.backend = "torch"
            return True
        try:
            import torch
        except ImportError:
            return False
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self.backend = "torch"
        self._torch_device = torch.device(device)
        self._torch_disp = None
        self._torch_disp_dz = None
        self._torch_warm = False
        return True

    def warm_torch(self):
        """后台预热 1D cuFFT / elementwise kernel，避免切换瞬间卡 UI。"""
        if self._torch is None:
            return False
        torch = self._torch
        dummy = torch.zeros(self.n, dtype=torch.complex128,
                            device=self._torch_device)
        if self.raman or self.self_steepening:
            self._torch_step_rk4(dummy, 1, push=False)
        else:
            self._torch_advance(dummy, 1, push=False)
        if self._torch_device.type == "cuda":
            torch.cuda.synchronize(self._torch_device)
        self._torch_warm = True
        return True

    def _torch_raman_H(self):
        if self._torch_H is None:
            self._torch_H = self._torch.as_tensor(
                self._raman_kernel(), dtype=self._torch.complex128,
                device=self._torch_device)
        return self._torch_H

    def _torch_half_lin(self):
        if self._torch_half is None:
            self._torch_half = self._torch.as_tensor(
                np.exp(-0.5j * self.beta2 * self.omega ** 2 * self.dz),
                dtype=self._torch.complex128, device=self._torch_device)
        return self._torch_half

    def _torch_nonlinear_derivative(self, field):
        torch = self._torch
        intensity = field.abs() ** 2
        if self.raman:
            delayed = torch.fft.ifft(
                torch.fft.fft(intensity) * self._torch_raman_H()).real
            response = intensity + self.raman * (intensity - delayed)
        else:
            response = intensity
        derivative = 1j * self.gamma * response * field
        if self.self_steepening:
            omega = torch.as_tensor(self.omega, dtype=torch.float64,
                                    device=self._torch_device)
            steep = torch.fft.ifft(
                1j * omega * torch.fft.fft(intensity * field))
            derivative = derivative + self.gamma * self.self_steepening * steep
        return derivative

    def _torch_step_rk4(self, field, count, push=True):
        torch = self._torch
        half = self._torch_half_lin()
        h = self.dz
        for _ in range(int(count)):
            field = torch.fft.ifft(torch.fft.fft(field) * half)
            k1 = self._torch_nonlinear_derivative(field)
            k2 = self._torch_nonlinear_derivative(field + 0.5 * h * k1)
            k3 = self._torch_nonlinear_derivative(field + 0.5 * h * k2)
            k4 = self._torch_nonlinear_derivative(field + h * k3)
            field = field + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            field = torch.fft.ifft(torch.fft.fft(field) * half)
            if push:
                self._push((field.abs() ** 2).detach().cpu().numpy())
        return field

    def _torch_dispersion(self):
        if self._torch_disp is None or self._torch_disp_dz != self.dz:
            self._torch_disp = self._torch.as_tensor(
                self._dispersion, dtype=self._torch.complex128,
                device=self._torch_device,
            )
            self._torch_disp_dz = self.dz
        return self._torch_disp

    def _torch_advance(self, field, count, push=True):
        torch = self._torch
        dispersion = self._torch_dispersion()
        half = 0.5 * self.gamma * self.dz
        for _ in range(int(count)):
            intensity = field.abs() ** 2
            theta = half * intensity
            field = field * (torch.cos(theta) + 1j * torch.sin(theta))
            field = torch.fft.ifft(torch.fft.fft(field) * dispersion)
            intensity = field.abs() ** 2
            theta = half * intensity
            field = field * (torch.cos(theta) + 1j * torch.sin(theta))
            if push:
                self._push(intensity.detach().cpu().numpy())
        return field

    def _step_torch(self, count):
        torch = self._torch
        field = torch.as_tensor(self.field, dtype=torch.complex128,
                                device=self._torch_device)
        field = self._torch_advance(field, count, push=True)
        self.field = field.detach().cpu().numpy().astype(np.complex128, copy=False)
        self.steps += int(count)
        return self.field

    # ---------- 初始条件 ----------
    def reset(self, order=2.0, width=1.0):
        """sech pulse with soliton order N = `order`: A0 = N / T0.

        The N-soliton condition is N^2 = gamma P0 T0^2 / |beta2|, so with
        beta2 = gamma = 1 the peak amplitude must be N / T0.  Using A0 = N
        makes the slider lie whenever T0 != 1.
        """
        width = max(float(width), 0.1)
        amplitude = float(order) / width
        self.field = (amplitude / np.cosh(self.t / width)).astype(np.complex128)
        self.steps = 0
        self._buffer[:] = 0.0
        self.filled = 0
        self._push(self.intensity())
        return self.field

    # ---------- 推进 ----------
    def step(self, count=1):
        if self.backend == "torch" and self.torch_ready:
            if self.raman or self.self_steepening:
                field = self._torch.as_tensor(
                    self.field, dtype=self._torch.complex128,
                    device=self._torch_device)
                field = self._torch_step_rk4(field, count, push=True)
                self.field = field.detach().cpu().numpy().astype(
                    np.complex128, copy=False)
                self.steps += int(count)
                return self.field
            return self._step_torch(count)
        return self._step_numpy(count)

    def _raman_kernel(self):
        if self._raman_H is None:
            tau = np.arange(self.n) * self.dt
            h = ((self.tau1 ** 2 + self.tau2 ** 2)
                 / (self.tau1 * self.tau2 ** 2)
                 * np.exp(-tau / self.tau2) * np.sin(tau / self.tau1))
            h[0] = 0.0
            h *= self.dt
            h /= max(float(np.sum(h)), 1e-30)
            self._raman_H = np.fft.fft(h)
        return self._raman_H

    def _nonlinear_derivative(self, field):
        intensity = np.abs(field) ** 2
        if self.raman:
            delayed = np.fft.ifft(
                np.fft.fft(intensity) * self._raman_kernel()).real
            # For e^{+i(kz-omega t)} this sign gives the measured red Raman
            # self-frequency shift; see the module docstring for R_eff.
            response = (intensity
                        + self.raman * (intensity - delayed))
        else:
            response = intensity
        derivative = 1j * self.gamma * response * field
        if self.self_steepening:
            steep = np.fft.ifft(
                (1j * self.omega) * np.fft.fft(intensity * field))
            derivative = derivative + self.gamma * self.self_steepening * steep
        return derivative

    def _step_numpy(self, count=1):
        if self.raman or self.self_steepening:
            return self._step_numpy_rk4(count)
        field = self.field
        half = 0.5 * self.gamma * self.dz
        for _ in range(int(count)):
            intensity = np.abs(field) ** 2
            theta = half * intensity
            field = field * (np.cos(theta) + 1j * np.sin(theta))
            field = np.fft.ifft(np.fft.fft(field) * self._dispersion)
            intensity = np.abs(field) ** 2
            theta = half * intensity
            field = field * (np.cos(theta) + 1j * np.sin(theta))
            self._push(intensity)
        self.field = field
        self.steps += int(count)
        return field

    def _step_numpy_rk4(self, count=1):
        field = self.field
        half_lin = np.exp(-0.5j * self.beta2 * self.omega ** 2 * self.dz)
        h = self.dz
        for _ in range(int(count)):
            field = np.fft.ifft(np.fft.fft(field) * half_lin)
            k1 = self._nonlinear_derivative(field)
            k2 = self._nonlinear_derivative(field + 0.5 * h * k1)
            k3 = self._nonlinear_derivative(field + 0.5 * h * k2)
            k4 = self._nonlinear_derivative(field + h * k3)
            field = field + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            field = np.fft.ifft(np.fft.fft(field) * half_lin)
            self._push(np.abs(field) ** 2)
        self.field = field
        self.steps += int(count)
        return field

    # ---------- 观测量 ----------
    def intensity(self):
        return np.abs(self.field) ** 2

    def energy(self):
        return float(np.sum(self.intensity()) * self.dt)

    def peak(self):
        return float(np.max(self.intensity()))

    def width(self):
        """RMS width in time."""
        intensity = self.intensity()
        total = float(intensity.sum())
        if total <= 0.0:
            return 0.0
        return float(np.sqrt(np.sum(intensity * self.t ** 2) / total))

    def spectrum_power(self):
        """|FFT|^2, fftshift'ed so omega = 0 sits in the middle."""
        return np.abs(np.fft.fftshift(np.fft.fft(self.field))) ** 2

    def spectral_width(self):
        """RMS width in frequency: the number SPM pushes up."""
        power = self.spectrum_power()
        shifted = np.fft.fftshift(self.omega)
        total = float(power.sum())
        if total <= 0.0:
            return 0.0
        return float(np.sqrt(np.sum(power * shifted ** 2) / total))

    def spectrum_db(self, floor_db=40.0):
        """Normalised dB spectrum in [0, 1], ready to plot."""
        power = self.spectrum_power()
        reference = float(power.max())
        if reference <= 0.0:
            return np.zeros_like(power)
        db = 10.0 * np.log10(np.clip(power / reference, 1e-12, 1.0))
        return np.clip((db + floor_db) / floor_db, 0.0, 1.0)

    # ---------- 渲染 ----------
    def _push(self, row):
        if self.filled < self.rows:
            self._buffer[self.filled] = row
            self.filled += 1
        else:
            self._buffer[:-1] = self._buffer[1:]
            self._buffer[-1] = row

    def waterfall(self):
        """(rows, points) image of |A|^2(t) while z advances, oldest on top."""
        if self.filled < self.rows:
            buffer = np.zeros((self.rows, self.n))
            buffer[self.rows - self.filled:] = self._buffer[:self.filled]
            return buffer
        return self._buffer

    def render_waterfall(self, palette=PALETTE, percentile=99.0):
        field = self.waterfall()
        reference = float(np.percentile(field[::4, ::4], percentile))
        if reference <= 0.0:
            reference = float(field.max()) or 1.0
        ratio = np.clip(field / reference, 0.0, 1.0)
        index = (ratio * 255.0).astype(np.uint8)
        return palette_lut(palette, gamma=0.75)[index]