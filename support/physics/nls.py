# -*- coding: utf-8 -*-
"""Focusing 2D nonlinear Schrodinger equation (cubic NLSE).

    i psi_t = -1/2 laplacian(psi) - F(|psi|^2) psi + V(x,y) psi

F is selected by `model`: saturable 1/(1+I/Is) by default, pure Kerr F=I,
cubic-quintic F=I(1-kappa I) (negative beyond 1/kappa), plus two absorbing
variants.  V is an optional real external potential (optical lattice).
Solved with the split-step Fourier method: the nonlinearity and V are a half
step in real space, the dispersion is a full step in k space.  Splitting keeps
the total power exactly for the lossless models (the tests check it), which
matters because the whole point of the demo is the competition between
diffraction and focusing.

Above a critical power the beam stops spreading and collapses; a wide noisy
beam instead develops a field of filaments (modulational instability), and a
vortex of charge m breaks into m filaments.  All three are the same equation.
"""
from __future__ import annotations

import numpy as np

# 单一色阶：墨青，从纸白到近黑的深蓝，和 Connection 的取色一致。
PALETTE = "墨青"
PALETTES = {
    PALETTE: (
        (0.00, (250, 248, 242)),
        (0.18, (208, 224, 226)),
        (0.42, (126, 178, 186)),
        (0.68, (48, 112, 130)),
        (1.00, (12, 32, 44)),
    ),
    # 倍频用紫，和基频的墨青分开；最深一档也不是近黑，避免整块发黑。
    "紫": (
        (0.00, (250, 248, 242)),
        (0.20, (236, 226, 250)),
        (0.45, (202, 172, 240)),
        (0.70, (152, 102, 216)),
        (1.00, (92, 42, 160)),
    ),
}

PRESETS = ("单束", "涡旋", "双束", "噪声海")

# 几种非线性模型：纯 Kerr、共振介质的可饱和响应，与真实玻璃里的 χ⁽⁵⁾ 修正。
# 注意“阶”数的是场：χ⁽³⁾ 给 n₂I（∝I，Kerr），χ⁽⁵⁾ 给 n₄I²（∝I²）；
# 写成一阶一阶相加就是 n₂I + n₄I² = n₂I (1 − κI)，κ = −n₄/n₂。
MODELS = ("饱和", "纯 Kerr", "立方-五次", "双光子吸收", "饱和吸收")


_LUTS = {}


def palette_lut(palette=PALETTE, gamma=1.0):
    """256-entry RGB lookup table for a palette (built once per palette).

    `gamma` bakes a display curve into the table, so callers can map a
    normalised field with one multiply instead of an elementwise power.
    """
    key = (palette, round(float(gamma), 4))
    table = _LUTS.get(key)
    if table is None:
        stops = PALETTES.get(palette, PALETTES[PALETTE])
        positions = np.array([p for p, _ in stops], dtype=float)
        colours = np.array([c for _, c in stops], dtype=float) / 255.0
        ramp = np.linspace(0.0, 1.0, 256) ** max(float(gamma), 1e-3)
        table = np.stack(
            [np.interp(ramp, positions, colours[:, channel]) for channel in range(3)],
            axis=1,
        )
        table = np.clip(table * 255.0, 0, 255).astype(np.uint8)
        _LUTS[key] = table
    return table


def apply_palette(values, palette=PALETTE, log=False, gamma=0.7, percentile=99.5,
                  floor_db=30.0):
    """Map a non-negative field to uint8 RGB through a paper-ish ramp.

    Scaling uses a high percentile rather than the maximum: a collapsing
    spike is orders of magnitude brighter than the filaments around it and
    would otherwise flatten everything else to paper white.

    `log=True` switches to a fixed dB window (`floor_db` deep) instead of a
    linear ramp, which is what makes faint radiation rings visible.
    """
    field = np.asarray(values, dtype=float)
    field = np.clip(field, 0.0, None)
    if field.size == 0:
        return np.zeros(field.shape + (3,), dtype=np.uint8)
    # 参考量取高分位（抽样后再算，省掉一次全量排序）
    sample = field[::4, ::4]
    reference = float(np.percentile(sample, percentile))
    if reference <= 0.0:
        reference = float(field.max())
    if reference <= 0.0:
        height, width = field.shape
        return np.full((height, width, 3), PALETTES[palette][0][1], dtype=np.uint8)
    if log:
        # dB 窗口：把主瓣外的辐射环压进可见范围（默认 60 dB）
        ratio = np.clip(field / reference, 1e-12, 1.0)
        db = 10.0 * np.log10(ratio)
        norm = np.clip((db + floor_db) / floor_db, 0.0, 1.0)
    else:
        norm = np.clip(field / reference, 0.0, 1.0) ** gamma
    index = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    return palette_lut(palette)[index]


class NLSE:
    """Periodic box, complex field, split-step Fourier time stepping."""

    def __init__(self, size=192, extent=32.0, dt=0.02, seed=7, saturation=60.0,
                 model="饱和", kappa=0.02, two_photon=0.0, saturable_loss=0.0,
                 backend="numpy", potential=None):
        self.n = int(size)
        self.extent = float(extent)
        self.dx = self.extent / self.n
        self.dt = float(dt)
        self.seed = int(seed)
        # 可饱和非线性：二维立方 NLSE 的坍缩在数学上是奇异的，纯 |psi|^2
        # 项会在网格尺度上炸开；带饱和项既保持物理图像，又让亮点停在可分辨
        # 的尺度上（对应非线性介质里的饱和效应）。
        self.saturation = float(saturation)
        # κ = −n₄/n₂：把 n₂I + n₄I² 因式分解成 n₂I(1 − κI)，
        # 好处是响应因子 1−κI 直接可见，零点落在 I = 1/κ。
        # 注意 κ 是“每单位强度”的量，所以 I 用的是裸强度（不做归一化）。
        self.model = model
        self.kappa = float(kappa)
        # 双光子吸收系数（imaginary chi-3）：只在模型选到它时才生效
        self.two_photon = float(two_photon)
        # 饱和吸收系数：越亮越透明（α = α₀/(1+I/Is)），与双光子吸收相反
        self.saturable_loss = float(saturable_loss)
        self.x = (np.arange(self.n) - self.n // 2) * self.dx
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="xy")
        wave = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
        kx, ky = np.meshgrid(wave, wave, indexing="xy")
        self.K2 = kx ** 2 + ky ** 2
        self._psi = np.zeros((self.n, self.n), dtype=np.complex128)
        self._torch_psi = None
        self._psi_dirty = False
        self._intensity_cache = None
        self._dispersion = None
        self._dispersion_dt = None
        # torch 后端是可选的：默认 NumPy；enable_torch() 之后 step() 走 GPU FFT。
        # 状态仍以 NumPy 的 self.psi 为准，每步只做一次 H2D/D2H 往返
        # （192² complex128 约 0.6 MB，实测远小于 NumPy FFT 的收益）。
        self.backend = backend
        self._torch = None
        self._torch_warm = False
        self._torch_device = None
        self._torch_disp = None
        self._torch_disp_dt = None
        # 外部势 V(x,y)：i psi_t = ... + V psi；只以 exp(-i V dt) 进入实空间半步。
        self.potential = None
        self._torch_potential = None
        if potential is not None:
            self.set_potential(potential)
        self.steps = 0
        self.reset("单束", 0.6, 0.01)

    # ---------- 可选 torch 后端 ----------
    @property
    def torch_ready(self):
        """True only after warm_torch(): the first UI step must not compile plans."""
        return self._torch is not None and self._torch_warm

    @property
    def psi(self):
        """NumPy view of the field; syncs from GPU only when it is dirty."""
        if self._torch_psi is not None and self._psi_dirty:
            self._psi = self._torch_psi.detach().cpu().numpy().astype(
                np.complex128, copy=False)
            self._psi_dirty = False
        return self._psi

    @psi.setter
    def psi(self, value):
        self._psi = np.asarray(value, dtype=np.complex128)
        self._torch_psi = None
        self._psi_dirty = False
        self._intensity_cache = None

    def enable_torch(self, device=None):
        """启用 torch FFT 后端；没有 torch 时保持 NumPy，返回是否成功。

        成功时同时把 backend 切到 "torch"：否则「先构造、后 enable_torch」的
        调用会静默留在 CPU（step() 检查的是 self.backend == "torch"）。
        """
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
        self._torch_disp_dt = None
        self._torch_warm = False
        self._torch_lut = None
        self._torch_lut_key = None
        return True

    def warm_torch(self):
        """在后台线程把 cuFFT plan / CUDA kernel 预热掉，避免切换瞬间卡 UI。

        用同尺寸的 zeros 跑一个完整子步（结果丢弃）；不碰 self._psi，
        因此主线程这期间仍可安全地走 NumPy。
        """
        if self._torch is None:
            return False
        torch = self._torch
        dummy = torch.zeros((self.n, self.n), dtype=torch.complex128,
                            device=self._torch_device)
        self._torch_advance(dummy, 1)
        if self._torch_device.type == "cuda":
            torch.cuda.synchronize(self._torch_device)
        self._torch_warm = True
        return True

    def _torch_dispersion(self):
        if self._torch_disp is None or self._torch_disp_dt != self.dt:
            self._torch_disp = self._torch.as_tensor(
                self.dispersion_operator(), dtype=self._torch.complex128,
                device=self._torch_device,
            )
            self._torch_disp_dt = self.dt
        return self._torch_disp

    def _response_torch(self, intensity):
        torch = self._torch
        if self.model == "纯 Kerr":
            return torch.ones_like(intensity)
        if self.model == "立方-五次":
            # F(I) = I(1 - kappa I)；I > 1/kappa 时转成自散焦，下限 -1 只为数值稳定。
            return torch.clamp(1.0 - self.kappa * intensity, -1.0, 1.0)
        return 1.0 / (1.0 + intensity / self.saturation)

    def _torch_advance(self, psi, count):
        torch = self._torch
        dispersion = self._torch_dispersion()
        half = 0.5 * self.dt
        potential = None
        if self.potential is not None:
            if self._torch_potential is None:
                self._torch_potential = torch.as_tensor(
                    self.potential, dtype=torch.float64,
                    device=self._torch_device)
            potential = self._torch_potential

        def half_step(psi):
            intensity = psi.abs() ** 2
            theta = half * intensity * self._response_torch(intensity)
            if potential is not None:
                theta = theta - half * potential
            psi = psi * (torch.cos(theta) + 1j * torch.sin(theta))
            if self.two_photon:
                psi = psi * torch.exp(-0.5 * self.two_photon * half * intensity)
            if self.saturable_loss:
                psi = psi * torch.exp(
                    -0.5 * half * self.saturable_loss
                    / (1.0 + intensity / (0.02 * self.saturation))
                )
            return psi

        for _ in range(int(count)):
            psi = half_step(psi)
            psi = torch.fft.ifft2(torch.fft.fft2(psi) * dispersion)
            psi = half_step(psi)
        return psi

    def _step_torch(self, count):
        torch = self._torch
        if self._torch_psi is None:
            self._torch_psi = torch.as_tensor(
                self._psi, dtype=torch.complex128, device=self._torch_device)
        self._torch_psi = self._torch_advance(self._torch_psi, count)
        self._psi_dirty = True
        self._intensity_cache = None
        self.steps += int(count)
        return None

    # ---------- 初始条件 ----------
    def set_potential(self, potential):
        """Install a real external potential V(x,y), or None to remove it."""
        if potential is None:
            self.potential = None
            self._torch_potential = None
            return
        array = np.asarray(potential, dtype=float)
        if array.shape != (self.n, self.n):
            raise ValueError(
                "potential must have shape (%d, %d)" % (self.n, self.n))
        self.potential = array
        self._torch_potential = None

    def reset(self, preset="单束", amplitude=0.6, noise=0.01):
        r2 = self.X ** 2 + self.Y ** 2
        rng = np.random.default_rng(self.seed)
        amp = float(amplitude)
        if preset == "单束":
            width = 2.0
            field = amp * np.exp(-r2 / (2.0 * width ** 2))
        elif preset == "涡旋":
            width, charge = 2.6, 3
            radius = np.sqrt(r2) + 1e-12
            theta = np.arctan2(self.Y, self.X)
            field = (amp * (radius / width) ** charge
                     * np.exp(-r2 / (2.0 * width ** 2))
                     * np.exp(1j * charge * theta))
        elif preset == "双束":
            width, kick = 1.5, 0.9
            left = amp * np.exp(-((self.X + 5.0) ** 2 + self.Y ** 2) / (2 * width ** 2))
            right = amp * np.exp(-((self.X - 5.0) ** 2 + self.Y ** 2) / (2 * width ** 2))
            field = (left * np.exp(1j * kick * self.X)
                     + right * np.exp(-1j * kick * self.X))
        elif preset == "噪声海":
            disc = np.exp(-r2 / (2.0 * 11.0 ** 2))
            field = amp * disc * (1.0 + 0.0j)
        else:
            raise ValueError("unknown preset: " + str(preset))
        peak = float(np.max(np.abs(field)))
        if peak > 0.0:
            field = field * (amp / peak)
        perturb = (rng.normal(size=self.psi.shape) + 1j * rng.normal(size=self.psi.shape))
        field = field * (1.0 + float(noise) * perturb)
        self.psi = field.astype(np.complex128)
        self.steps = 0
        return self.psi

    # ---------- 时间推进 ----------
    def dispersion_operator(self):
        """e^{-i k^2 dt / 2}, cached: it only changes when dt does."""
        if self._dispersion is None or self._dispersion_dt != self.dt:
            self._dispersion = np.exp(-0.5j * self.K2 * self.dt)
            self._dispersion_dt = self.dt
        return self._dispersion

    def response(self, intensity):
        """Effective nonlinear factor: 1 at weak light, smaller when saturated.

        "饱和" is the two-level response 1/(1+I/Is).  "纯 Kerr" is F=I.
        "立方-五次" keeps the expansion one step further: n = n₂I + n₄I²,
        i.e. χ⁽³⁾ plus the χ⁽⁵⁾ correction, factored as n₂I(1 − κI) with
        κ = −n₄/n₂.  Real glasses turn defocusing once κI passes 1; the
        factor is allowed to go negative (floor -1 for numerical stability).
        """
        intensity = np.asarray(intensity, dtype=float)
        if self.model == "纯 Kerr":
            return np.ones_like(intensity)
        if self.model == "立方-五次":
            return np.clip(1.0 - self.kappa * intensity, -1.0, 1.0)
        return 1.0 / (1.0 + intensity / self.saturation)

    def step(self, count=1):
        """Advance ``count`` Strang steps (torch backend if enabled, else NumPy)."""
        if self.backend == "torch" and self.torch_ready:
            return self._step_torch(count)
        return self._step_numpy(count)

    def _step_numpy(self, count=1):
        """One Strang step: half of the cubic term, all of the dispersion.

        The nonlinear half step is written as cos + i sin instead of
        exp(i theta): numpy spends ~1.4x longer on the complex exponential,
        and the complex absolute value is faster than real^2 + imag^2.
        """
        psi = self.psi
        half = 0.5 * self.dt
        dispersion = self.dispersion_operator()
        potential = self.potential
        for _ in range(int(count)):
            intensity = np.abs(psi) ** 2
            theta = half * intensity * self.response(intensity)
            if potential is not None:
                theta = theta - half * potential
            psi = psi * (np.cos(theta) + 1j * np.sin(theta))
            if self.two_photon:
                # 双光子吸收：dI/dt = -beta I^2，即幅度的指数衰减率 beta I/2
                psi = psi * np.exp(-0.5 * self.two_photon * half * intensity)
            if self.saturable_loss:
                # 饱和吸收：弱光被吸得多、强光几乎透明
                psi = psi * np.exp(
                    -0.5 * half * self.saturable_loss
                    / (1.0 + intensity / (0.02 * self.saturation))
                )
            psi = np.fft.ifft2(np.fft.fft2(psi) * dispersion)
            intensity = np.abs(psi) ** 2
            theta = half * intensity * self.response(intensity)
            if potential is not None:
                theta = theta - half * potential
            psi = psi * (np.cos(theta) + 1j * np.sin(theta))
            if self.two_photon:
                psi = psi * np.exp(-0.5 * self.two_photon * half * intensity)
            if self.saturable_loss:
                psi = psi * np.exp(
                    -0.5 * half * self.saturable_loss
                    / (1.0 + intensity / (0.02 * self.saturation))
                )
        self.psi = psi
        self.steps += int(count)
        return psi

    def add_seed(self, x, y, amplitude=0.9, width=1.6, phase=0.0):
        """Drop one more Gaussian beam into the running field."""
        envelope = np.exp(-((self.X - x) ** 2 + (self.Y - y) ** 2) / (2.0 * width ** 2))
        self.psi = self.psi + (amplitude * envelope * np.exp(1j * phase))
        return self.psi

    # ---------- 观测量 ----------
    def intensity(self):
        if self._torch_psi is not None and self._psi_dirty:
            if self._intensity_cache is None:
                self._intensity_cache = (
                    self._torch_psi.abs().pow(2).detach().cpu().numpy()
                )
            return self._intensity_cache
        return np.abs(self._psi) ** 2

    def power(self):
        return float(np.sum(self.intensity()) * self.dx * self.dx)

    def peak(self):
        return float(np.max(self.intensity()))

    def width(self):
        """Second-moment beam radius, a scale-free measure of spreading."""
        intensity = self.intensity()
        total = float(intensity.sum())
        if total <= 0.0:
            return 0.0
        r2 = self.X ** 2 + self.Y ** 2
        return float(np.sqrt(np.sum(intensity * r2) / total))

    def render(self, palette=PALETTE, log=True):
        if self.torch_ready and self._torch_psi is not None:
            try:
                return self._render_torch(palette=palette, log=log)
            except Exception:
                pass
        return apply_palette(self.intensity(), palette=palette, log=log)

    def _render_torch(self, palette=PALETTE, log=True, gamma=0.7,
                      percentile=99.5, floor_db=30.0):
        """GPU palette mapping: no 640² CPU sort/index pass per frame."""
        torch = self._torch
        key = (palette, round(float(gamma), 4))
        if self._torch_lut is None or self._torch_lut_key != key:
            self._torch_lut = torch.as_tensor(
                palette_lut(palette, gamma=gamma), dtype=torch.uint8,
                device=self._torch_device)
            self._torch_lut_key = key
        field = self._torch_psi.abs() ** 2
        sample = field[::4, ::4].flatten()
        k = max(1, min(sample.numel(),
                       int(percentile / 100.0 * (sample.numel() - 1)) + 1))
        reference = torch.kthvalue(sample, k).values
        ref = float(reference)
        if ref <= 0.0:
            ref = float(field.max())
        if ref <= 0.0:
            rgb = torch.full((self.n, self.n, 3),
                             PALETTES[palette][0][1][0], dtype=torch.uint8,
                             device=self._torch_device)
            return rgb.cpu().numpy()
        ratio = torch.clamp(field / ref, min=1e-12, max=1.0)
        if log:
            db = 10.0 * torch.log10(ratio)
            norm = torch.clamp((db + floor_db) / floor_db, 0.0, 1.0)
        else:
            norm = torch.clamp(field / ref, 0.0, 1.0) ** gamma
        index = torch.clamp(norm * 255.0, 0.0, 255.0).to(torch.long)
        rgb = self._torch_lut[index]
        return rgb.cpu().numpy()

    def spectrum(self, floor_db=40.0):
        """|FFT|² in dB relative to the peak, as a float image in [0, 1].

        Modulation instability shows up here as the discrete wavevectors it
        selected; a collapsing beam shows a broad ring.
        """
        power = np.abs(np.fft.fftshift(np.fft.fft2(self.psi))) ** 2
        reference = float(power.max())
        if reference <= 0.0:
            return np.zeros_like(power)
        db = 10.0 * np.log10(np.clip(power / reference, 1e-12, 1.0))
        return np.clip((db + floor_db) / floor_db, 0.0, 1.0)

    def render_spectrum(self, palette=PALETTE, floor_db=40.0):
        norm = self.spectrum(floor_db=floor_db)
        index = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
        return palette_lut(palette)[index]