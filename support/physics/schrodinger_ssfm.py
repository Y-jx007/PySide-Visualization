# -*- coding: utf-8 -*-
"""分裂步傅里叶（Split-Step Fourier）求解二维薛定谔方程。

    i ∂ψ/∂t = (-∇² + V) ψ

外面用一圈镜像把矩形区域铺成 2N×2M 的周期格，再做一次普通 FFT：
奇镜像让墙上的 ψ = 0（Dirichlet），偶镜像让法向导数 = 0（Neumann）。
对盒子的 sin/cos 本征模，这个镜像网格是精确的——动能一步没有任何
色散误差，剩下的只有势能与动能之间的 Strang 分裂（二阶）。

代价是四倍网格；1080×540 的场在 4060 上一对 FFT 仍不到 1 ms。
势能半步在实空间做，所以再陡的壁垒也不会在 k 空间里振铃。

墙落在最外一圈样本之外半格处：Dirichlet 的边界样本并不被强制归零
（零点在墙的线上，不在格点上），Neumann 的边界样本则自动等于邻点。
"""
from __future__ import annotations

import sys
import threading

import numpy as np

DIRICHLET = "dirichlet"
NEUMANN = "neumann"
BOUNDARIES = (DIRICHLET, NEUMANN)
BC_LABELS = {DIRICHLET: "Dirichlet 硬墙", NEUMANN: "Neumann 反射壁"}
BC_CODES = {DIRICHLET: 0, NEUMANN: 1}

# 奇镜像 → 墙上 ψ = 0；偶镜像 → 墙上 ∂ψ/∂n = 0。
_MIRROR = {DIRICHLET: -1.0, NEUMANN: 1.0}

_torch = None
_torch_attempted = False
_torch_lock = threading.Lock()


def _torch_module():
    """惰性导入 torch：不用 SSFM 的进程不付 2 s 的导入成本。

    后台预热线程和主线程可能同时进来：持锁导入，第二个调用者会等到
    导入结束再拿模块，不会把“正在导入”误判成“没有 torch”。
    """
    global _torch, _torch_attempted
    if _torch_attempted:
        return _torch
    with _torch_lock:
        if not _torch_attempted:
            try:
                import torch as _t
            except ImportError:
                _t = None
            _torch = _t
            _torch_attempted = True
    return _torch


def prefetch_torch():
    """在后台线程里提前导入 torch（只 import，不碰 CUDA 驱动）。

    第一次切到 SSFM 时省掉约 2 s 的导入；CUDA 的初始化留给主线程，
    免得这里跟 Taichi 抢驱动锁。导入期间把 GIL 的切换间隔调小，
    主线程只有一次 ~25 ms 的停顿（默认间隔下约 35 ms）。
    导入完顺手做一次 gc.collect()：torch 导入产生的循环垃圾如果留到之后
    自动回收，会在几秒后来一次 ~100 ms 的卡顿，不如并进这段本来就吵的窗口。
    """
    old = sys.getswitchinterval()
    sys.setswitchinterval(0.001)
    try:
        _torch_module()
        import gc
        gc.collect()
    finally:
        sys.setswitchinterval(old)
    return _torch is not None


class SplitStepSchrodinger:
    """硬墙盒子里的复标量场，Strang 分裂步推进。"""

    def __init__(self, shape, bc=DIRICHLET, dt=0.2, potential=None, use_torch=None):
        if len(shape) != 2:
            raise ValueError("shape 必须是 (nx, ny)")
        self.nx, self.ny = int(shape[0]), int(shape[1])
        if self.nx < 3 or self.ny < 3:
            raise ValueError("网格每个方向至少 3 个格点")
        if bc not in _MIRROR:
            raise ValueError(f"未知边界条件: {bc!r}")
        self.bc = bc
        self.dt = float(dt)
        if not self.dt > 0.0:
            raise ValueError("dt 必须为正")

        mod = _torch_module()
        if use_torch is None:
            try:
                use_torch = bool(mod is not None and mod.cuda.is_available())
            except Exception:            # 驱动/上下文异常时安静回退
                use_torch = False
        self._torch = mod if (use_torch and mod is not None) else None
        self._device = None
        if self._torch is not None:
            self._device = self._torch.device("cuda")
            self._psi = self._torch.zeros(
                (2 * self.nx, 2 * self.ny),
                dtype=self._torch.complex64, device=self._device)
        else:
            self._psi = np.zeros((2 * self.nx, 2 * self.ny), dtype=np.complex128)

        self._potential = None
        self._potential_torch = None
        self._hue_torch = None
        self._half = None
        self._full = None
        self._disp = None
        self._disp_key = None
        self._k2 = None
        self._norm_ref = None
        if potential is not None:
            self.set_potential(potential)
        self._build_dispersion()

    # ---------- 后端信息 ----------
    @property
    def backend(self):
        return "torch" if self._torch is not None else "numpy"

    # ---------- 初始场 ----------
    def set_psi(self, psi):
        """写入物理区域上的 ψ（(nx, ny) 复数数组），并按当前边界镜像展开。"""
        array = np.asarray(psi)
        if array.shape != (self.nx, self.ny):
            raise ValueError(f"ψ 形状应为 {(self.nx, self.ny)}，得到 {array.shape}")
        if self._torch is not None:
            base = self._torch.as_tensor(
                np.ascontiguousarray(array, dtype=np.complex64), device=self._device)
            self._psi = self._mirrored(base, _MIRROR[self.bc])
        else:
            base = np.ascontiguousarray(array, dtype=np.complex128)
            self._psi = self._mirrored(base, _MIRROR[self.bc])
        self._norm_ref = self.norm()

    def psi_block(self):
        """物理区域上的 ψ，返回 complex128 的副本。"""
        if self._torch is not None:
            return self._psi[:self.nx, :self.ny].cpu().numpy().astype(
                np.complex128, copy=True)
        return np.array(self._psi[:self.nx, :self.ny], dtype=np.complex128, copy=True)

    def psi_components(self):
        """(nx, ny, 2) 的 float32 实部/虚部块，供显示纹理使用。"""
        if self._torch is not None:
            block = self._psi[:self.nx, :self.ny].to(self._torch.complex64)
            real_imag = self._torch.view_as_real(block)
            return real_imag.contiguous().cpu().numpy()
        block = self._psi[:self.nx, :self.ny]
        return np.ascontiguousarray(
            np.stack((block.real, block.imag), axis=-1), dtype=np.float32)

    def synchronize(self):
        """Wait for queued GPU work (used by the frame time budget)."""
        if self._torch is not None and self._device.type == "cuda":
            self._torch.cuda.synchronize(self._device)

    def rgba_texture(self, show_potential, hue_lut):
        """Render the SSFM frame on the GPU, returning one packed RGBA array.

        This replaces the Torch-GPU → CPU → Taichi-GPU → CPU path used by
        ``psi_components() + visualize()``.  The only device transfer left is
        the final frame that OpenGL has to upload anyway.
        """
        if self._torch is None:
            return None
        torch = self._torch
        block = self._psi[:self.nx, :self.ny].to(torch.complex64)
        mag = torch.abs(block)
        phase = torch.angle(block)
        lut_size = int(hue_lut.shape[0])
        if self._hue_torch is None or self._hue_torch.shape[0] != lut_size:
            self._hue_torch = torch.as_tensor(
                np.ascontiguousarray(hue_lut, dtype=np.float32),
                device=self._device)
        hue = phase / (2.0 * np.pi)
        idx = (hue * lut_size).to(torch.int64) % lut_size
        rgb = self._hue_torch[idx]
        color = 1.5 * mag.unsqueeze(-1) * rgb
        if show_potential and self._potential_torch is not None:
            color = color + 0.25 * torch.abs(
                self._potential_torch).unsqueeze(-1)
        color = torch.clamp(color, 0.0, 1.0) * 255.0
        r = color[..., 0].to(torch.int64)
        g = color[..., 1].to(torch.int64)
        b = color[..., 2].to(torch.int64)
        packed = r | (g << 8) | (b << 16) | (255 << 24)
        # Taichi's texture is (y, x); OpenGL expects image row order.
        packed = packed.permute(1, 0).contiguous().cpu().numpy()
        return np.ascontiguousarray(packed, dtype=np.uint32)

    def norm(self):
        """∫|ψ|² 的格点和，按 ny² 归一，与应用的显示口径一致。"""
        block = self._psi[:self.nx, :self.ny]
        if self._torch is not None:
            total = (block.real ** 2 + block.imag ** 2).sum().item()
        else:
            total = float((block.real ** 2 + block.imag ** 2).sum())
        return total / (self.ny * self.ny)

    def renormalize(self):
        """把总概率质量拉回 set_psi 时的值。

        精确算术下 SSFM 严格保守；complex64 的 cuFFT 每步仍会丢 ~2e-7，
        跑上几分钟后状态栏的 |ψ|² 会缓慢下滑。这里只修掉这个舍入项，
        物理演化不受影响（缩放因子在 1e-5 量级）。
        """
        reference = self._norm_ref
        if reference is None or reference <= 0.0:
            return
        block = self._psi[:self.nx, :self.ny]
        if self._torch is not None:
            total = (block.real ** 2 + block.imag ** 2).sum().item() / (self.ny * self.ny)
            if total > 0.0:
                self._psi = self._psi * (reference / total) ** 0.5
        else:
            total = float((block.real ** 2 + block.imag ** 2).sum()) / (self.ny * self.ny)
            if total > 0.0:
                self._psi = self._psi * (reference / total) ** 0.5

    def set_bc(self, bc):
        """换边界条件：用当前物理场重新镜像（墙是突然插进去的）。"""
        if bc not in _MIRROR:
            raise ValueError(f"未知边界条件: {bc!r}")
        if bc == self.bc:
            return
        block = self.psi_block()
        self.bc = bc
        self.set_psi(block)

    # ---------- 势能 ----------
    def set_potential(self, potential):
        """写入物理区域上的 V；None 表示自由场。"""
        if potential is None:
            self._potential = None
            self._potential_torch = None
            self._half = None
            self._full = None
            return
        values = np.asarray(potential, dtype=np.float32)
        if values.shape != (self.nx, self.ny):
            raise ValueError(f"V 形状应为 {(self.nx, self.ny)}，得到 {values.shape}")
        self._potential = np.ascontiguousarray(values)
        self._potential_torch = (
            None if self._torch is None
            else self._torch.as_tensor(self._potential, device=self._device))
        self._build_half_step()

    def set_dt(self, dt):
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError("dt 必须为正")
        if dt == self.dt:
            return
        self.dt = dt
        self._build_dispersion()
        self._build_half_step()

    # ---------- 推进 ----------
    def step(self, count=1):
        """推进 count 个 Strang 步：exp(-iVdt/2) · exp(-ik²dt) · exp(-iVdt/2)。

        相邻两步各带一个势能半步，H·H 就是整步相位 exp(-iVdt)，所以 count 步
        只需要 count-1 个整步相位加首尾各一个半步，而不是 2·count 次复数乘法
        （12 步时省掉 11 次 2.3M 点的乘法，约 2 ms/帧）。数学上完全等价。
        """
        count = int(count)
        if count <= 0:
            return
        psi = self._psi
        half = self._half
        full = self._full
        disp = self._disp
        if self._torch is not None:
            fft2 = self._torch.fft.fft2
            ifft2 = self._torch.fft.ifft2
            if half is not None:
                psi = psi * half
            for k in range(count):
                psi = ifft2(fft2(psi) * disp)
                if half is not None and k + 1 < count:
                    psi = psi * full
            if half is not None:
                psi = psi * half
        else:
            if half is not None:
                psi = psi * half
            for k in range(count):
                psi = np.fft.ifft2(np.fft.fft2(psi) * disp)
                if half is not None and k + 1 < count:
                    psi = psi * full
            if half is not None:
                psi = psi * half
        self._psi = psi

    # ---------- 内部 ----------
    def _mirrored(self, array, sign):
        """偶/奇镜像成 2N×2M；sign = -1 是 Dirichlet，+1 是 Neumann。"""
        if self._torch is not None:
            rows = self._torch.cat([array, sign * array.flip(0)], dim=0)
            return self._torch.cat([rows, sign * rows.flip(1)], dim=1)
        rows = np.concatenate([array, sign * array[::-1, :]], axis=0)
        return np.concatenate([rows, sign * rows[:, ::-1]], axis=1)

    def _build_dispersion(self):
        key = (self.nx, self.ny, self.dt)
        if key == self._disp_key:
            return
        if self._torch is not None:
            # 相位在 GPU 上乘出来：拖时间步滑条时每次重建都只有 ~0.2 ms
            if self._k2 is None:
                kx = 2.0 * np.pi * np.fft.fftfreq(2 * self.nx)
                ky = 2.0 * np.pi * np.fft.fftfreq(2 * self.ny)
                k2 = (kx[:, None] ** 2 + ky[None, :] ** 2).astype(np.float32)
                self._k2 = self._torch.as_tensor(k2, device=self._device)
            self._disp = self._torch.exp(-1j * self._k2 * self.dt)
        else:
            kx = 2.0 * np.pi * np.fft.fftfreq(2 * self.nx)
            ky = 2.0 * np.pi * np.fft.fftfreq(2 * self.ny)
            self._disp = np.exp(-1j * (kx[:, None] ** 2 + ky[None, :] ** 2) * self.dt)
        self._disp_key = key

    def _build_half_step(self):
        if self._potential is None:
            self._half = None
            self._full = None
            return
        # 势能也要偶镜像：奇/偶对称的场乘上偶函数才保持同一种对称性
        if self._torch is not None:
            values = self._torch.as_tensor(self._potential, device=self._device)
            mirrored = self._mirrored(values, 1.0)
            self._half = self._torch.exp(-0.5j * mirrored * self.dt)
            self._full = self._torch.exp(-1j * mirrored * self.dt)
        else:
            mirrored = self._mirrored(self._potential.astype(np.float64), 1.0)
            self._half = np.exp(-0.5j * mirrored * self.dt).astype(np.complex128)
            self._full = np.exp(-1j * mirrored * self.dt).astype(np.complex128)
