import os
import threading
import time
from functools import lru_cache

from common.lab_window import LabWindow
from common.mpl_canvas import MplCanvas
from common.numpy_base import (np)
from common.qt_base import (QApplication, QColor, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QImage,
                            QInputDialog, QLabel, QLineEdit, QMessageBox, QOpenGLWidget, QPainter, QPen,
                            QPoint, QPushButton, QRect, QScrollArea, QSettings, QSlider, QTabWidget, QTimer,
                            QVBoxLayout, QWidget, Qt, Signal, re, run_app)
from common.taichi_base import (ti)
from common.gpu_fft import TorchFFTConvolver2D
from matplotlib import cm
from common.paths import DATA_DIR

# scipy.fft 只在 512+ 的 CPU FFT 后备路径用到；torch 只在 512/1024 的 GPU
# 路径用到。默认 256 分辨率两条路径都不走，所以按需导入，避免为冷路径付
# 两秒以上的启动成本（AGENTS.md：重依赖惰性导入）。
scipy_fft = None
torch = None
_torch_lock = threading.Lock()
_torch_missing = False


def _load_torch():
    """按需导入 torch；没装 torch 时返回 None，让 CPU 路径继续可用。

    加锁是因为后台预热线程和 UI 线程都可能触发导入，两边要看到同一个结果。
    """
    global torch, _torch_missing
    if torch is not None:
        return torch
    with _torch_lock:
        if torch is not None:
            return torch
        if _torch_missing:
            return None
        try:
            import torch as _torch_module
        except ImportError:
            _torch_missing = True
            return None
        torch = _torch_module
        return torch


def _scipy_fft():
    """按需导入 scipy.fft。"""
    global scipy_fft
    if scipy_fft is None:
        from scipy import fft as _fft
        scipy_fft = _fft
    return scipy_fft

# ================== 常量 ==================
MAX_KERNEL_RADIUS = 100
KERNEL_WINDOW = 2 * MAX_KERNEL_RADIUS + 1
MAX_KERNEL_ELEMENTS = KERNEL_WINDOW * KERNEL_WINDOW

PRESET_FILE = str(DATA_DIR / "lenia_presets.npz")
_TAICHI_INITIALIZED = False
# 读失败时记下原因：这时绝不能再 savez 覆盖原文件，否则一次损坏就吞掉整库。
_PRESET_LOAD_ERROR = None

# ================== 参数元数据 ==================
PARAM_META = {
    'R':         {'display': '半径 R',   'slider_range': (1, 100),  'scale': 1.0,  'decimals': 0, 'default': 15},
    'num_rings': {'display': '环数',     'slider_range': (1, 6),    'scale': 1.0,  'decimals': 0, 'default': 3},
    'rho':       {'display': 'ρ (中心)', 'slider_range': (0, 100),  'scale': 0.01, 'decimals': 3, 'default': 0.5},
    'omega':     {'display': 'ω (宽度)', 'slider_range': (1, 100),  'scale': 0.01, 'decimals': 3, 'default': 0.15},
    # μ/σ 的上限取自 assets/data/lenia_presets.npz 的真实取值（0.808 / 0.367）：
    # 滑块范围比数据窄，会让「界面显示的」和「实际算的」分家。
    'mu':        {'display': 'μ',       'slider_range': (0, 1000), 'scale': 0.001,  'decimals': 3, 'default': 0.156},
    'sigma':     {'display': 'σ',       'slider_range': (1, 4000), 'scale': 0.0001, 'decimals': 4, 'default': 0.0224},
    'dt':        {'display': 'Δt',      'slider_range': (1, 100),  'scale': 0.01, 'decimals': 2, 'default': 0.1},
}

# β 可以为负（翻转环相位），资产库里最大到 1.2487；原来的 0..1.0 装不下，
# 加载后 betas 保留真值、滑块却被夹到 1.0，下一次 on_param 就把动力学改掉了。
BETA_META = {'display': '振幅 β', 'slider_range': (-1500, 1500), 'scale': 0.001, 'decimals': 2, 'default': 1.0, 'count': 6}


def clamp_param(key, value):
    """把参数夹到界面滑块能表达的范围内。

    预设文件里的数值可以超出滑块范围（旧版本写进去的），那样界面显示一个值、
    模拟用另一个值。所有入口都过这里，保证「看到的」就是「算的」。
    """
    meta = PARAM_META[key]
    lo, hi = meta['slider_range']
    lo *= meta['scale']
    hi *= meta['scale']
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(meta['default'])
    if not np.isfinite(v):
        return float(meta['default'])
    return float(min(max(v, lo), hi))


def validate_kernel_params(R, num_rings, rho, omega, betas, kernel_type):
    """统一的参数校验入口：返回可直接建核的 (R, 环数, ρ, ω, β列表, 核类型)。

    β 只做长度/有限性归一化，不夹范围——负振幅是合法语义（反转环相位），
    夹成 0 会静默改变老预设的动力学。
    """
    R = int(round(clamp_param('R', R)))
    num_rings = int(round(clamp_param('num_rings', num_rings)))
    rho = clamp_param('rho', rho)
    omega = max(clamp_param('omega', omega), 1e-4)      # 防止 ω=0 除零
    kernel_type = int(min(max(int(kernel_type), 0), len(KERNEL_NAMES) - 1))
    amps = []
    for b in list(betas)[:BETA_META['count']]:
        try:
            v = float(b)
        except (TypeError, ValueError):
            v = float(BETA_META['default'])
        amps.append(v if np.isfinite(v) else float(BETA_META['default']))
    amps.extend([0.0] * (BETA_META['count'] - len(amps)))
    return R, num_rings, rho, omega, amps, kernel_type

# 生长函数 / 核函数类型（与 Bert Chan 的 Lenia 原版一致；0 = 本项目早期的高斯环近似，用于兼容旧预设）
GROWTH_NAMES = ["高斯生长", "四次生长", "梯形生长", "阶跃生长"]
KERNEL_NAMES = [
    "高斯环核（旧）",
    "四次凸包核",
    "四次核",
    "方波核",
    "梯形核",
    "生命类核",
]
KERNEL_FORMULAS = (
    "K(r)=βi·exp[-(r-ρ)²/(2ω²)]，r=半径/R",
    "K(r)=exp[4-4/(4r(1-r))]，0<r<1",
    "K(r)=[4r(1-r)]⁴，0≤r≤1",
    "K(r)=1，1/4≤r≤3/4；其余 0",
    "K(r) 为梯形：边缘 0→1→0，中段 1",
    "K(r)=0.5(r<1/4)，1(1/4≤r≤3/4)，0(r>3/4)",
)
GROWTH_FORMULAS = (
    "G(u)=2·exp[-(u-μ)²/(2σ²)]-1",
    "G(u)=2·[1-(u-μ)²/(9σ²)]⁴-1，|u-μ|≤3σ；否则 -1",
    "G(u)：|u-μ|≤σ/2 为 1，到 2σ 线性降到 -1",
    "G(u)=1，|u-μ|≤σ；否则 -1",
)
KERNEL_ALPHA = 4.0  # 原版 kernel_A

_BACKEND_LABELS = {
    "torch": "GPU FFT（torch）",
    "scipy_fft": "SciPy FFT（CPU）",
    "taichi": "Taichi GPU 直接卷积",
}


def core_profile(r, kernel_type):
    """原版 CoreFunc：把归一化半径 r∈[0,1] 映射到核的截面值。"""
    if kernel_type == 1:      # bump4
        if r <= 1e-6 or r >= 1.0 - 1e-6:
            return 0.0
        return float(np.exp(KERNEL_ALPHA - KERNEL_ALPHA / (4.0 * r * (1.0 - r))))
    if kernel_type == 2:      # quad4
        if r > 1.0:
            return 0.0
        return float((4.0 * r * (1.0 - r)) ** KERNEL_ALPHA)
    if kernel_type == 3:      # stpz1/4
        return 1.0 if 0.25 <= r <= 0.75 else 0.0
    if kernel_type == 4:      # trap1/5
        q = 0.2
        if r < q or r > 1.0 - q:
            return 0.0
        if r < 2 * q:
            return (r - q) / q
        if r > 1.0 - 2 * q:
            return (1.0 - q - r) / q
        return 1.0
    if kernel_type == 5:      # life
        q = 0.25
        if r < q:
            return 0.5
        if r > 1.0 - q:
            return 0.0
        return 1.0
    return 0.0


def core_profile_array(frac, kernel_type):
    """core_profile 的向量化版本，逐元素等价（同为 float64 运算，再转 float32）。

    旧实现对 201×201=40401 个点逐个调用 Python 函数，实测 10–22 ms；
    这里只在有效掩码上算，约 0.2 ms。
    """
    out = np.zeros(frac.shape, dtype=np.float64)
    if kernel_type == 1:      # bump4
        mask = (frac > 1e-6) & (frac < 1.0 - 1e-6)
        x = frac[mask]
        out[mask] = np.exp(KERNEL_ALPHA - KERNEL_ALPHA / (4.0 * x * (1.0 - x)))
    elif kernel_type == 2:    # quad4
        mask = frac <= 1.0
        x = frac[mask]
        out[mask] = (4.0 * x * (1.0 - x)) ** KERNEL_ALPHA
    elif kernel_type == 3:    # stpz1/4
        out[(frac >= 0.25) & (frac <= 0.75)] = 1.0
    elif kernel_type == 4:    # trap1/5
        q = 0.2
        up = (frac >= q) & (frac < 2 * q)
        mid = (frac >= 2 * q) & (frac <= 1.0 - 2 * q)
        dn = (frac > 1.0 - 2 * q) & (frac <= 1.0 - q)
        out[up] = (frac[up] - q) / q
        out[mid] = 1.0
        out[dn] = (1.0 - q - frac[dn]) / q
    elif kernel_type == 5:    # life
        out[frac < 0.25] = 0.5
        out[(frac >= 0.25) & (frac <= 0.75)] = 1.0
    return out


@lru_cache(maxsize=6)
def _kernel_geometry(R, num_rings):
    """核的几何量只取决于 (R, 环数)，缓存住，避免每次重建都算 201² 次 sqrt。"""
    center = MAX_KERNEL_RADIUS
    dy, dx = np.ogrid[-center:center + 1, -center:center + 1]
    r = np.sqrt(dx * dx + dy * dy) / float(R)
    ring_idx = np.floor(r * num_rings).astype(np.int32)
    frac = r * num_rings - ring_idx
    # r == 1 是核外缘：所有 CoreFunc 在这里都定义为 0。旧实现按 r <= 1 判有效，
    # 外缘的 ring_idx == num_rings 被 np.clip 折回最后一环、frac 归 0，于是生命类
    # 核在外缘拿到 0.5（应为 0，实测 12 个像素、核总质量 1.4%）。这里按 r < 1 裁掉。
    valid = r < 1.0
    frac.setflags(write=False)
    ring_idx.setflags(write=False)
    valid.setflags(write=False)
    return frac, ring_idx, valid

# ================== 模块级 Taichi 核心（接收字段作为参数） ==================
@ti.func
def growth_func(u: ti.f32, mu: ti.f32, sigma: ti.f32, gtype: ti.i32) -> ti.f32:
    diff = u - mu
    r = ti.abs(diff)
    res = 0.0
    if gtype == 0:                       # gaus
        res = 2.0 * ti.exp(-diff * diff / (2.0 * sigma * sigma)) - 1.0
    elif gtype == 1:                     # quad4: 2*(1-(r/(3σ))²)^4 - 1
        k2 = 9.0 * sigma * sigma
        if r * r <= k2:
            v = 1.0 - (r * r) / k2
            res = 2.0 * (v * v) * (v * v) - 1.0
        else:
            res = -1.0
    elif gtype == 2:                     # trap
        p = 0.5 * sigma
        q = 2.0 * sigma
        if r <= p:
            res = 1.0
        elif r <= q:
            res = 2.0 * (q - r) / (q - p) - 1.0
        else:
            res = -1.0
    else:                                # stpz
        if r <= sigma:
            res = 1.0
        else:
            res = -1.0
    return res

@ti.kernel
def _clear_state_kernel(state: ti.template()):
    for i, j in state:
        state[i, j] = 0.0

@ti.kernel
def _random_state_kernel(state: ti.template()):
    for i, j in state:
        state[i, j] = ti.random()

@ti.kernel
def _draw_points_batch_kernel(state: ti.template(),
                              points: ti.types.ndarray(dtype=ti.f32, ndim=2),
                              brush_size: ti.i32):
    for idx in ti.ndrange(points.shape[0]):
        px = ti.cast(points[idx, 0], ti.i32)
        py = ti.cast(points[idx, 1], ti.i32)
        value = points[idx, 2]
        for i, j in ti.ndrange(
            (ti.max(0, py - brush_size), ti.min(state.shape[0], py + brush_size + 1)),
            (ti.max(0, px - brush_size), ti.min(state.shape[1], px + brush_size + 1))
        ):
            if (j - px) ** 2 + (i - py) ** 2 <= brush_size ** 2:
                state[i, j] = value

@ti.kernel
def _render_display_kernel(state: ti.template(), lut: ti.template(),
                           out: ti.template(), step: ti.i32):
    for i, j in ti.ndrange(out.shape[0], out.shape[1]):
        value = state[i * step, j * step]
        idx = ti.cast(ti.min(255.0, ti.max(0.0, value * 255.0)), ti.i32)
        out[i, j, 0] = lut[idx, 0]
        out[i, j, 1] = lut[idx, 1]
        out[i, j, 2] = lut[idx, 2]


@ti.kernel
def _step_kernel(state: ti.template(), new_state: ti.template(),
                 kernel_vals: ti.template(), kernel_dx: ti.template(),
                 kernel_dy: ti.template(), kernel_count: ti.template(),
                 mu: ti.f32, sigma: ti.f32, dt: ti.f32, gtype: ti.i32):
    cnt = kernel_count[None]
    field_size = state.shape[0]
    for i, j in state:
        conv = 0.0
        for k in range(cnt):
            dx = kernel_dx[k]          # 列偏移
            dy = kernel_dy[k]          # 行偏移
            si = (i + dy) % field_size
            sj = (j + dx) % field_size
            conv += kernel_vals[k] * state[si, sj]
        new_state[i, j] = state[i, j] + dt * growth_func(conv, mu, sigma, gtype)
        if new_state[i, j] < 0.0:
            new_state[i, j] = 0.0
        if new_state[i, j] > 1.0:
            new_state[i, j] = 1.0
    for i, j in state:
        state[i, j] = new_state[i, j]

# ================== Lenia 模拟封装类 ==================
class LeniaSimulation:
    def __init__(self, field_size=256, backend="auto"):
        # backend: auto / taichi / scipy_fft / torch
        # 显式指定只用于跨后端数值测试，正式运行一律 auto。
        if backend not in ("auto", "taichi", "scipy_fft", "torch"):
            raise ValueError(f"unknown backend: {backend!r}")
        self.backend = backend
        # 每个 Simulation 实例创建前重置 Taichi 上下文（单实例模式）；
        # 进程内第一次 init 之前没有运行时可重置，跳过可省一次百毫秒级销毁。
        global _TAICHI_INITIALIZED
        if _TAICHI_INITIALIZED:
            ti.reset()
        ti.init(arch=ti.gpu, default_fp=ti.f32, offline_cache=True, advanced_optimization=True)
        _TAICHI_INITIALIZED = True

        self.field_size = field_size
        # 创建所有 Taichi 字段
        self.state = ti.field(dtype=ti.f32, shape=(field_size, field_size))
        self.new_state = ti.field(dtype=ti.f32, shape=(field_size, field_size))
        self.kernel_field = ti.field(dtype=ti.f32, shape=(KERNEL_WINDOW, KERNEL_WINDOW))
        self.kernel_vals = ti.field(dtype=ti.f32, shape=MAX_KERNEL_ELEMENTS)
        self.kernel_dx   = ti.field(dtype=ti.i32, shape=MAX_KERNEL_ELEMENTS)
        self.kernel_dy   = ti.field(dtype=ti.i32, shape=MAX_KERNEL_ELEMENTS)
        self.kernel_count = ti.field(dtype=ti.i32, shape=())
        # GPU-side display conversion: state -> indexed LUT -> RGB.
        self.display_size = min(512, field_size)
        self.display_step = max(1, field_size // self.display_size)
        self.display_rgb = ti.field(ti.u8, shape=(self.display_size, self.display_size, 3))
        self.display_lut = ti.field(ti.u8, shape=(256, 3))
        self._kernel_version = 0
        self._kernel_crop = None
        self._kernel_R = 0
        self._kernel_count_py = 0
        self._fft_key = None
        self._fft_kernel = None
        self._torch_device = None
        self._torch_state = None
        self._torch_lut = None
        self._torch_conv = None
        # 状态存储必须跟着后端走：显式指定 scipy_fft/taichi 时不能再建 torch 状态，
        # 否则 512 以上会出现 random_state() 写 torch、step() 读 Taichi、读回又是
        # torch 的两套状态分裂（各自都"正常"，合起来是错的）。
        want_torch = backend == "torch" or (backend == "auto" and field_size >= 512)
        if want_torch:
            torch_module = _load_torch()
            if torch_module is not None and torch_module.cuda.is_available():
                self._torch_device = torch_module.device("cuda")
                self._torch_state = torch_module.empty(
                    (field_size, field_size), dtype=torch_module.float32,
                    device=self._torch_device,
                )
                self._torch_state.uniform_(0.0, 1.0)
                self._torch_conv = TorchFFTConvolver2D(self._torch_device)
            elif backend == "torch":
                # 显式要 torch 却没 CUDA：直接失败，不要悄悄退回 Taichi，
                # 否则测试会以为验证过 torch 路径。
                raise RuntimeError(
                    "backend='torch' 需要 torch 与 CUDA；本机不可用，请改用 auto/taichi/scipy_fft"
                )

    def set_lut(self, lut):
        lut = np.ascontiguousarray(lut, dtype=np.uint8)
        self.display_lut.from_numpy(lut)
        if self._torch_state is not None:
            self._torch_lut = torch.as_tensor(
                lut, dtype=torch.uint8, device=self._torch_device
            )

    def random_state(self):
        if self._torch_state is not None:
            self._torch_state.uniform_(0.0, 1.0)
            return
        _random_state_kernel(self.state)

    def clear_state(self):
        if self._torch_state is not None:
            self._torch_state.zero_()
            return
        _clear_state_kernel(self.state)

    def draw_points_batch(self, points: np.ndarray, brush_size: int):
        # points: (N, 3) float32 array
        if self._torch_state is not None:
            state = self._torch_state
            side = state.shape[0]
            for px, py, value in points:
                cx = int(px)
                cy = int(py)
                x0 = max(0, cx - brush_size)
                x1 = min(side, cx + brush_size + 1)
                y0 = max(0, cy - brush_size)
                y1 = min(side, cy + brush_size + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                yy = torch.arange(y0, y1, device=self._torch_device)
                xx = torch.arange(x0, x1, device=self._torch_device)
                mask = ((xx[None, :] - cx) ** 2
                        + (yy[:, None] - cy) ** 2) <= brush_size ** 2
                state[y0:y1, x0:x1][mask] = float(value)
            return
        _draw_points_batch_kernel(self.state, points, brush_size)

    def active_backend(self) -> str:
        """这一步实际会走的计算路径。状态栏和测试共用这一处判断。"""
        if self.backend != "auto":
            return self.backend
        if self._torch_state is not None:
            return "torch"
        if self.field_size >= 512 and self._kernel_count_py >= 6000:
            return "scipy_fft"
        return "taichi"

    def step(self, mu: float, sigma: float, dt: float, growth_type: int = 0):
        path = self.active_backend()
        if path == "torch":
            if self._torch_state is None:      # 只有手改 .backend 才会走到这里
                raise RuntimeError("torch 后端没有可用的状态（构造时未启用 CUDA）")
            self._step_torch(mu, sigma, dt, growth_type)
            return
        if path == "scipy_fft":
            self._step_fft(mu, sigma, dt, growth_type)
            return
        _step_kernel(self.state, self.new_state,
                     self.kernel_vals, self.kernel_dx, self.kernel_dy,
                     self.kernel_count, mu, sigma, dt, int(growth_type))

    def _step_torch(self, mu: float, sigma: float, dt: float,
                    growth_type: int):
        a = self._torch_state
        conv = self._torch_conv.convolve(a)
        d = conv - float(mu)
        if int(growth_type) == 0:
            g = 2.0 * torch.exp(-(d * d) / (2.0 * sigma * sigma)) - 1.0
        elif int(growth_type) == 1:
            k2 = 9.0 * sigma * sigma
            v = 1.0 - (d * d) / k2
            g = torch.where(
                d * d <= k2,
                2.0 * (v * v) * (v * v) - 1.0,
                torch.full_like(d, -1.0),
            )
        elif int(growth_type) == 2:
            p = 0.5 * sigma
            q = 2.0 * sigma
            r = torch.abs(d)
            g = torch.where(
                r <= p,
                torch.ones_like(d),
                torch.where(
                    r <= q,
                    2.0 * (q - r) / (q - p) - 1.0,
                    torch.full_like(d, -1.0),
                ),
            )
        else:
            g = torch.where(
                torch.abs(d) <= sigma,
                torch.ones_like(d), torch.full_like(d, -1.0),
            )
        self._torch_state = torch.clamp(a + float(dt) * g, 0.0, 1.0)

    def _build_fft_kernel(self):
        key = (self.field_size, self._kernel_version)
        if self._fft_key == key and self._fft_kernel is not None:
            return
        N = self.field_size
        R = self._kernel_R
        K = self._kernel_crop
        pad = np.zeros((N, N), dtype=np.float32)
        offsets = np.arange(-R, R + 1)
        idx = offsets % N
        pad[np.ix_(idx, idx)] = K
        self._fft_kernel = _scipy_fft().rfft2(pad, workers=1)
        self._fft_key = key

    def _step_fft(self, mu: float, sigma: float, dt: float, growth_type: int):
        self._build_fft_kernel()
        N = self.field_size
        a = self.state.to_numpy()
        fft = _scipy_fft()
        conv = fft.irfft2(
            fft.rfft2(a, workers=1) * self._fft_kernel,
            s=(N, N), workers=1,
        ).astype(np.float32)
        d = conv - np.float32(mu)
        if int(growth_type) == 0:
            g = 2.0 * np.exp(-(d * d) / (2.0 * sigma * sigma)) - 1.0
        elif int(growth_type) == 1:
            k2 = 9.0 * sigma * sigma
            v = 1.0 - (d * d) / k2
            g = np.where(d * d <= k2, 2.0 * (v * v) * (v * v) - 1.0, -1.0)
        elif int(growth_type) == 2:
            p = 0.5 * sigma
            q = 2.0 * sigma
            r = np.abs(d)
            g = np.where(
                r <= p, 1.0,
                np.where(r <= q, 2.0 * (q - r) / (q - p) - 1.0, -1.0),
            )
        else:
            g = np.where(np.abs(d) <= sigma, 1.0, -1.0)
        self.state.from_numpy(
            np.ascontiguousarray(np.clip(a + dt * g, 0.0, 1.0), dtype=np.float32)
        )

    def update_kernel(self, R: int, num_rings: int, rho: float, omega: float, betas: list,
                      kernel_type: int = 0):
        """根据参数构建核并更新 Taichi 字段

        kernel_type=0 用本项目早期的高斯环（ρ/ω 有含义）；
        1..5 用原版 Lenia 的 CoreFunc（bump4/quad4/stpz1/4/trap1/5/life），此时 ρ/ω 不参与。
        """
        R, num_rings, rho, omega, betas, kernel_type = validate_kernel_params(
            R, num_rings, rho, omega, betas, kernel_type)
        frac, ring_idx, valid = _kernel_geometry(R, num_rings)
        K = np.zeros((KERNEL_WINDOW, KERNEL_WINDOW), dtype=np.float32)
        if kernel_type == 0:
            for i in range(num_rings):
                mask = valid & (ring_idx == i)
                if mask.any():
                    K[mask] = betas[i] * np.exp(-(frac[mask] - rho)**2 / (2.0 * omega**2))
        else:
            prof = np.zeros((KERNEL_WINDOW, KERNEL_WINDOW), dtype=np.float32)
            prof[valid] = core_profile_array(frac[valid], kernel_type)
            if num_rings <= 1:
                K = prof
            else:
                idx = np.clip(ring_idx, 0, num_rings - 1)
                amp = np.zeros(num_rings, dtype=np.float32)
                for i in range(num_rings):
                    amp[i] = betas[i] if i < len(betas) else 0.0
                K = (prof * amp[idx]).astype(np.float32)
                K[~valid] = 0.0
        self._install_kernel(K, R)

    def _install_kernel(self, K: np.ndarray, R: int):
        """把已构好的 201² 核窗口装进 Taichi 字段 / FFT 缓存 / torch 卷积器。

        正式流程只从 update_kernel 进来；跨后端测试要装非对称核时直接调这里。
        """
        center = MAX_KERNEL_RADIUS
        # 用 L1 范数归一化：负 β 是带符号的环振幅，除以有符号和会在
        # 正负抵消时跳变甚至爆掉；|K| 的和非负且连续，核的符号得以保留。
        norm = float(np.abs(K).sum())
        if norm < 1e-6:
            norm = 1.0
        self.kernel_field.from_numpy(K)
        nonzeros = np.nonzero(K)
        vals = K[nonzeros] / norm
        dxs = nonzeros[1] - center
        dys = nonzeros[0] - center
        count = min(len(vals), MAX_KERNEL_ELEMENTS)

        def _pad(arr, length, dtype):
            if len(arr) == length:
                return arr.astype(dtype)
            padded = np.zeros(length, dtype=dtype)
            padded[:len(arr)] = arr[:length]
            return padded

        self.kernel_vals.from_numpy(_pad(vals, MAX_KERNEL_ELEMENTS, np.float32))
        self.kernel_dx.from_numpy(_pad(dxs, MAX_KERNEL_ELEMENTS, np.int32))
        self.kernel_dy.from_numpy(_pad(dys, MAX_KERNEL_ELEMENTS, np.int32))
        self.kernel_count[None] = count

        # 给 1024 大核的 FFT 分支保存归一化核。直接卷积和 FFT 使用同一个核。
        # FFT 算的是标准循环卷积 conv[p] = Σ K[d]·a[p-d]，而 Lenia 的公式
        # U(x) = Σ K(y-x)·A(y) = Σ K[d]·A(x+d) 是相关；这里把核旋转 180° 让两者同向。
        # 核由 f(r) 生成、天然中心对称，所以旋转后逐位不变（老结果不受影响）。
        crop = K[center - R:center + R + 1,
                 center - R:center + R + 1][::-1, ::-1].copy()
        crop_sum = float(np.abs(crop).sum())
        if crop_sum < 1e-6:
            crop_sum = 1.0
        self._kernel_crop = np.ascontiguousarray(crop / crop_sum, dtype=np.float32)
        self._kernel_R = R
        self._kernel_count_py = count
        self._kernel_version += 1
        self._fft_key = None
        self._fft_kernel = None
        if self._torch_conv is not None:
            self._torch_conv.set_kernel(
                self._kernel_crop, R, self.field_size, self._kernel_version
            )

    def render_display_numpy(self, target=None) -> np.ndarray:
        if self._torch_state is not None:
            if self._torch_lut is None:
                size = int(target or self.display_size)
                return np.zeros((size, size, 3), dtype=np.uint8)
            state = self._torch_state
            size = int(target or self.display_size)
            if state.shape[0] != size:
                # Upscale/downscale on the GPU, then colour-map once.  This
                # avoids a per-frame CPU QImage.scaled() 512 -> 600 cost.
                state = torch.nn.functional.interpolate(
                    state[None, None], size=(size, size),
                    mode="bilinear", align_corners=False,
                )[0, 0]
            idx = (torch.clamp(state, 0.0, 1.0) * 255.0).to(torch.long)
            rgb = self._torch_lut[idx]
            return rgb.cpu().numpy()
        _render_display_kernel(self.state, self.display_lut,
                               self.display_rgb, self.display_step)
        return self.display_rgb.to_numpy()

    def get_state_numpy(self) -> np.ndarray:
        if self._torch_state is not None:
            return self._torch_state.cpu().numpy()
        return self.state.to_numpy()

    def set_state_numpy(self, arr: np.ndarray):
        if self._torch_state is not None:
            self._torch_state = torch.as_tensor(
                np.ascontiguousarray(arr, dtype=np.float32),
                dtype=torch.float32, device=self._torch_device,
            )
            return
        self.state.from_numpy(arr)

    def center_on_activity(self, threshold=0.1):
        """周期性平移使活跃区域质心位于图像中心"""
        arr = self.get_state_numpy()
        active = arr > threshold
        if not active.any():
            return
        ys, xs = np.nonzero(active)
        angles_y = 2 * np.pi * ys / self.field_size
        angles_x = 2 * np.pi * xs / self.field_size
        sum_cos_y = np.sum(np.cos(angles_y))
        sum_sin_y = np.sum(np.sin(angles_y))
        sum_cos_x = np.sum(np.cos(angles_x))
        sum_sin_x = np.sum(np.sin(angles_x))
        mean_angle_y = np.arctan2(sum_sin_y, sum_cos_y)
        mean_angle_x = np.arctan2(sum_sin_x, sum_cos_x)
        cy = (mean_angle_y / (2 * np.pi)) % 1.0 * self.field_size
        cx = (mean_angle_x / (2 * np.pi)) % 1.0 * self.field_size
        shift_y = int(round(self.field_size / 2 - cy))
        shift_x = int(round(self.field_size / 2 - cx))
        arr_shifted = np.roll(arr, shift=(shift_y, shift_x), axis=(0, 1))
        self.set_state_numpy(arr_shifted)

    def get_kernel_preview(self) -> np.ndarray:
        """返回核预览数组"""
        return self.kernel_field.to_numpy()

# ================== 画布（使用 sim 实例） ==================
class LeniaCanvas(QOpenGLWidget):
    def __init__(self, sim: LeniaSimulation, parent=None):
        super().__init__(parent)
        self.sim = sim
        self.field_size = sim.field_size
        self.canvas_size = 600
        self.setFixedSize(self.canvas_size, self.canvas_size)
        self.drawing = False
        self.brush_size = 2
        self.draw_value = 1.0
        self.last_point = None

        self._lut = (cm.cubehelix(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        self.sim.set_lut(self._lut)
        self._display_img = QImage(self.canvas_size, self.canvas_size, QImage.Format_RGB888)
        self._display_img.fill(Qt.black)
        self._display_buffer = None

        self._draw_queue = []
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.timeout.connect(self._flush_draw_queue)

        self.update_display()

    def paintGL(self):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self._display_img)
        painter.end()

    def _make_display_image(self):
        img = np.ascontiguousarray(self.sim.render_display_numpy(self.canvas_size))
        fs = img.shape[0]
        src = QImage(img.data, fs, fs, fs * 3, QImage.Format_RGB888)
        if fs == self.canvas_size:
            self._display_buffer = img
            self._display_img = QImage(
                self._display_buffer.data, fs, fs, fs * 3, QImage.Format_RGB888
            )
        else:
            self._display_img = src.scaled(
                self.canvas_size, self.canvas_size,
                Qt.IgnoreAspectRatio, Qt.FastTransformation,
            )

    def update_display(self):
        self._make_display_image()
        self.update()

    # ----- 鼠标交互（队列+定时合并） -----
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.draw_value = 1.0
        elif event.button() == Qt.RightButton:
            self.drawing = True
            self.draw_value = 0.0
        if self.drawing:
            self.last_point = event.position().toPoint()
            self._enqueue_brush(self.last_point)

    def mouseMoveEvent(self, event):
        if not self.drawing:
            return
        cur = event.position().toPoint()
        if self.last_point:
            self._enqueue_line(self.last_point, cur)
        else:
            self._enqueue_brush(cur)
        self.last_point = cur

    def mouseReleaseEvent(self, event):
        self.drawing = False
        self.last_point = None
        self._flush_timer.stop()
        self._flush_draw_queue()
        self.update_display()

    def _enqueue_brush(self, pos: QPoint):
        px = int(pos.x() / self.canvas_size * self.field_size)
        py = int(pos.y() / self.canvas_size * self.field_size)
        px = max(0, min(self.field_size - 1, px))
        py = max(0, min(self.field_size - 1, py))
        self._draw_queue.append((px, py, self.draw_value))
        if not self._flush_timer.isActive():
            self._flush_timer.start(8)

    def _enqueue_line(self, p1, p2):
        x1, y1 = p1.x(), p1.y()
        x2, y2 = p2.x(), p2.y()
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        while True:
            self._enqueue_brush(QPoint(x1, y1))
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    def _flush_draw_queue(self):
        if not self._draw_queue:
            return
        pts = np.array(self._draw_queue, dtype=np.float32)
        self.sim.draw_points_batch(pts, self.brush_size)
        self._draw_queue.clear()
        # Immediate visual feedback without copying/colour-mapping the whole
        # 1024² field on every mouse event.
        radius = max(1, int(round(self.brush_size * self.canvas_size / self.field_size)))
        painter = QPainter(self._display_img)
        painter.setPen(Qt.NoPen)
        for px, py, value in pts:
            colour = self._lut[min(255, max(0, int(value * 255)))]
            painter.setBrush(QColor(int(colour[0]), int(colour[1]), int(colour[2])))
            cx = int(px / self.field_size * self.canvas_size)
            cy = int(py / self.field_size * self.canvas_size)
            painter.drawEllipse(QPoint(cx, cy), radius, radius)
        painter.end()
        self.update()

    def center_on_activity(self, threshold=0.1):
        self.sim.center_on_activity(threshold)
        self.update_display()

    def set_field_size(self, size):
        self.field_size = size


# ================== 核预览 ==================
class KernelPreview(MplCanvas):
    def __init__(self, parent=None):
        super().__init__(1.8, 1.8, 100, facecolor=None, fixed_size=True, parent=parent)
        self.fig = self.figure
        self.ax = self.figure.add_subplot(111)
        self.ax.axis('off')
        self.fig.subplots_adjust(0, 0, 1, 1)
        # 只建一次 Image Artist：ax.clear()+imshow() 每次要重建坐标轴和 Artist，
        # 实测 11.6 ms/次，改成 set_data 后 4.2 ms（余下是 matplotlib 画布地板）。
        self._image = self.ax.imshow(
            np.zeros((KERNEL_WINDOW, KERNEL_WINDOW), dtype=np.float32),
            cmap='cubehelix',
            extent=[-MAX_KERNEL_RADIUS, MAX_KERNEL_RADIUS,
                    -MAX_KERNEL_RADIUS, MAX_KERNEL_RADIUS])
        self._image.set_clim(0.0, 1.0)

    def update_preview(self, arr):
        self._image.set_data(arr)
        # 旧版每次 imshow 都会按新数据重设色标，这里显式保持同样的自动对比度。
        lo = float(arr.min())
        hi = float(arr.max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = 0.0, 1.0
        self._image.set_clim(lo, hi)
        self.draw_idle()


# ================== 主窗口 ==================
class LeniaApp(LabWindow):
    gpu_ready = Signal(bool)

    def __init__(self):
        super().__init__()
        self.running = False
        self._gallery_hidden_at = 0.0

        # 当前参数值（真实值）
        self.R = PARAM_META['R']['default']
        self.num_rings = PARAM_META['num_rings']['default']
        self.rho = PARAM_META['rho']['default']
        self.omega = PARAM_META['omega']['default']
        self.betas = [BETA_META['default']] * BETA_META['count']
        self.mu = PARAM_META['mu']['default']
        self.sigma = PARAM_META['sigma']['default']
        self.dt = PARAM_META['dt']['default']
        self.growth_type = 0   # GROWTH_NAMES 下标
        self.kernel_type = 0   # KERNEL_NAMES 下标

        self._batch_update = False
        self.sliders = {}
        self.inputs = {}

        # 创建模拟实例
        self.sim = LeniaSimulation(256)
        self.canvas = LeniaCanvas(self.sim)
        self.init_ui()

        self.sim_timer = QTimer()
        self.sim_timer.timeout.connect(self.run_simulation)

        self.update_kernel()
        # Compile the brush kernel before the first interactive stroke.
        self.sim.draw_points_batch(np.zeros((1, 3), dtype=np.float32), 1)
        self.sim.random_state()
        self.canvas.update_display()
        self.kernel_preview.update_preview(self.sim.get_kernel_preview())
        self.update_beta_visibility()

        # 窗口先显示，再把 torch 预热放到后台：默认 256 不阻塞首帧；
        # 用户第一次切 512/1024 时通常已经预热好，不用白等两秒。
        self._gpu_preload_started = False
        self._gpu_ready = None
        self.gpu_ready.connect(self._on_gpu_ready)
        QTimer.singleShot(600, self._preload_gpu)

    # ------------------------------------------------------------------
    # GPU 预热（512/1024 才需要 torch）
    # ------------------------------------------------------------------
    def _preload_gpu(self):
        if self._gpu_preload_started:
            return
        self._gpu_preload_started = True
        threading.Thread(
            target=self._preload_gpu_worker,
            name="lenia-gpu-preload",
            daemon=True,
        ).start()

    def _preload_gpu_worker(self):
        module = _load_torch()
        ok = bool(module is not None and module.cuda.is_available())
        try:
            self.gpu_ready.emit(ok)
        except RuntimeError:          # 窗口已经销毁
            pass

    def _on_gpu_ready(self, ok):
        self._gpu_ready = bool(ok)
        if ok:
            self.statusBar().showMessage(
                "GPU 支持已就绪：512/1024 分辨率可直接切换", 4000
            )
        else:
            self.statusBar().showMessage(
                "未检测到 CUDA：512/1024 将使用 CPU FFT（较慢）", 5000
            )

    def init_ui(self):
        self.setWindowTitle("2D Lenia")
        self.resize(1000, 720)
        self.setMinimumSize(1000, 720)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # 左侧只放模型参数和原理；运行/画笔/网格都放到画布上方。
        left = QWidget()
        left.setFixedWidth(330)
        left_layout = QVBoxLayout(left)
        left_layout.setSpacing(4)
        left_layout.setContentsMargins(0, 0, 0, 0)

        kernel_group = QGroupBox("核参数")
        kf = QFormLayout(kernel_group)
        kf.setSpacing(3)
        kf.setContentsMargins(4, 4, 4, 4)

        for key in ['R', 'num_rings', 'rho', 'omega']:
            meta = PARAM_META[key]
            slider_val = int(round(getattr(self, key) / meta['scale']))
            slider, input_widget, row = self._add_param_row(
                key, meta, slider_val, callback=self.on_param)
            self.sliders[key] = slider
            self.inputs[key] = input_widget
            kf.addRow(row)

        beta_container = self._create_beta_controls()
        kf.addRow("振幅 β₁-β₆:", beta_container)

        self.kernel_combo = QComboBox()
        self.kernel_combo.addItems(KERNEL_NAMES)
        self.kernel_combo.setCurrentIndex(self.kernel_type)
        self.kernel_combo.currentIndexChanged.connect(self.on_param)
        kf.addRow("核函数:", self.kernel_combo)

        self.kernel_preview = KernelPreview()
        kf.addRow("核预览:", self.kernel_preview)
        left_layout.addWidget(kernel_group)

        growth_group = QGroupBox("生长参数")
        gf = QFormLayout(growth_group)
        gf.setSpacing(3)
        gf.setContentsMargins(4, 4, 4, 4)

        for key in ['mu', 'sigma', 'dt']:
            meta = PARAM_META[key]
            slider_val = int(round(getattr(self, key) / meta['scale']))
            slider, input_widget, row = self._add_param_row(
                key, meta, slider_val, callback=self.on_growth)
            self.sliders[key] = slider
            self.inputs[key] = input_widget
            gf.addRow(row)

        self.growth_combo = QComboBox()
        self.growth_combo.addItems(GROWTH_NAMES)
        self.growth_combo.setCurrentIndex(self.growth_type)
        self.growth_combo.currentIndexChanged.connect(self.on_growth)
        gf.addRow("生长函数:", self.growth_combo)
        left_layout.addWidget(growth_group)

        principle = QGroupBox("原理公式")
        pv = QVBoxLayout(principle)
        pv.setContentsMargins(4, 4, 4, 4)
        pv.setSpacing(2)
        self.principle_label = QLabel()
        self.principle_label.setWordWrap(True)
        self.principle_label.setStyleSheet("color:#4b5563; font-size:9px;")
        pv.addWidget(self.principle_label)
        left_layout.addWidget(principle)
        left_layout.addStretch(1)
        root.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        tool_bar = QHBoxLayout()
        tool_bar.setSpacing(4)
        self.run_btn = QPushButton("开始")
        self.run_btn.clicked.connect(self.toggle_simulation)
        tool_bar.addWidget(self.run_btn)
        for text, slot in [("随机重置", self.reset_simulation),
                           ("清空", self.clear_field),
                           ("居中", self.center_view)]:
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            tool_bar.addWidget(btn)
        self.gallery_btn = QPushButton("预设")
        self.gallery_btn.clicked.connect(self.open_gallery)
        tool_bar.addWidget(self.gallery_btn)
        tool_bar.addStretch()
        right_layout.addLayout(tool_bar)

        tools_row = QHBoxLayout()
        tools_row.setSpacing(6)

        brush_widget = QWidget()
        brush_layout = QHBoxLayout(brush_widget)
        brush_layout.setContentsMargins(0, 0, 0, 0)
        brush_layout.setSpacing(2)
        lbl_brush = QLabel("画笔:")
        lbl_brush.setFixedWidth(30)
        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setRange(1, 20)
        self.brush_slider.setValue(self.canvas.brush_size)
        self.brush_slider.valueChanged.connect(self.on_brush_change)
        self.brush_input = QLineEdit()
        self.brush_input.setFixedWidth(30)
        self.brush_input.setText(str(self.canvas.brush_size))
        self.brush_input.editingFinished.connect(lambda: self._set_brush_from_input())
        brush_layout.addWidget(lbl_brush)
        brush_layout.addWidget(self.brush_slider, 1)
        brush_layout.addWidget(self.brush_input)
        tools_row.addWidget(brush_widget, 1)

        res_widget = QWidget()
        res_layout = QHBoxLayout(res_widget)
        res_layout.setContentsMargins(0, 0, 0, 0)
        res_layout.setSpacing(2)
        lbl_res = QLabel("网格:")
        lbl_res.setFixedWidth(30)
        self.res_combo = QComboBox()
        self.res_combo.addItems(["128", "256", "512", "1024"])
        self.res_combo.setCurrentText("256")
        self.res_combo.currentTextChanged.connect(self.change_resolution)
        res_layout.addWidget(lbl_res)
        res_layout.addWidget(self.res_combo, 1)
        tools_row.addWidget(res_widget, 1)
        right_layout.addLayout(tools_row)

        right_layout.addWidget(self.canvas, 0, Qt.AlignHCenter | Qt.AlignTop)
        root.addWidget(right, 1)

        self._update_formula_labels()
        self.statusBar().showMessage(
            "就绪 · 左键绘制，右键擦除 · 预设会按当前网格自动缩放"
        )

    def _update_formula_labels(self):
        ki = max(0, min(self.kernel_combo.currentIndex(), len(KERNEL_FORMULAS) - 1))
        gi = max(0, min(self.growth_combo.currentIndex(), len(GROWTH_FORMULAS) - 1))
        self.kernel_combo.setToolTip(
            f"{KERNEL_NAMES[ki]}\n{KERNEL_FORMULAS[ki]}"
        )
        self.growth_combo.setToolTip(
            f"{GROWTH_NAMES[gi]}\n{GROWTH_FORMULAS[gi]}"
        )
        self.principle_label.setText(
            "卷积：U(x) = Σ K(y-x)·A(y) / Σ |K(y-x)|\n"
            f"核：{KERNEL_FORMULAS[ki]}\n"
            f"生长：{GROWTH_FORMULAS[gi]}\n"
            "更新：A ← clip(A + Δt·G(U), 0, 1)"
        )

    def _add_param_row(self, key, meta, slider_value, callback):
        """根据元数据创建滑块+文本框行"""
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        label = QLabel(meta['display'])
        label.setFixedWidth(65)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(*meta['slider_range'])
        slider.setValue(slider_value)
        slider.valueChanged.connect(callback)
        input_widget = QLineEdit()
        input_widget.setFixedWidth(65)
        precision = meta['decimals']
        scale = meta['scale']
        input_widget.setText(f"{slider_value * scale:.{precision}f}")
        slider.valueChanged.connect(lambda v: self._update_input_from_slider(slider, input_widget, scale, precision))
        input_widget.editingFinished.connect(lambda: self._update_slider_from_input(slider, input_widget, scale, precision, callback))
        layout.addWidget(label)
        layout.addWidget(slider, 1)
        layout.addWidget(input_widget)
        return slider, input_widget, row

    def _update_input_from_slider(self, slider, input_widget, scale, precision):
        if input_widget.hasFocus():
            return
        val = slider.value()
        input_widget.setText(f"{val * scale:.{precision}f}")

    def _update_slider_from_input(self, slider, input_widget, scale, precision, callback):
        try:
            val = float(input_widget.text())
            new_val = val / scale
            new_val = max(slider.minimum(), min(slider.maximum(), new_val))
            slider.blockSignals(True)
            slider.setValue(int(round(new_val)))
            slider.blockSignals(False)
            callback()
        except ValueError:
            self._update_input_from_slider(slider, input_widget, scale, precision)

    def _set_brush_from_input(self):
        try:
            val = int(self.brush_input.text())
            val = max(1, min(20, val))
            self.brush_slider.setValue(val)
            self.canvas.brush_size = val
        except ValueError:
            self.brush_input.setText(str(self.canvas.brush_size))

    def _create_beta_controls(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(2)
        layout.setContentsMargins(0, 0, 0, 0)
        self.beta_sliders = []
        self.beta_labels = []
        self.beta_rows = []
        for i in range(BETA_META['count']):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(2)
            label = QLabel(f"β{i+1}")
            label.setFixedWidth(20)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(*BETA_META['slider_range'])
            slider.setValue(int(self.betas[i] / BETA_META['scale']))
            # β 只在这根滑块真的被拖动时回写，见 _on_beta_changed。
            slider.valueChanged.connect(lambda v, idx=i: self._on_beta_changed(idx, v))
            value_label = QLabel(f"{self.betas[i]:.3f}")
            value_label.setFixedWidth(48)
            row_layout.addWidget(label)
            row_layout.addWidget(slider, 1)
            row_layout.addWidget(value_label)
            self.beta_sliders.append(slider)
            self.beta_labels.append(value_label)
            self.beta_rows.append(row)
            layout.addWidget(row)
        return container

    def _refresh_labels(self):
        for key, inp in self.inputs.items():
            if inp.hasFocus():
                continue
            meta = PARAM_META[key]
            val = getattr(self, key)
            inp.setText(f"{val:.{meta['decimals']}f}")
        for i, lbl in enumerate(self.beta_labels):
            lbl.setText(f"{self.betas[i]:.3f}")

    def _frame_interval(self):
        return 16 if getattr(self.sim, "_torch_state", None) is not None else 30

    def toggle_simulation(self):
        if self.running:
            self.sim_timer.stop()
            self.run_btn.setText("开始")
            self.running = False
            self.statusBar().showMessage("已暂停 · 左键绘制，右键擦除")
        else:
            self.sim_timer.start(self._frame_interval())
            self.run_btn.setText("暂停")
            self.running = True
            self.statusBar().showMessage(
                "运行中 · " + _BACKEND_LABELS.get(self.sim.active_backend(), "未知后端")
            )

    def reset_simulation(self):
        self.sim.random_state()
        self.canvas.update_display()
        self.statusBar().showMessage("场已随机重置")

    def clear_field(self):
        self.sim.clear_state()
        self.canvas.update_display()
        self.statusBar().showMessage("场已清空")

    def run_simulation(self):
        self.sim.step(self.mu, self.sigma, self.dt, self.growth_type)
        self.canvas.update_display()

    def center_view(self):
        self.canvas.center_on_activity()

    def change_resolution(self, new_size_text):
        new_size = int(new_size_text)
        if new_size == self.sim.field_size:
            return
        if new_size >= 512 and torch is None:
            # 后台预热还没完成（或刚好失败）：给用户一个“在干活”的提示。
            self.statusBar().showMessage("正在启用 GPU 支持（首次约 2 秒）…")
            QApplication.processEvents()
        was_running = self.running
        if self.running:
            self.sim_timer.stop()
        # 重新创建模拟实例
        self.sim = LeniaSimulation(new_size)
        self.sim.set_lut(self.canvas._lut)
        self.canvas.sim = self.sim
        self.canvas.set_field_size(new_size)
        self.canvas._lut = (cm.cubehelix(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        self.update_kernel()
        # Compile the brush kernel before the first interactive stroke.
        self.sim.draw_points_batch(np.zeros((1, 3), dtype=np.float32), 1)
        self.sim.random_state()
        self.canvas.update_display()
        self.kernel_preview.update_preview(self.sim.get_kernel_preview())
        self.statusBar().showMessage(f"网格已切换为 {new_size}²")
        if was_running:
            self.sim_timer.start(self._frame_interval())

    def update_kernel(self):
        self.sim.update_kernel(self.R, self.num_rings, self.rho, self.omega, self.betas,
                               self.kernel_type)
        self.kernel_preview.update_preview(self.sim.get_kernel_preview())

    def update_beta_visibility(self):
        n = self.num_rings
        for i in range(BETA_META['count']):
            # 原版核用 betas 做环振幅，旧的高斯环用 ρ/ω；两者都显示 β
            self.beta_rows[i].setVisible(i < n)

    def _read_all_params(self):
        """从界面回读参数。

        β 不在这里回读：滑块步长 0.001 装不下预设里的 4 位小数（1.2487 → 1.249），
        而 on_param 会因为任何参数变化被调用，等于任何一次微调都会静默改写 β。
        β 只由它自己那根滑块写回，见 _on_beta_changed。
        """
        for key in PARAM_META:
            meta = PARAM_META[key]
            setattr(self, key, self.sliders[key].value() * meta['scale'])
        self.kernel_type = self.kernel_combo.currentIndex()
        self.growth_type = self.growth_combo.currentIndex()

    def _on_beta_changed(self, index, slider_value):
        if self._batch_update:
            return          # 载入预设期间滑块是被程序设值的，别覆盖高精度 β
        self.betas[index] = slider_value * BETA_META['scale']
        self.on_param()

    def on_param(self):
        if self._batch_update:
            return
        self._read_all_params()
        self._refresh_labels()
        self._update_formula_labels()
        self.update_beta_visibility()
        self.update_kernel()

    def on_growth(self):
        if self._batch_update:
            return
        self._read_all_params()
        self._refresh_labels()
        self._update_formula_labels()

    def on_brush_change(self):
        size = self.brush_slider.value()
        self.canvas.brush_size = size
        self.brush_input.setText(str(size))

    def closeEvent(self, event):
        self.sim_timer.stop()
        event.accept()

    # ================== 预设画廊 ==================
    def open_gallery(self):
        if hasattr(self, '_gallery_popup') and self._gallery_popup.isVisible():
            self._gallery_popup.hide()
            return
        # Qt.Popup 会在点击外部时先自行隐藏；如果这个点击正好落在“预设”
        # 按钮上，不要再立刻打开一个新弹层。
        if time.monotonic() - self._gallery_hidden_at < 0.2:
            return
        gallery = PresetGallery(self)
        gallery.show()
        self._center_gallery(gallery)
        # showEvent 可能再调整弹层尺寸，事件循环后按最终尺寸再居中一次。
        QTimer.singleShot(0, lambda: self._center_gallery(gallery))
        gallery.raise_()
        self._gallery_popup = gallery

    def _center_gallery(self, gallery):
        if not gallery.isVisible():
            return
        # 居中到图像，而不是挂在“预设”按钮下方跑出窗口。
        canvas_tl = self.canvas.mapToGlobal(QPoint(0, 0))
        x = canvas_tl.x() + (self.canvas.width() - gallery.width()) // 2
        y = canvas_tl.y() + (self.canvas.height() - gallery.height()) // 2
        window = self.frameGeometry()
        x = max(window.left() + 8,
                min(x, window.right() - gallery.width() - 8))
        y = max(window.top() + 8,
                min(y, window.bottom() - gallery.height() - 8))
        screen = gallery.screen().availableGeometry()
        x = max(screen.left() + 8, min(x, screen.right() - gallery.width() - 8))
        y = max(screen.top() + 8, min(y, screen.bottom() - gallery.height() - 8))
        gallery.move(x, y)

    @staticmethod
    def _resize_preset_state(state, target):
        """把预设状态按环面周期双线性重采样到当前网格。"""
        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("Lenia preset state must be 2-D")
        if arr.shape == (target, target):
            return np.ascontiguousarray(arr)
        h, w = arr.shape
        ys = (np.arange(target, dtype=np.float32) + 0.5) * h / target - 0.5
        xs = (np.arange(target, dtype=np.float32) + 0.5) * w / target - 0.5
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        wy = (ys - y0).astype(np.float32)[:, None]
        wx = (xs - x0).astype(np.float32)[None, :]
        y0 %= h
        x0 %= w
        y1 = (y0 + 1) % h
        x1 = (x0 + 1) % w
        return np.ascontiguousarray(
            arr[y0[:, None], x0[None, :]] * (1.0 - wy) * (1.0 - wx)
            + arr[y0[:, None], x1[None, :]] * (1.0 - wy) * wx
            + arr[y1[:, None], x0[None, :]] * wy * (1.0 - wx)
            + arr[y1[:, None], x1[None, :]] * wy * wx
        )

    def _apply_preset_data(self, data):
        params = data['params']
        defaults = [PARAM_META['R']['default'], PARAM_META['num_rings']['default'],
                    PARAM_META['rho']['default'], PARAM_META['omega']['default']] + \
                   [BETA_META['default']]*6 + \
                   [PARAM_META['mu']['default'], PARAM_META['sigma']['default'],
                    PARAM_META['dt']['default'], 256, 0, 0]
        if len(params) < 16:
            params = list(params) + defaults[len(params):]
        else:
            params = list(params[:16])
        R, rings, rho, omega, *rest = params
        betas = rest[:6]
        mu, sigma, dt = rest[6], rest[7], rest[8]
        growth_type, kernel_type = int(rest[10]), int(rest[11])
        source_size = int(data['state'].shape[0])
        target_size = self.sim.field_size
        resolution_scale = target_size / max(1, source_size)

        was_running = self.running
        if self.running:
            self.sim_timer.stop()

        # Lenia 的核半径 R 以网格像素为单位；换分辨率时 R 必须按比例缩放，
        # 否则 256 下成形的参数到了 512 会变成“半径减半”的另一种动力学。
        self.R = max(1, min(PARAM_META['R']['slider_range'][1],
                            int(round(float(R) * resolution_scale))))
        raw_values = (self.R, int(rings), float(rho), float(omega),
                      float(mu), float(sigma), float(dt))
        (self.R, self.num_rings, self.rho, self.omega,
         self.betas, self.kernel_type) = validate_kernel_params(
            self.R, rings, rho, omega, betas, kernel_type)
        self.mu = clamp_param('mu', mu)
        self.sigma = clamp_param('sigma', sigma)
        self.dt = clamp_param('dt', dt)
        self.growth_type = max(0, min(int(growth_type), len(GROWTH_NAMES) - 1))
        clamped_values = (self.R, self.num_rings, self.rho, self.omega,
                          self.mu, self.sigma, self.dt)
        preset_adjusted = any(abs(a - b) > 1e-9
                              for a, b in zip(raw_values, clamped_values))

        self._batch_update = True
        for key in PARAM_META:
            meta = PARAM_META[key]
            self.sliders[key].setValue(int(round(getattr(self, key) / meta['scale'])))
        for i in range(BETA_META['count']):
            self.beta_sliders[i].setValue(int(round(self.betas[i] / BETA_META['scale'])))
        self.kernel_combo.setCurrentIndex(self.kernel_type)
        self.growth_combo.setCurrentIndex(self.growth_type)
        self._batch_update = False

        self._refresh_labels()
        self._update_formula_labels()
        self.update_beta_visibility()

        self.sim.set_state_numpy(
            self._resize_preset_state(data['state'], target_size)
        )
        self.update_kernel()
        self.canvas.update_display()
        self.statusBar().showMessage(
            f"已加载预设 · 状态 {source_size}² → 当前 {target_size}²"
            + ("（越界参数已夹到界面范围）" if preset_adjusted else "")
        )

        if was_running:
            self.sim_timer.start(self._frame_interval())


class PresetGallery(QWidget):
    """预设画廊：单击选择，双击加载并关闭；再点“预设”按钮也关闭。"""
    class Thumbnail(QWidget):
        clicked = Signal(str)

        def __init__(self, name, state_arr, parent=None):
            super().__init__(parent)
            self.name = name
            self._state = state_arr
            self._selected = False
            self._cached_scaled = None
            self._cached_s = 0
            self._thumb_source = None
            self.setCursor(Qt.PointingHandCursor)
            self.setToolTip(name)

        def paintEvent(self, event):
            s = self.width()
            if self._cached_scaled is None or self._cached_s != s:
                arr = self._state
                fs = arr.shape[0]
                active = arr > 0.05
                if active.any():
                    ys, xs = np.nonzero(active)
                    cy = np.arctan2(np.mean(np.sin(2*np.pi*ys/fs)), np.mean(np.cos(2*np.pi*ys/fs))) / (2*np.pi) * fs
                    cx = np.arctan2(np.mean(np.sin(2*np.pi*xs/fs)), np.mean(np.cos(2*np.pi*xs/fs))) / (2*np.pi) * fs
                    arr = np.roll(arr, shift=(int(round(fs/2 - cy)), int(round(fs/2 - cx))), axis=(0, 1))
                # 正方形裁切：以内容外接框为准，短边用黑边补齐，保证格子里是正方形快照
                inner = arr > 0.05
                if inner.any():
                    ys, xs = np.nonzero(inner)
                    y0, y1 = int(ys.min()), int(ys.max()) + 1
                    x0, x1 = int(xs.min()), int(xs.max()) + 1
                    side = int(max(y1 - y0, x1 - x0) * 1.18) + 2
                    side = min(side, fs)
                    cyi, cxi = (y0 + y1) // 2, (x0 + x1) // 2
                    sy0, sx0 = cyi - side // 2, cxi - side // 2
                    canvas = np.zeros((side, side), dtype=arr.dtype)
                    dy = max(0, -sy0)
                    dx = max(0, -sx0)
                    sy0c, sx0c = max(0, sy0), max(0, sx0)
                    sy1c, sx1c = min(fs, sy0 + side), min(fs, sx0 + side)
                    canvas[dy:dy + (sy1c - sy0c), dx:dx + (sx1c - sx0c)] = arr[sy0c:sy1c, sx0c:sx1c]
                    arr = canvas
                arr_clip = np.clip(arr * 255, 0, 255).astype(np.uint8)
                h, w = arr_clip.shape
                # QImage 不复制外部缓冲区：这里直接引用 NumPy 内存，并在 scaled()
                # 复制完成前由 self._thumb_source 保活（scaled 的结果自带独立数据）。
                # 不再 tobytes()，省掉一次 64 KB 拷贝（AGENTS.md：避免 QImage 双拷贝）。
                self._thumb_source = arr_clip
                qimg = QImage(arr_clip.data, w, h, w, QImage.Format_Grayscale8)
                self._cached_scaled = qimg.scaled(s, s, Qt.IgnoreAspectRatio,
                                                  Qt.SmoothTransformation)
                self._thumb_source = None
                self._cached_s = s
            painter = QPainter(self)
            painter.drawImage(0, 0, self._cached_scaled)
            painter.setPen(QPen(QColor(0x55, 0x55, 0x55), 1))
            painter.drawRect(0, 0, s - 1, s - 1)
            if self._selected:
                painter.setPen(QPen(QColor(0xFF, 0xD7, 0x00), 2))
                painter.drawRect(1, 1, s - 3, s - 3)
            painter.setPen(Qt.white)
            f = painter.font()
            f.setPointSize(8)
            painter.setFont(f)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(self.name)
            th = fm.height()
            painter.fillRect(2, 2, min(tw+8, s-4), th+2, QColor(0,0,0,160))
            painter.drawText(QRect(4, 2, min(tw+8, s-4)-4, th), Qt.AlignLeft|Qt.AlignVCenter, self.name)

        def mousePressEvent(self, event):
            self.clicked.emit(self.name)

        def mouseDoubleClickEvent(self, event):
            self.clicked.emit('\0' + self.name)

    class GridWidget(QWidget):
        GAP = 4

        def __init__(self, cell_size, parent=None):
            super().__init__(parent)
            self.cell_size = cell_size
            self.cols = 1
            self._thumbnails = []
            self.setStyleSheet("background: #ffffff;")

        def set_layout_data(self, cols, thumb_data, cell_size=None, reuse=False):
            if cell_size:
                self.cell_size = cell_size
            self.cols = cols
            if not reuse:
                for w, _, _ in self._thumbnails:
                    # 先隐藏再断开父子关系，否则 setParent(None) 会把它变成独立窗口
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()
            self._thumbnails = thumb_data
            size = max(1, self.cell_size - self.GAP)
            for w, _, _ in self._thumbnails:
                w.setParent(self)
                w.setFixedSize(size, size)
                w.show()
            self._place_children()
            rows = max((r for _, r, _ in self._thumbnails), default=0) + 1
            self.setMinimumSize(cols * self.cell_size, rows * self.cell_size)
            self.updateGeometry()

        def _place_children(self):
            if not self._thumbnails:
                return
            grid_w = self.cols * self.cell_size
            offset = max(0, (self.width() - grid_w) // 2)
            half = self.GAP // 2
            for w, r, c in self._thumbnails:
                w.move(offset + c * self.cell_size + half,
                       r * self.cell_size + half)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._place_children()

        def paintEvent(self, event):
            super().paintEvent(event)
            # 网格线由每个缩略图自己画边框，避免最后一行出现多余的空格子
            return

    FAMILIES = [("O", "球形科 Orbidae"), ("S", "盾形科 Scutidae"), ("P", "有翼科 Pterifera"),
                ("H", "卷形科 Helicidae"), ("G", "雙子科 Geminidae"), ("K", "冠形科 Kronidae"),
                ("V", "輪形科 Volvidae"), ("R", "放射科 Radidae"), ("A", "星形科 Astridae"),
                ("Q", "方形科 Quadridae"), ("C", "環形科 Circidae"), ("D", "齒形科 Dentidae"),
                ("F", "瓣形科 Folidae")]
    CLASSIC_PREFIX = "经典-"

    @classmethod
    def family_of(cls, name):
        """从 `经典-<中文名>-<编号>` 的编号里取科名首字母，例如 2S2 -> S。"""
        if not name.startswith(cls.CLASSIC_PREFIX):
            return None
        for seg in reversed(name[len(cls.CLASSIC_PREFIX):].split("-")):
            if not re.fullmatch(r"[~A-Za-z0-9+]+", seg):
                continue
            m = re.match(r"^~?(\d*)([A-Za-z]{1,2})", seg)
            if m:
                return m.group(2)[0].upper()
        return "?"

    def __init__(self, app_window):
        super().__init__()
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.setObjectName("presetGallery")
        self.setStyleSheet(
            "QWidget#presetGallery { background: #ffffff;"
            " border: 1px solid #b8bec8; border-radius: 6px; }"
        )
        self.app = app_window
        self._presets = {}
        self._selected = None
        self._cell_size = 92
        self._grids = []
        self._family_filter = None
        self._rings_filter = None
        # 记住上次关闭时的标签页 / 筛选 / 滚动位置 / 选中项
        self._settings = QSettings("PySideTools", "LeniaPresets")
        self._saved_tab = 0
        self._pending_scroll = []
        self._restore_state()

        self.resize(600, 600)

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(10, 10, 10, 10)

        header = QHBoxLayout()
        header.setSpacing(6)
        title_label = QLabel("预设库")
        title_label.setStyleSheet("font-size: 15px; font-weight: 600;")
        header.addWidget(title_label)
        hint = QLabel("单击选择 · 双击加载并关闭 · 再点预设关闭")
        hint.setStyleSheet("color: #6b7280; font-size: 9px;")
        header.addWidget(hint)
        header.addStretch()
        main_layout.addLayout(header)

        tb = QHBoxLayout()
        tb.setContentsMargins(0, 0, 0, 4)
        for txt, slot in [("保存当前", self._save_current),
                          ("重命名", self._rename_selected),
                          ("删除", self._delete_selected)]:
            btn = QPushButton(txt)
            btn.clicked.connect(slot)
            tb.addWidget(btn)
        tb.addStretch()
        main_layout.addLayout(tb)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self._refresh_content()

    MAX_COLS = 6
    CELL_SIZE = 92

    def _restore_state(self):
        s = self._settings
        try:
            self._saved_tab = max(0, int(s.value("gallery/tab", 0)))
        except (TypeError, ValueError):
            self._saved_tab = 0
        rings = s.value("gallery/rings", "all")
        try:
            self._rings_filter = None if rings in (None, "", "all") else int(rings)
        except (TypeError, ValueError):
            self._rings_filter = None
        fam = s.value("gallery/family", "all")
        self._family_filter = None if fam in (None, "", "all") else str(fam)
        sel = s.value("gallery/selected", "")
        self._selected = str(sel) if sel else None
        self._pending_scroll = [int(s.value("gallery/scroll0", 0) or 0),
                                int(s.value("gallery/scroll1", 0) or 0)]

    def _save_state(self):
        s = self._settings
        tab = self.tabs.currentIndex()
        s.setValue("gallery/tab", tab if tab >= 0 else 0)
        s.setValue("gallery/rings", "all" if self._rings_filter is None else str(self._rings_filter))
        s.setValue("gallery/family", "all" if self._family_filter is None else str(self._family_filter))
        for i, entry in enumerate(self._grids):
            s.setValue(f"gallery/scroll{i}", entry["scroll"].verticalScrollBar().value())
        s.setValue("gallery/selected", self._selected or "")
        s.sync()

    def _restore_scroll(self):
        """滚动条范围要等布局算完才准，分几次补设置。"""
        for i, entry in enumerate(self._grids):
            v = self._pending_scroll[i] if i < len(self._pending_scroll) else 0
            if v <= 0:
                continue
            sb = entry["scroll"].verticalScrollBar()
            for delay in (0, 30, 150):
                QTimer.singleShot(delay, lambda s=sb, val=v: s.setValue(val))

    def hideEvent(self, e):
        self._save_state()
        self.app._gallery_hidden_at = time.monotonic()
        super().hideEvent(e)

    def closeEvent(self, e):
        self._save_state()
        super().closeEvent(e)

    def _grid_metrics(self):
        """返回 (列数, 格子边长)：格子固定 100px，每行最多 6 个。"""
        avail = max(240, self.width() - 2 * 8 - 22)
        cols = max(2, min(self.MAX_COLS, int(avail // self.CELL_SIZE)))
        return cols, self.CELL_SIZE

    def _make_page(self, items, combo_items=None, current=None, group_key=None,
                   group_label="科：", filter_attr="_family_filter"):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        combo = None
        if combo_items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel(group_label))
            combo = QComboBox()
            for text, key in combo_items:
                combo.addItem(text, key)
            if current is not None:
                idx = combo.findData(current)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            row.addWidget(combo, 1)
            lay.addLayout(row)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        sc.setStyleSheet(
            "QScrollArea { background: #ffffff; border: none; }"
            "QScrollArea > QWidget > QWidget { background: #ffffff; }"
        )
        grid = self.GridWidget(self._cell_size)
        sc.setWidget(grid)
        lay.addWidget(sc, 1)

        entry = {"page": page, "scroll": sc, "grid": grid, "combo": combo,
                 "items": list(items), "shown": list(items), "group_key": group_key,
                 "filter_attr": filter_attr}
        self._grids.append(entry)
        if combo is not None:
            combo.currentIndexChanged.connect(lambda _i, e=entry: self._on_group_changed(e))
            self._on_group_changed(entry)
        else:
            self._fill_grid(entry, entry["items"])
        return page

    def _on_group_changed(self, entry):
        key = entry["combo"].currentData()
        setattr(self, entry.get("filter_attr") or "_family_filter", key)
        if entry["group_key"] is not None:
            if key is None:
                items = entry["items"]
            else:
                items = [it for it in entry["items"] if entry["group_key"](*it) == key]
        else:
            items = entry["items"]
        self._fill_grid(entry, items)

    def _fill_grid(self, entry, items):
        entry["shown"] = list(items)
        cols, cell = self._grid_metrics()
        self._cell_size = cell
        thumbs = []
        for i, (n, d) in enumerate(items):
            t = self.Thumbnail(n, d['state'])
            t.clicked.connect(self._on_thumbnail_clicked)
            if self._selected == n:
                t._selected = True
            thumbs.append((t, i // cols, i % cols))
        entry["grid"].set_layout_data(cols, thumbs, cell)

    def _refresh_content(self):
        keep_tab = self.tabs.currentIndex() if self.tabs.count() else self._saved_tab
        if self._grids:
            self._pending_scroll = [e["scroll"].verticalScrollBar().value() for e in self._grids]
        self.tabs.clear()
        self._grids = []
        self._presets = PresetGallery.load_preset_dict()
        custom, classics = [], []
        for n, d in self._presets.items():
            (classics if n.startswith(self.CLASSIC_PREFIX) else custom).append((n, d))
        custom.sort(key=lambda x: x[0])
        classics.sort(key=lambda x: x[0])

        # 自定义：按环数分组
        by_rings = {}
        for n, d in custom:
            by_rings.setdefault(int(d['params'][1]), []).append((n, d))
        custom_combo = [(f"全部 ({len(custom)})", None)]
        for rings in sorted(by_rings):
            custom_combo.append((f"{rings} 环 ({len(by_rings[rings])})", rings))

        # 经典：按科分组
        fams = {}
        for n, d in classics:
            fams.setdefault(self.family_of(n), []).append((n, d))
        names = dict(self.FAMILIES)
        classic_combo = [(f"全部 ({len(classics)})", None)]
        for fam, _label in self.FAMILIES:
            if fam in fams:
                classic_combo.append((f"{fam} {names[fam]} ({len(fams[fam])})", fam))
        if "?" in fams:
            classic_combo.append((f"? 未归类 ({len(fams['?'])})", "?"))

        rings_key = lambda n, d: int(d['params'][1])
        self.tabs.addTab(self._make_page(custom, custom_combo, self._rings_filter,
                                         rings_key, group_label="环数：",
                                         filter_attr="_rings_filter"),
                         f"自定义 ({len(custom)})")
        self.tabs.addTab(self._make_page(classics, classic_combo, self._family_filter,
                                         lambda n, d: self.family_of(n), group_label="科：",
                                         filter_attr="_family_filter"),
                         f"经典 ({len(classics)})")
        if not self._presets:
            lab = QLabel("暂无预设，请先保存")
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet("color:#888; font-size:16px;")
            self.tabs.addTab(lab, "空")
        elif 0 <= keep_tab < self.tabs.count():
            self.tabs.setCurrentIndex(keep_tab)
        self._restore_scroll()

    def _relayout(self, entry):
        thumbs = entry["grid"]._thumbnails
        if not thumbs:
            return
        cols, cell = self._grid_metrics()
        self._cell_size = cell
        data = [(w, i // cols, i % cols) for i, (w, _, _) in enumerate(thumbs)]
        entry["grid"].set_layout_data(cols, data, cell, reuse=True)

    def showEvent(self, e):
        super().showEvent(e)
        # 与 600×600 画布同尺寸；不再按内容宽度撑出窗口。
        parent = self.app
        if parent is not None:
            w = max(480, min(parent.width() - 60, 600))
            h = max(380, min(parent.height() - 110, 600))
            if (self.width(), self.height()) != (w, h):
                self.resize(w, h)
        self._restore_scroll()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        for entry in self._grids:
            self._relayout(entry)

    def _on_thumbnail_clicked(self, name):
        if name.startswith('\0'):
            real = name[1:]
            if real in self._presets:
                self.app._apply_preset_data(self._presets[real])
                self.app.statusBar().showMessage(f"已加载预设：{real}")
                self.hide()
            return
        self._selected = name
        for entry in self._grids:
            for w, _, _ in entry["grid"]._thumbnails:
                if isinstance(w, self.Thumbnail):
                    w._selected = (w.name == name)
                    w._cached_scaled = None
                    w.update()

    def _persist(self, presets, action="保存"):
        """写盘失败时给用户一个对话框，不要让异常冒到 Qt 槽里。"""
        try:
            PresetGallery.save_preset_dict(presets)
            return True
        except Exception as exc:      # noqa: BLE001 - 只读盘/磁盘满/文件损坏都要提示
            QMessageBox.warning(self, f"{action}失败", str(exc))
            return False

    def _save_current(self):
        name, ok = QInputDialog.getText(self, "保存预设", "名称：")
        if not ok or not name.strip():
            return
        name = name.strip()
        ps = PresetGallery.load_preset_dict()
        if name in ps:
            r = QMessageBox.question(self, "覆盖", f"'{name}'已存在，覆盖？",
                                     QMessageBox.Yes | QMessageBox.No)
            if r == QMessageBox.No:
                return
        ps[name] = {
            'state': np.copy(self.app.sim.get_state_numpy()),
            'params': np.array([
                self.app.R, self.app.num_rings,
                self.app.rho, self.app.omega,
                *self.app.betas,
                self.app.mu, self.app.sigma,
                self.app.dt, self.app.sim.field_size,
                self.app.growth_type, self.app.kernel_type
            ], dtype=np.float32)
        }
        if not self._persist(ps):
            return
        self._refresh_content()

    def _delete_selected(self):
        if not self._selected:
            return
        r = QMessageBox.question(self, "确认", f"删除'{self._selected}'?",
                                 QMessageBox.Yes | QMessageBox.No)
        if r == QMessageBox.No:
            return
        ps = PresetGallery.load_preset_dict()
        ps.pop(self._selected, None)
        if not self._persist(ps, "删除"):
            return
        self._selected = None
        self._refresh_content()

    def _rename_selected(self):
        if not self._selected:
            return
        ps = PresetGallery.load_preset_dict()
        old = self._selected
        new, ok = QInputDialog.getText(self, "重命名", "新名称：", text=old)
        if not ok or not new.strip() or new.strip() == old:
            return
        new = new.strip()
        if new in ps:
            QMessageBox.warning(self, "失败", f"'{new}'已存在")
            return
        ps[new] = ps.pop(old)
        if not self._persist(ps, "重命名"):
            return
        self._selected = new
        self._refresh_content()

    @staticmethod
    def load_preset_dict():
        """读预设库。文件损坏时返回空字典并记下原因，不让画廊整个崩掉。"""
        global _PRESET_LOAD_ERROR
        presets = {}
        try:
            with np.load(PRESET_FILE, allow_pickle=False) as data:
                names = {k.rsplit('_', 1)[0] for k in data.keys()
                         if k.endswith('_state') or k.endswith('_params')}
                for name in names:
                    state_key = f"{name}_state"
                    params_key = f"{name}_params"
                    if state_key in data and params_key in data:
                        presets[name] = {
                            'state': data[state_key],
                            'params': data[params_key]
                        }
        except FileNotFoundError:
            _PRESET_LOAD_ERROR = None
            return presets
        except Exception as exc:      # 截断/损坏的 npz 会抛 BadZipFile、EOFError 等
            _PRESET_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
            return {}
        _PRESET_LOAD_ERROR = None
        return presets

    @staticmethod
    def save_preset_dict(preset_dict):
        """先写临时文件再原子替换；读失败过就拒绝覆盖，避免吞掉整库。"""
        if _PRESET_LOAD_ERROR:
            raise RuntimeError(
                f"预设库读取失败（{_PRESET_LOAD_ERROR}），为免覆盖已有数据已取消保存。\n"
                f"请修复或移走这个文件后重试：{PRESET_FILE}"
            )
        save_dict = {}
        for n, d in preset_dict.items():
            save_dict[f"{n}_state"] = d['state']
            save_dict[f"{n}_params"] = d['params']
        tmp = PRESET_FILE + ".tmp"
        try:
            # 传文件对象：直接传文件名时 numpy 会自动补 .npz 后缀，临时文件名就对不上了。
            with open(tmp, "wb") as handle:
                np.savez_compressed(handle, **save_dict)
            os.replace(tmp, PRESET_FILE)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

if __name__ == "__main__":
    raise SystemExit(run_app(LeniaApp, gl=True))
