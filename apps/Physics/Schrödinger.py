import queue
import threading
import time

from common.qt_base import (FPSCounter, QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                            QMainWindow, QMessageBox, QOpenGLWidget, QPushButton, QScrollArea, QSizePolicy,
                            QTextEdit, QTimer, QVBoxLayout, QWidget, Qt, LabeledSlider, Signal, math, run_app)
from common.numpy_base import (np)
from common.taichi_base import (ti, tm)
from common.opengl_base import (GL_CLAMP_TO_EDGE, GL_COLOR_BUFFER_BIT, GL_LINEAR, GL_NEAREST, GL_QUADS, GL_RGBA, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_UNSIGNED_BYTE, glBegin, glBindTexture, glClear, glEnable, glEnd, glGenTextures, glTexCoord2f, glTexImage2D, glTexSubImage2D, glTexParameteri, glVertex2f, glViewport)
from PySide6.QtWidgets import QDialog
from support.physics.schrodinger_ssfm import (BC_CODES, BC_LABELS, DIRICHLET, NEUMANN,
                                              SplitStepSchrodinger, prefetch_torch)

ti.init(arch=ti.gpu, default_fp=ti.f32, kernel_profiler=False, offline_cache=False, advanced_optimization=True)

# 启动阶段就在后台导入 torch：和下面的 ti.init、kernel 预热重叠，窗口出现前
# 导完并 join（见 MainWindow），运行期不会再出现导入抖动。
_SSFM_PREFETCH = threading.Thread(
    target=prefetch_torch, name="ssfm-prefetch", daemon=True)
_SSFM_PREFETCH.start()

# ── 结构体定义 ─────────────────────────
PotentialParams = ti.types.struct(
    strength=ti.f32,
    preset=ti.i32,          # 0:双缝, 1:单缝, 2:圆形势, 3:方势, 4:自定义
    barrier_thickness=ti.f32,
    single_slit_width=ti.f32,
    double_slit_width=ti.f32,
    double_slit_separation=ti.f32,
    radius=ti.f32,
    square_size=ti.f32
)
WavePacketParams = ti.types.struct(
    momentum=ti.f32,
    width=ti.f32,
    center_x=ti.f32,
    center_y=ti.f32,
    direction=ti.f32
)
SimulationParams = ti.types.struct(
    time_step=ti.f32,
    steps_per_frame=ti.i32
)

potential_params = PotentialParams.field(shape=())
wave_packet_params = WavePacketParams.field(shape=())
simulation_params = SimulationParams.field(shape=())

resolution = (1080, 540)
lut_size = 720

custom_potential_field = ti.field(dtype=ti.f32, shape=resolution)

# ── 自定义势能编译器 ──────────────────────
class CustomPotentialCompiler:
    def __init__(self):
        self.globals_dict = {
            'math': math, 'np': np, 'ti': ti, 'tm': tm,
            'sin': math.sin, 'cos': math.cos, 'exp': math.exp,
            'sqrt': math.sqrt, 'abs': abs, 'pi': math.pi, 'e': math.e
        }

    def compile_potential(self, code_str, width, height):
        """编译用户输入的势能函数。

        注意：exec 只是执行用户自己写的本地代码，**不是**安全沙箱；
        如果以后要把编辑器开放给外部输入，需要换成受限的表达式求值。
        """
        try:
            ns = dict(self.globals_dict)
            body = "\n".join("    " + line if line.strip() else "" for line in code_str.splitlines())
            func_code = f"""
def potential_func(x, y, width={width}, height={height}):
{body}
    return result
"""
            exec(func_code, ns)
            potential_func = ns['potential_func']

            x_coords = np.linspace(0, width - 1, width)
            y_coords = np.linspace(0, height - 1, height)
            X, Y = np.meshgrid(x_coords, y_coords, indexing='ij')

            # 快路径：整段表达式能直接吃 numpy 数组（用 np.where 之类的写法）。
            # 返回标量（比如 result = 1.0）时直接广播成整张图，不必退回逐点。
            try:
                values = np.asarray(potential_func(X, Y), dtype=np.float32)
                if values.shape == ():
                    values = np.full((width, height), float(values), dtype=np.float32)
                if values.shape == (width, height) and np.all(np.isfinite(values)):
                    return np.ascontiguousarray(values), None
            except Exception:
                pass

            # 慢路径：逐点求值（用户写的是普通 Python 标量运算时走这里）。
            # 求值失败不再悄悄填 0——否则势能图会多出一个没有来源的洞。
            potential_values = np.zeros((width, height), dtype=np.float32)
            for i in range(width):
                for j in range(height):
                    try:
                        potential_values[i, j] = float(potential_func(X[i, j], Y[i, j]))
                    except Exception as exc:
                        return None, f"x={X[i, j]:.1f}, y={Y[i, j]:.1f} 处求值失败: {exc}"
            # float(nan) / float(inf) 不会抛异常，得单独查：非有限的 V
            # 会污染波函数，也会让 |V|max 和 RK4 子步失去意义。
            invalid = ~np.isfinite(potential_values)
            if invalid.any():
                i, j = np.argwhere(invalid)[0]
                return None, (f"x={X[i, j]:.1f}, y={Y[i, j]:.1f} 处势能不是有限数"
                              f"（{potential_values[i, j]}）")
            return potential_values, None
        except Exception as e:
            return None, str(e)

potential_compiler = CustomPotentialCompiler()

# ── OKLAB 矩阵 ──────────────────────────
lms_matrix_inv = ti.Matrix([
    [1.0, 0.3963377774, 0.2158037573],
    [1.0, -0.1055613458, -0.0638541728],
    [1.0, -0.0894841775, -1.2914855480]
])
rgb_matrix_inv = ti.Matrix([
    [4.0767416621, -3.3077115913, 0.2309699292],
    [-1.2684380046, 2.6097574011, -0.3413193965],
    [-0.0041960863, -0.7034186147, 1.7076147010]
])

# ── 场定义 ──────────────────────────────
psi = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
k1 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
k2 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
k3 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
k4 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
y_temp1 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
y_temp2 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
y_temp3 = ti.Vector.field(2, dtype=ti.f32, shape=resolution)
potential_temp = ti.field(dtype=ti.f32, shape=resolution)
potential_absmax = ti.field(dtype=ti.f32, shape=())
# 一个像素一个 u32（RGBA 各一字节）比 Vector(4,u8) 的 to_numpy 快一倍，
# 2.3 MB 的帧纹理每帧都要回传，这里省下约 0.6 ms。
texture_output = ti.field(dtype=ti.u32, shape=(resolution[1], resolution[0]))
hue_lut = ti.Vector.field(3, dtype=ti.f32, shape=lut_size)

# ── 参数初始化 ──────────────────────────
@ti.kernel
def init_parameters():
    potential_params[None].strength = 1.0
    potential_params[None].preset = 0
    potential_params[None].barrier_thickness = 5.0
    potential_params[None].single_slit_width = 50.0
    potential_params[None].double_slit_width = 10.0
    potential_params[None].double_slit_separation = 50.0
    potential_params[None].radius = 50.0
    potential_params[None].square_size = 120.0

    wave_packet_params[None].momentum = 250.0
    wave_packet_params[None].width = 0.5
    wave_packet_params[None].center_x = 0.3
    wave_packet_params[None].center_y = 0.5
    wave_packet_params[None].direction = 0.0

    simulation_params[None].time_step = 0.2
    simulation_params[None].steps_per_frame = 12

# ── 势能函数 (强度可为负) ────────────────
@ti.func
def potential(p):
    result = 0.0
    preset = potential_params[None].preset

    if preset == 0:                     # 双缝
        barrier_center_x = resolution[0] / 2
        barrier_thickness = potential_params[None].barrier_thickness
        if ti.abs(p[0] - barrier_center_x) < barrier_thickness / 2:
            slit_sep = potential_params[None].double_slit_separation
            slit_w = potential_params[None].double_slit_width
            c1 = resolution[1] / 2 - slit_sep / 2
            c2 = resolution[1] / 2 + slit_sep / 2
            half = slit_w / 2
            # 半开区间 [lo, hi)：两条缝落在相同数量的像素上，缝宽 0 时完全不透
            in_slit1 = (p[1] >= c1 - half) and (p[1] < c1 + half)
            in_slit2 = (p[1] >= c2 - half) and (p[1] < c2 + half)
            if not (in_slit1 or in_slit2):
                result = 1.0

    elif preset == 1:                   # 单缝
        barrier_center_x = resolution[0] / 2
        barrier_thickness = potential_params[None].barrier_thickness
        if ti.abs(p[0] - barrier_center_x) < barrier_thickness / 2:
            slit_w = potential_params[None].single_slit_width
            half = slit_w / 2
            cy = resolution[1] / 2
            in_slit = (p[1] >= cy - half) and (p[1] < cy + half)
            if not in_slit:
                result = 1.0

    elif preset == 2:                   # 圆形势 (强度决定正负)
        center = ti.Vector([resolution[0] / 2, resolution[1] / 2])
        rsqr = (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2
        if rsqr < potential_params[None].radius ** 2:
            result = 1.0

    elif preset == 3:                   # 方势：居中的正方形（强度为正=方势垒，为负=方势阱）
        half = potential_params[None].square_size / 2
        if (ti.abs(p[0] - resolution[0] / 2) < half
                and ti.abs(p[1] - resolution[1] / 2) < half):
            result = 1.0

    elif preset == 4:                   # 自定义势能
        result = custom_potential_field[int(p[0]), int(p[1])]

    return result * potential_params[None].strength

# ── 初始波函数 ──────────────────────────
@ti.func
def psi0(p):
    x = (p[0] - resolution[0] * wave_packet_params[None].center_x) / resolution[1]
    y = (p[1] - resolution[1] * wave_packet_params[None].center_y) / resolution[1]
    sigma = wave_packet_params[None].width * 0.1
    r2 = x * x + y * y
    gaussian = 0.1 * ti.exp(-r2 / (2.0 * sigma * sigma)) / (sigma * ti.sqrt(math.pi))
    angle = wave_packet_params[None].direction * math.pi / 180.0
    kx = wave_packet_params[None].momentum * ti.cos(angle)
    ky = wave_packet_params[None].momentum * ti.sin(angle)
    plane_wave = tm.cexp(tm.vec2(0, kx * x + ky * y))
    return gaussian * plane_wave

# ── RK4 子步 ──────────────────────────
@ti.func
def compute_k(i, j, field, potential, bc):
    """五点差分拉普拉斯，墙落在最外圈格点上。

    bc = 0 (Dirichlet)：最外圈格点上 ψ = 0，固定不演化；
    bc = 1 (Neumann)：最外圈格点也是真实自由度，∂ψ/∂n = 0——它的 ghost
    邻点取镜像值（ψ(-1) = ψ(1)），所以墙上是波腹。

    两种边界的计算区域都是格点 0…N-1，切换时盒子大小不变。
    （SSFM 用奇偶镜像网格，墙在最外圈样本外半格处，见
    support/physics/schrodinger_ssfm.py；两套离散各差半格，见技术札记。）
    """
    center = field[i, j]
    lap = -4.0 * center
    if i > 0:
        lap += field[i-1, j]
    elif bc == 1:
        lap += field[i+1, j]
    if i < resolution[0] - 1:
        lap += field[i+1, j]
    elif bc == 1:
        lap += field[i-1, j]
    if j > 0:
        lap += field[i, j-1]
    elif bc == 1:
        lap += field[i, j+1]
    if j < resolution[1] - 1:
        lap += field[i, j+1]
    elif bc == 1:
        lap += field[i, j-1]
    return tm.cdiv(-lap + potential[i, j] * center, tm.vec2(0, 1))

@ti.func
def on_grid(i, j, bc):
    """这个格点是否参与演化：Neumann 全网格，Dirichlet 只有内部。"""
    inside = True
    if bc == 0 and (i == 0 or j == 0
                    or i == resolution[0] - 1 or j == resolution[1] - 1):
        inside = False
    return inside

@ti.kernel
def update_psi(bc: ti.i32, dt: ti.f32):
    """一次 RK4 步。

    Dirichlet 的墙格点固定为 0；Neumann 的墙格点是真实自由度、一起演化。
    中间场（y_temp*）在 Dirichlet 的墙格点上也显式写 0——否则它们会保留
    上一次（比如 Neumann）留下的残值，被邻点的差分 stencil 当成 ghost 读进去。

    这里不再每步重算 potential_temp：它由 compute_potential_field() 在参数
    变化时整张写满（连边界一起），每步重算是白算——一帧 24 个子步就是 24 倍。
    """
    for i, j in ti.ndrange(resolution[0], resolution[1]):
        if on_grid(i, j, bc):
            k1[i, j] = compute_k(i, j, psi, potential_temp, bc)
            y_temp1[i, j] = psi[i, j] + 0.5 * dt * k1[i, j]
        else:
            y_temp1[i, j] = tm.vec2(0, 0)
    for i, j in ti.ndrange(resolution[0], resolution[1]):
        if on_grid(i, j, bc):
            k2[i, j] = compute_k(i, j, y_temp1, potential_temp, bc)
            y_temp2[i, j] = psi[i, j] + 0.5 * dt * k2[i, j]
        else:
            y_temp2[i, j] = tm.vec2(0, 0)
    for i, j in ti.ndrange(resolution[0], resolution[1]):
        if on_grid(i, j, bc):
            k3[i, j] = compute_k(i, j, y_temp2, potential_temp, bc)
            y_temp3[i, j] = psi[i, j] + dt * k3[i, j]
        else:
            y_temp3[i, j] = tm.vec2(0, 0)
    for i, j in ti.ndrange(resolution[0], resolution[1]):
        if on_grid(i, j, bc):
            k4[i, j] = compute_k(i, j, y_temp3, potential_temp, bc)
            psi[i, j] = psi[i, j] + dt * (
                k1[i, j] + 2.0 * k2[i, j] + 2.0 * k3[i, j] + k4[i, j]) / 6.0
        else:
            psi[i, j] = tm.vec2(0, 0)

# ── 色相查找表 ──────────────────────────
@ti.func
def srgb_from_linear_srgb(x):
    xlo = 12.92 * x
    xhi = 1.055 * ti.pow(x, 1.0/2.4) - 0.055
    result = ti.Vector([0.0, 0.0, 0.0])
    for k in ti.static(range(3)):
        result[k] = xlo[k] if x[k] <= 0.0031308 else xhi[k]
    return result

@ti.func
def linear_srgb_from_oklab(c):
    lms_nonlinear = lms_matrix_inv @ c
    lms_cubed = ti.Vector([lms_nonlinear[0]**3, lms_nonlinear[1]**3, lms_nonlinear[2]**3])
    return rgb_matrix_inv @ lms_cubed

@ti.kernel
def init_hue_lut():
    for i in range(lut_size):
        h = i / lut_size
        angle = h * 2 * math.pi
        oklab_color = ti.Vector([0.8, 0.4 * ti.cos(angle), 0.4 * ti.sin(angle)])
        linear_rgb = linear_srgb_from_oklab(oklab_color)
        srgb_color = srgb_from_linear_srgb(linear_rgb)
        for k in ti.static(range(3)):
            srgb_color[k] = max(0.0, min(1.0, srgb_color[k]))
        hue_lut[i] = srgb_color

@ti.kernel
def visualize(show_potential: ti.i32):
    # Write the final RGBA texture directly in image row order.  This avoids
    # a 9 MB float32 copy plus clip/transpose on the CPU every frame.
    tint_scale = 0.25 * ti.cast(show_potential, ti.f32)
    for i, j in psi:
        v = psi[i, j]
        mag = ti.sqrt(v[0]**2 + v[1]**2)
        phase = ti.atan2(v[1], v[0])
        hue = phase / (2.0 * math.pi)
        idx = ti.cast(hue * lut_size, ti.i32) % lut_size
        rgb = hue_lut[idx]
        pot = potential_temp[i, j]
        # 势能很强时 0.25·|V| 会把整块画布刷白；勾掉「显示势能」只留波函数
        color = 1.5 * mag * rgb + tint_scale * ti.abs(pot)
        r = ti.cast(ti.min(1.0, ti.max(0.0, color[0])) * 255.0, ti.u32)
        g = ti.cast(ti.min(1.0, ti.max(0.0, color[1])) * 255.0, ti.u32)
        b = ti.cast(ti.min(1.0, ti.max(0.0, color[2])) * 255.0, ti.u32)
        # 小端序：最低字节是 R，正好对上 GL_RGBA / GL_UNSIGNED_BYTE
        texture_output[j, i] = (r | (g << ti.u32(8)) | (b << ti.u32(16))
                                | (ti.u32(255) << ti.u32(24)))

@ti.kernel
def initialize():
    for i, j in psi:
        psi[i, j] = psi0(ti.Vector([i, j]))

@ti.kernel
def compute_potential_field():
    """把当前势能写满整张网格，同时记下 |V| 的最大值（RK4 稳定性上限要用）。"""
    potential_absmax[None] = 0.0
    for i, j in potential_temp:
        value = potential(ti.Vector([i, j]))
        potential_temp[i, j] = value
        ti.atomic_max(potential_absmax[None], ti.abs(value))

@ti.kernel
def zero_dirichlet_walls():
    """Dirichlet 的墙格点固定为 0（初始化、重置、切换边界后调用）。

    Neumann 不需要这一步：墙格点是真实自由度，由 update_psi 一起演化。
    """
    for j in range(resolution[1]):
        psi[0, j] = tm.vec2(0, 0)
        psi[resolution[0] - 1, j] = tm.vec2(0, 0)
    for i in range(resolution[0]):
        psi[i, 0] = tm.vec2(0, 0)
        psi[i, resolution[1] - 1] = tm.vec2(0, 0)

@ti.kernel
def update_custom_potential_field(potential_array: ti.types.ndarray()):
    for i, j in custom_potential_field:
        custom_potential_field[i, j] = potential_array[i, j]

# ── RK4 步长限制 ─────────────────────
# RK4 沿虚轴的稳定区间是 |λΔt| ≤ 2√2；λ_max = 8 + |V|max（五点拉普拉斯）。
# 取 2.6 留一点余量，只在「强势能 + 大时间步」时才会切子步（默认 dt=0.2、
# |V|≤1 时 m=1，和以前一样快）。
# 注意这是**稳定**判据、不是精度判据：|R(iy)|² = 1 - y⁶(8-y²)/576，y=1.8 时
# 网格尺度的棋盘格模式单步只剩 0.72，一帧就基本被抹掉。它对应 k≈π 的
# 非物理模式；物理波包的 k 远低于 π，色散误差 O(dx²)，不受影响。
RK4_STEP_LIMIT = 2.6
RK4_SUBSTEP_CAP = 16


def rk4_substep_plan(dt, potential_absmax):
    """返回 (实际子步数, 是否被上限截断)。

    稳定判据：(8 + |V|max)·Δt_sub ≤ 2.6。上限 16 是给自定义强势能留的保险——
    触顶时连稳定判据都不再成立，界面上标「精度限制已触顶」。
    """
    limit = RK4_STEP_LIMIT / (8.0 + abs(float(potential_absmax)))
    if limit <= 0.0:
        return 1, False
    required = max(1, int(math.ceil(dt / limit)))
    return min(RK4_SUBSTEP_CAP, required), required > RK4_SUBSTEP_CAP


def rk4_substeps(dt, potential_absmax):
    """只要子步数（测试和界面常用）。"""
    return rk4_substep_plan(dt, potential_absmax)[0]


# ── OpenGL 渲染画布 ───────────────────────
def cover_texcoords(w, h, dpr, target):
    """把纹理按「填满视口」的方式裁切，返回 (u0, v0, u1, v1)。

    视口比目标比例更宽就裁上下，更窄就裁左右——不拉伸、也不留黑边。
    w/h 是逻辑像素，计算前换算成设备像素。
    """
    W = max(1, int(round(w * dpr)))
    H = max(1, int(round(h * dpr)))
    if W / H > target:
        th = target / (W / H)      # 高度方向保留的比例
        tw = 1.0
    else:
        tw = (W / H) / target      # 宽度方向保留的比例
        th = 1.0
    u0 = (1.0 - tw) / 2.0
    v0 = (1.0 - th) / 2.0
    return u0, v0, 1.0 - u0, 1.0 - v0


class AsyncSSFMRunner:
    """Run SSFM/Torch in a worker thread and hand back packed RGBA frames.

    Taichi is deliberately *not* touched here: Taichi 0.7 requires its main
    thread, so only the Torch SSFM path can be moved off the GUI thread.
    """

    def __init__(self, shape, bc, dt, potential, psi, hue_lut, steps,
                 show_potential, frame_budget=0.020):
        self.shape = tuple(shape)
        self.bc = bc
        self.dt = float(dt)
        self.potential = np.ascontiguousarray(potential, dtype=np.float32)
        self.psi = np.ascontiguousarray(psi, dtype=np.complex128)
        self.hue_lut = np.ascontiguousarray(hue_lut, dtype=np.float32)
        self.steps = int(steps)
        self.show_potential = bool(show_potential)
        self.frame_budget = float(frame_budget)
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._frame = None
        self._norm = 0.0
        self._advance = 0.0
        self._total_advance = 0.0
        self._frame_id = 0
        self._error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="ssfm-async", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self, timeout=2.0):
        self._stop.set()
        self._queue.put(("stop",))
        if self._thread.is_alive():
            self._thread.join(timeout)

    def set_steps(self, steps):
        self._queue.put(("steps", int(steps)))

    def set_show_potential(self, visible):
        self._queue.put(("show", bool(visible)))

    def set_dt(self, dt):
        self._queue.put(("dt", float(dt)))

    def set_bc(self, bc):
        self._queue.put(("bc", bc))

    def set_potential(self, potential):
        self._queue.put(("potential", np.ascontiguousarray(
            potential, dtype=np.float32)))

    def set_psi(self, psi):
        self._queue.put(("psi", np.ascontiguousarray(psi, dtype=np.complex128)))

    def snapshot(self, timeout=2.0):
        box = {}
        done = threading.Event()
        self._queue.put(("snapshot", box, done))
        if not done.wait(timeout):
            return None
        return box.get("psi")

    def latest(self):
        with self._lock:
            return (self._frame, self._norm, self._total_advance,
                    self._error, self._frame_id)

    def _apply(self, command, sim):
        kind = command[0]
        if kind == "steps":
            self.steps = command[1]
        elif kind == "show":
            self.show_potential = command[1]
        elif kind == "dt":
            sim.set_dt(command[1])
        elif kind == "bc":
            sim.set_bc(command[1])
        elif kind == "potential":
            sim.set_potential(command[1])
        elif kind == "psi":
            sim.set_psi(command[1])
        elif kind == "snapshot":
            command[1]["psi"] = sim.psi_block()
            command[2].set()
        elif kind == "stop":
            self._stop.set()

    def _run(self):
        try:
            sim = SplitStepSchrodinger(
                self.shape, bc=self.bc, dt=self.dt, potential=self.potential)
            sim.set_psi(self.psi)
            sim.synchronize()
            while not self._stop.is_set():
                while True:
                    try:
                        command = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    self._apply(command, sim)
                    if self._stop.is_set():
                        return
                deadline = time.perf_counter() + self.frame_budget
                done = 0
                for _ in range(max(1, self.steps)):
                    sim.step(1)
                    done += 1
                    if done % 4 == 0 or time.perf_counter() >= deadline:
                        sim.synchronize()
                    if time.perf_counter() >= deadline:
                        break
                frame = sim.rgba_texture(
                    self.show_potential, self.hue_lut)
                norm = sim.norm()
                with self._lock:
                    self._frame = frame
                    self._norm = norm
                    self._advance = done * sim.dt
                    self._total_advance += self._advance
                    self._frame_id += 1
                # Poll commands at roughly 60 Hz without burning a core.
                try:
                    command = self._queue.get(timeout=0.008)
                except queue.Empty:
                    continue
                self._apply(command, sim)
        except Exception as exc:  # keep the GUI alive; caller falls back
            with self._lock:
                self._error = exc


class TaichiCanvas(QOpenGLWidget):
    """OpenGL 画布；推进器可以是 RK4 有限差分或 SSFM 谱方法。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.texture_id = None
        self._texture_allocated = False
        self._texture_dirty = True
        self._ssfm_texture = None
        self.method = "rk4"
        self.bc = DIRICHLET
        self.ssfm = None
        self._ssfm_async = None
        self._ssfm_frames = 0
        self._ssfm_norm = 0.0
        self._async_advance_seen = 0.0
        self._async_frame_id = -1
        self._potential_absmax = float(potential_absmax[None])
        self.substeps = 1
        self.substeps_capped = False
        self.show_potential = True
        self.last_advance = 0.0
        self.frame_budget = 0.020
        init_hue_lut()

    def initializeGL(self):
        self._texture_allocated = False
        glEnable(GL_TEXTURE_2D)
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    # ---------- 推进器 ----------
    def _field_as_complex(self):
        """把 Taichi 里的 ψ 取成 (nx, ny) 复数组，只在切换推进器/重置时用。"""
        raw = psi.to_numpy()
        return raw[..., 0] + 1j * raw[..., 1]

    def sync_from_taichi(self):
        """重置波函数之后，把新的初始态交给 SSFM。"""
        if self.method == "ssfm":
            if self._ssfm_async is not None:
                self._ssfm_async.set_psi(self._field_as_complex())
            elif self.ssfm is not None:
                self.ssfm.set_psi(self._field_as_complex())

    def set_method(self, method, bc):
        """切换推进器 / 边界；当前波函数带过去，不重算初始波包。

        只有「真的从 SSFM 切回 RK4」时才把 SSFM 的状态搬回 Taichi。只是改
        边界（method 仍是 rk4）时，`self.ssfm` 里存的是上一次 SSFM 的旧波函数，
        搬过来会让画面突然回滚——这里用 was_ssfm 区分。
        """
        if method == self.method and bc == self.bc:
            return
        was_ssfm = self.method == "ssfm"
        if method == "ssfm":
            if not was_ssfm:
                # Torch/CUDA SSFM can live in a worker thread; Taichi cannot
                # (Taichi 0.7 asserts its LLVM context is on the main thread).
                try:
                    import torch
                    use_async = bool(torch.cuda.is_available())
                except Exception:
                    use_async = False
                if use_async:
                    self._ssfm_async = AsyncSSFMRunner(
                        resolution, bc,
                        float(simulation_params[None].time_step),
                        potential_temp.to_numpy(),
                        self._field_as_complex(),
                        hue_lut.to_numpy(),
                        int(simulation_params[None].steps_per_frame),
                        self.show_potential, self.frame_budget)
                    self._ssfm_async.start()
                else:
                    self.ssfm = SplitStepSchrodinger(
                        resolution, bc=bc,
                        dt=float(simulation_params[None].time_step))
                    self.ssfm.set_potential(potential_temp.to_numpy())
                    self.ssfm.set_psi(self._field_as_complex())
            elif self._ssfm_async is not None:
                self._ssfm_async.set_bc(bc)
            elif self.ssfm is not None:
                self.ssfm.set_bc(bc)
        else:
            if was_ssfm and self._ssfm_async is not None:
                snapshot = self._ssfm_async.snapshot()
                self._ssfm_async.stop()
                self._ssfm_async = None
                if snapshot is not None:
                    block = np.stack(
                        (snapshot.real, snapshot.imag), axis=-1).astype(np.float32)
                    psi.from_numpy(block)
            elif was_ssfm and self.ssfm is not None:
                psi.from_numpy(self.ssfm.psi_components())
            # 从 SSFM 的「半格外墙」切回 RK4 的「格点墙」：Dirichlet 的
            # 边界格点必须归零；Neumann 的边界格点本身就是自由度，不动。
            if bc == DIRICHLET:
                zero_dirichlet_walls()
        self.method = method
        self.bc = bc
        self._ssfm_texture = None
        self.substeps = 1
        self.substeps_capped = False

    def set_time_step(self, dt):
        if self._ssfm_async is not None:
            self._ssfm_async.set_dt(dt)
        elif self.ssfm is not None:
            self.ssfm.set_dt(dt)

    def refresh_potential(self):
        """势能参数变了：重算整张 V，同步给 SSFM，并更新 RK4 的稳定上限。"""
        compute_potential_field()
        self._potential_absmax = float(potential_absmax[None])
        if self._ssfm_async is not None:
            self._ssfm_async.set_potential(potential_temp.to_numpy())
        elif self.ssfm is not None:
            self.ssfm.set_potential(potential_temp.to_numpy())

    def update_simulation(self):
        steps = int(simulation_params[None].steps_per_frame)
        dt = float(simulation_params[None].time_step)
        if self.method == "ssfm" and self._ssfm_async is not None:
            self._ssfm_async.set_steps(steps)
            frame, norm, total, error, frame_id = self._ssfm_async.latest()
            if frame_id != self._async_frame_id and frame is not None:
                self._async_frame_id = frame_id
                self._ssfm_texture = frame
                self._ssfm_norm = norm
                self.last_advance = total - self._async_advance_seen
                self._async_advance_seen = total
                self._texture_dirty = True
                self.update()
            else:
                self.last_advance = 0.0
            self.substeps = 1
            self.substeps_capped = False
            return
        deadline = time.perf_counter() + self.frame_budget
        done = 0
        if self.method == "ssfm":
            # Chunk by one step so a large "steps/frame" value cannot block the
            # GUI for hundreds of milliseconds; the leftover steps are simply
            # taken in the next frame.
            for _ in range(steps):
                self.ssfm.step(1)
                done += 1
                # GPU work is asynchronous; sync periodically or the wall-clock
                # budget would be checked before the steps actually run.
                if done % 4 == 0 or time.perf_counter() >= deadline:
                    self.ssfm.synchronize()
                if time.perf_counter() >= deadline:
                    break
            # complex64 的 cuFFT 每步丢 ~2e-7 模；每 16 帧修一次就够，
            # 状态栏三位小数看不出来，省掉每帧一次 2.3M 点归约。
            self._ssfm_frames += 1
            if self._ssfm_frames % 16 == 0:
                self.ssfm.renormalize()
            self._ssfm_texture = self.ssfm.rgba_texture(
                self.show_potential, hue_lut.to_numpy())
            if self._ssfm_texture is None:
                # NumPy fallback: keep the old Taichi visualization path.
                psi.from_numpy(self.ssfm.psi_components())
                visualize(1 if self.show_potential else 0)
            self.substeps = 1
            self.substeps_capped = False
        else:
            self._ssfm_texture = None
            bc = BC_CODES[self.bc]
            m, capped = rk4_substep_plan(dt, self._potential_absmax)
            self.substeps = m
            self.substeps_capped = capped
            sub_dt = dt / m
            for _ in range(steps):
                for _ in range(m):
                    update_psi(bc, sub_dt)
                done += 1
                if time.perf_counter() >= deadline:
                    break
            visualize(1 if self.show_potential else 0)
        self.last_advance = done * dt
        self._texture_dirty = True
        self.update()

    def set_potential_visible(self, visible):
        """切换势能着色；暂停时也能立刻看到效果。"""
        visible = bool(visible)
        if visible == self.show_potential:
            return
        self.show_potential = visible
        if self._ssfm_async is not None:
            self._ssfm_async.set_show_potential(visible)
        elif self.method == "ssfm" and self.ssfm is not None:
            self._ssfm_texture = self.ssfm.rgba_texture(
                self.show_potential, hue_lut.to_numpy())
        else:
            visualize(1 if visible else 0)
        self._texture_dirty = True
        self.update()

    def warm_up(self):
        """跑掉 RK4 一帧用到的 kernel（Taichi 是首次调用才 JIT 编译的）。

        不预热的话窗口出现后的第一帧会卡 ~400 ms：update_psi ~325 ms、
        visualize ~50 ms、compute_norm ~30 ms。调用方在窗口 show() 之前调它，
        之后再 initialize() 一次，状态回到 t=0。
        """
        update_psi(BC_CODES[self.bc], float(simulation_params[None].time_step))
        visualize(1 if self.show_potential else 0)
        compute_norm()

    def paintGL(self):
        if self.texture_id is None:
            return
        if self._texture_dirty:
            if self.method == "ssfm" and self._ssfm_texture is not None:
                packed = self._ssfm_texture
            else:
                packed = np.ascontiguousarray(texture_output.to_numpy())
            data = packed.view(np.uint8).reshape(resolution[1], resolution[0], 4)
            glBindTexture(GL_TEXTURE_2D, self.texture_id)
            if not self._texture_allocated:
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, resolution[0], resolution[1],
                             0, GL_RGBA, GL_UNSIGNED_BYTE, data)
                self._texture_allocated = True
            else:
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, resolution[0], resolution[1],
                                GL_RGBA, GL_UNSIGNED_BYTE, data)
            self._texture_dirty = False

        # 视口铺满整个画布（设备像素），由 UV 裁剪保证不拉伸
        dpr = self.devicePixelRatioF()
        glViewport(0, 0, max(1, int(round(self.width() * dpr))),
                   max(1, int(round(self.height() * dpr))))
        u0, v0, u1, v1 = cover_texcoords(self.width(), self.height(), dpr,
                                         resolution[0] / resolution[1])

        glClear(GL_COLOR_BUFFER_BIT)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)

        glBegin(GL_QUADS)
        glTexCoord2f(u0, v1); glVertex2f(-1, -1)
        glTexCoord2f(u1, v1); glVertex2f( 1, -1)
        glTexCoord2f(u1, v0); glVertex2f( 1,  1)
        glTexCoord2f(u0, v0); glVertex2f(-1,  1)
        glEnd()

    def resizeGL(self, w, h):
        dpr = self.devicePixelRatioF()
        glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))


# ── 控制面板 ─────────────────────────────
class ControlPanel(QWidget):
    """左侧参数面板：按「势能 / 波包 / 求解器」分组，只显示当前类型相关的参数。"""

    solverChanged = Signal()
    potentialChanged = Signal()
    resetRequested = Signal()
    displayChanged = Signal()

    # 求解器 / 边界：(内部 key, 显示名)。面板只有 330 宽，名字要短；
    # 完整含义在 tooltip 和状态栏里。
    SOLVER_ITEMS = (("rk4", "RK4 差分"), ("ssfm", "SSFM 谱方法"))
    BOUNDARY_ITEMS = ((DIRICHLET, "Dirichlet"), (NEUMANN, "Neumann"))
    # 改动这些参数会改变 V；其它滑条只影响初始波包或时间步
    POTENTIAL_KEYS = ('strength', 'barrier_thickness', 'single_slit_width',
                      'double_slit_width', 'double_slit_separation', 'radius',
                      'square_size')

    # key: (标签, 最小, 最大, 默认, 格式化)
    SLIDERS = {
        'strength':               ('势能强度', -100, 100, 10, lambda v: f"{v / 10:.1f}"),
        'barrier_thickness':      ('壁垒厚度', 1, 50, 5, str),
        'double_slit_width':      ('缝宽', 0, 80, 10, str),
        'double_slit_separation': ('缝间距', 4, 400, 50, str),
        'single_slit_width':      ('缝宽', 0, 400, 50, str),
        'radius':                 ('圆半径', 5, 500, 50, str),
        'square_size':            ('边长', 10, 500, 120, str),
        'momentum':               ('初始动量', 0, 1000, 250, str),
        'width':                  ('波包半径', 10, 200, 50, lambda v: f"{v / 100:.2f}"),
        'center_x':               ('中心 X', 0, 100, 30, lambda v: f"{v / 100:.2f}"),
        'center_y':               ('中心 Y', 0, 100, 50, lambda v: f"{v / 100:.2f}"),
        'direction':              ('传播方向', 0, 360, 0, lambda v: f"{v}°"),
        'time_step':              ('时间步长', 5, 25, 20, lambda v: f"{v / 100:.2f}"),
        'steps_per_frame':        ('每帧步数', 1, 200, 12, str),
    }

    DEFAULT_CODE = (
        "a = ((x + 33.75) % 135 < 67.5) & ((y - 33.75) % 135 > 67.5)\n"
        "b = ((x + 33.75) % 135 > 67.5) & ((y - 33.75) % 135 < 67.5)\n"
        "result = np.where(a | b, 1, -1)"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.simulation_running = True
        self.sliders = {}
        self.labels = {}
        self._custom_code = self.DEFAULT_CODE
        self._custom_ready = False
        self.method = "rk4"
        self.bc = DIRICHLET
        self.potential_visible = True
        self._init_ui()

    # ---------- UI ----------
    def _init_ui(self):
        self.setFixedWidth(330)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        main = QVBoxLayout(content)
        main.setSpacing(3)
        main.setContentsMargins(2, 0, 2, 0)

        main.addWidget(self._build_control_group())
        main.addWidget(self._build_solver_group())
        main.addWidget(self._build_potential_group())
        main.addWidget(self._build_packet_group())
        main.addStretch()

        scroll.setWidget(content)
        panel_layout = QVBoxLayout(self)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.addWidget(scroll)

        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.hide_potential_cb.toggled.connect(self._on_hide_potential)
        self.solver_combo.currentIndexChanged.connect(self._on_solver_changed)
        self.boundary_combo.currentIndexChanged.connect(self._on_solver_changed)
        self.start_pause_btn.clicked.connect(self._toggle_simulation)
        self.reset_btn.clicked.connect(self._on_reset)
        self.edit_potential_btn.clicked.connect(self._open_potential_editor)

        # 先把默认的自定义势能编译好，切到「自定义」时就能直接看
        self._compile_and_upload(self._custom_code)
        self._on_preset_changed(0)

    def _build_control_group(self):
        group = QGroupBox("控制")
        layout = QHBoxLayout()
        layout.setSpacing(6)
        # 动作按钮只切换文字，不用可勾选状态：Windows 11 样式会把 :checked
        # 的按钮涂成系统强调色（那块突兀的蓝色就是它）。
        self.start_pause_btn = QPushButton("暂停")
        self.reset_btn = QPushButton("重置波函数")
        layout.addWidget(self.start_pause_btn)
        layout.addWidget(self.reset_btn)
        group.setLayout(layout)
        return group

    def _build_potential_group(self):
        group = QGroupBox("势能")
        layout = QVBoxLayout()
        layout.setSpacing(4)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel("类型"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["双缝", "单缝", "圆势", "方势", "自定义"])
        h.addWidget(self.preset_combo, 1)
        # 势能很强时 0.25·|V| 会把画布刷白，给一个只留波函数的开关
        self.hide_potential_cb = QCheckBox("隐藏势能")
        self.hide_potential_cb.setToolTip("只在画面上隐藏势能着色，不影响演化")
        h.addWidget(self.hide_potential_cb)
        layout.addWidget(row)

        form = QFormLayout()
        form.setSpacing(2)
        self._add_slider(form, 'strength')
        layout.addLayout(form)

        # 只与某种势能相关的参数，按类型显示/隐藏
        self.shape_groups = {}
        self.shape_groups[0] = self._make_shape_group(
            "双缝参数", ['barrier_thickness', 'double_slit_width', 'double_slit_separation'])
        self.shape_groups[1] = self._make_shape_group(
            "单缝参数", ['barrier_thickness', 'single_slit_width'])
        self.shape_groups[2] = self._make_shape_group("圆势参数", ['radius'])
        self.shape_groups[3] = self._make_shape_group("方势参数", ['square_size'])
        for g in self.shape_groups.values():
            layout.addWidget(g)

        # 只有「自定义」才需要编辑器，按钮跟着类型显示/隐藏
        self.edit_potential_btn = QPushButton("编辑自定义势能…")
        layout.addWidget(self.edit_potential_btn)

        group.setLayout(layout)
        return group

    def _make_shape_group(self, title, keys):
        box = QGroupBox(title)
        form = QFormLayout()
        form.setSpacing(2)
        for k in keys:
            self._add_slider(form, k)
        box.setLayout(form)
        return box

    def _build_packet_group(self):
        group = QGroupBox("初始波包")
        form = QFormLayout()
        form.setSpacing(2)
        for k in ('momentum', 'width', 'center_x', 'center_y', 'direction'):
            self._add_slider(form, k)
        group.setLayout(form)
        return group

    def _build_solver_group(self):
        group = QGroupBox("求解器")
        layout = QVBoxLayout()
        layout.setSpacing(5)

        # 方法和边界放在同一行：两者都是一次性选择，没必要各占一整行
        self.solver_combo = QComboBox()
        for key, label in self.SOLVER_ITEMS:
            self.solver_combo.addItem(label, key)
        self.solver_combo.setToolTip(
            "SSFM：谱方法，动能精确、无耗散；RK4：原来的五点差分 + 四阶时间推进")
        self.boundary_combo = QComboBox()
        for key, label in self.BOUNDARY_ITEMS:
            self.boundary_combo.addItem(label, key)
        self.boundary_combo.setToolTip(
            "Dirichlet：墙上波函数为零（波节）；Neumann：墙上法向导数为零（波腹）")
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)
        line.addWidget(QLabel("方法"))
        line.addWidget(self.solver_combo, 3)
        line.addWidget(QLabel("边界"))
        line.addWidget(self.boundary_combo, 4)
        layout.addWidget(row)

        form = QFormLayout()
        form.setSpacing(2)
        for k in ('time_step', 'steps_per_frame'):
            self._add_slider(form, k)
        layout.addLayout(form)

        group.setLayout(layout)
        return group

    def _open_potential_editor(self):
        dlg = PotentialEditor(self._custom_code, self)
        if dlg.exec() == QDialog.Accepted:
            error = self._compile_and_upload(dlg.code())
            if error:
                QMessageBox.warning(self, "编译错误", f"自定义势能函数编译失败:\n{error}")
                return
            potential_params[None].preset = 4
            if self.preset_combo.currentIndex() != 4:
                self.preset_combo.setCurrentIndex(4)

    def _compile_and_upload(self, code):
        values, error = potential_compiler.compile_potential(code, resolution[0], resolution[1])
        if error:
            return error
        update_custom_potential_field(values)
        self._custom_code = code
        self._custom_ready = True
        self.potentialChanged.emit()
        return None

    def _build_stats_group(self):
        # 统计信息放在窗口状态栏，面板只保留参数
        return None

    def _add_slider(self, form, key):
        label, lo, hi, default, fmt = self.SLIDERS[key]
        widget = LabeledSlider(label, int(lo), int(hi), int(default), formatter=fmt, value_width=44)
        widget.valueChanged.connect(lambda v: self._apply_param(key, v))
        form.addRow(widget)
        self.sliders[key] = widget
        self.labels[key] = widget.value_label
        self._apply_param(key, default)
        return widget

    # ---------- 参数写入 ----------
    def _apply_param(self, key, value):
        if key == "strength":
            potential_params[None].strength = value / 10.0
        elif key == "momentum":
            wave_packet_params[None].momentum = float(value)
        elif key == "width":
            wave_packet_params[None].width = value / 100.0
        elif key == "center_x":
            wave_packet_params[None].center_x = value / 100.0
        elif key == "center_y":
            wave_packet_params[None].center_y = value / 100.0
        elif key == "direction":
            wave_packet_params[None].direction = float(value)
        elif key == "time_step":
            simulation_params[None].time_step = value / 100.0
        elif key == "steps_per_frame":
            simulation_params[None].steps_per_frame = value
        elif key == "single_slit_width":
            potential_params[None].single_slit_width = float(value)
        elif key == "double_slit_width":
            potential_params[None].double_slit_width = float(value)
        elif key == "double_slit_separation":
            potential_params[None].double_slit_separation = float(value)
        elif key == "radius":
            potential_params[None].radius = float(value)
        elif key == "square_size":
            potential_params[None].square_size = float(value)
        elif key == "barrier_thickness":
            potential_params[None].barrier_thickness = float(value)
        if key in self.POTENTIAL_KEYS:
            self.potentialChanged.emit()

    # ---------- 事件 ----------
    def _on_preset_changed(self, idx):
        potential_params[None].preset = idx
        for k, box in self.shape_groups.items():
            box.setVisible(k == idx)
        self.edit_potential_btn.setVisible(idx == 4)
        if idx == 4 and not self._custom_ready:
            self._compile_and_upload(self._custom_code)
        self.potentialChanged.emit()

    def _on_solver_changed(self, _index=0):
        self.method = self.solver_combo.currentData()
        self.bc = self.boundary_combo.currentData()
        self.solverChanged.emit()

    def _on_hide_potential(self, checked):
        self.potential_visible = not checked
        self.displayChanged.emit()

    def _on_reset(self):
        initialize()
        # 只有 RK4 的 Dirichlet 才需要把墙格点清零：它的墙就在最外圈格点上。
        # SSFM 的墙在半格之外，最外圈样本是物理区域内部的合法值，不能清。
        if self.method == "rk4" and self.bc == DIRICHLET:
            zero_dirichlet_walls()
        self.resetRequested.emit()
        lbl = getattr(self, "lbl_time", None)
        if lbl is not None:
            lbl.setText("模拟时间 0.0")

    def _toggle_simulation(self):
        self.simulation_running = not self.simulation_running
        self.start_pause_btn.setText("暂停" if self.simulation_running else "开始")


# ── 自定义势能编辑对话框 ──────────────────
class PotentialEditor(QDialog):
    def __init__(self, code, parent=None):
        super().__init__(parent)
        self.setWindowTitle("自定义势能函数")
        self.resize(720, 460)

        layout = QVBoxLayout(self)
        hint = QLabel("给 result 赋值。x、y 在向量化路径下是 numpy 数组，"
                      "可以直接写 np.where(...)；普通标量写法也能用，只是会慢一些。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#888;")
        layout.addWidget(hint)

        self.editor = QTextEdit()
        self.editor.setPlainText(code)
        self.editor.setLineWrapMode(QTextEdit.NoWrap)
        layout.addWidget(self.editor, 1)

        row = QHBoxLayout()
        reset_btn = QPushButton("恢复示例")
        reset_btn.clicked.connect(lambda: self.editor.setPlainText(ControlPanel.DEFAULT_CODE))
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("应用")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        row.addWidget(reset_btn)
        row.addStretch()
        row.addWidget(cancel_btn)
        row.addWidget(ok_btn)
        layout.addLayout(row)

    def code(self):
        return self.editor.toPlainText()


# ── 主窗口 ─────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("薛定谔方程模拟 – 谱方法 / 有限差分")
        # 面板 330 + 画布：1400×560 时画布约 1050×526（正好 2:1，接近原生
        # 1080×540），左栏内容也放得下，不用滚动。
        self.setGeometry(100, 100, 1400, 560)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(8)

        # 先初始化 Taichi 侧参数，再建面板：面板滑条的默认值最终生效
        init_parameters()
        initialize()
        zero_dirichlet_walls()             # 默认 Dirichlet，初始波包的边界归零
        custom_potential_field.fill(0.0)

        self.control_panel = ControlPanel()
        compute_potential_field()          # 面板写入了默认参数，先把整张 V 算出来
        self.canvas = TaichiCanvas()
        # Taichi 的 kernel 首次调用才编译：趁窗口还没 show() 先把 RK4 一帧跑掉，
        # 否则第一个可见帧会卡 ~0.4 s。预热会推进一步，再 initialize() 复原。
        self.canvas.warm_up()
        initialize()
        zero_dirichlet_walls()

        main_layout.addWidget(self.control_panel)
        main_layout.addWidget(self.canvas, 1)

        self.control_panel.solverChanged.connect(self._on_solver_changed)
        self.control_panel.potentialChanged.connect(self._on_potential_changed)
        self.control_panel.resetRequested.connect(self._on_reset)
        self.control_panel.displayChanged.connect(self._on_display_changed)

        # 统计放在状态栏，面板就不用为了三行数字挤压参数区
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.lbl_method = QLabel(self._method_text())
        self.lbl_time = QLabel("模拟时间 0.0")
        self.lbl_norm = QLabel("归一化 –")
        self.lbl_fps = QLabel("帧率 –")
        for w in (self.lbl_method, self.lbl_time, self.lbl_norm, self.lbl_fps):
            bar.addWidget(w)
            bar.addWidget(QLabel("  "))
        self.control_panel.lbl_time = self.lbl_time

        self._sim_time = 0.0
        self._applied_dt = float(simulation_params[None].time_step)
        self._norm_frames = 0
        self._norm_value = self._read_norm()
        self._shown_substeps = 1
        self._shown_capped = False
        self.fps_counter = FPSCounter()

        self.timer = QTimer()
        self.timer.timeout.connect(self._update_simulation)
        self.timer.start(16)

        # 等后台的 torch 导入结束再返回（run_app 随后才 show()）。它和模块导入
        # 阶段的 ti.init、这里的 kernel 预热重叠，通常只剩下很少的等待。
        # 万一超时也不阻塞启动——第一次切 SSFM 时会在主线程补导。
        _SSFM_PREFETCH.join(timeout=10.0)

    def _method_text(self):
        panel = self.control_panel
        name = "SSFM" if panel.method == "ssfm" else "RK4"
        text = f"{name} · {BC_LABELS[panel.bc]}"
        if panel.method != "ssfm" and self.canvas.substeps > 1:
            # 强势能 + 大时间步时 RK4 会自动切子步，这里让用户看得见
            text += f" · 子步 {self.canvas.substeps}×"
            if self.canvas.substeps_capped:
                text += " · 精度限制已触顶"
        return text

    def _on_solver_changed(self):
        self.canvas.set_method(self.control_panel.method, self.control_panel.bc)
        self.lbl_method.setText(self._method_text())
        if self.canvas.ssfm is not None and self.canvas.ssfm.backend == "numpy":
            self.statusBar().showMessage(
                "没有可用的 CUDA：SSFM 走 NumPy 回退，1080×540 会明显变慢", 8000)

    def _on_potential_changed(self):
        self.canvas.refresh_potential()

    def _on_display_changed(self):
        self.canvas.set_potential_visible(self.control_panel.potential_visible)

    def _on_reset(self):
        self._sim_time = 0.0
        self.canvas.sync_from_taichi()

    def _update_simulation(self):
        panel = self.control_panel
        dt = float(simulation_params[None].time_step)
        if dt != self._applied_dt:
            self.canvas.set_time_step(dt)
            self._applied_dt = dt
        if panel.simulation_running:
            self.canvas.update_simulation()
            if (self._shown_substeps != self.canvas.substeps
                    or self._shown_capped != self.canvas.substeps_capped):
                self._shown_substeps = self.canvas.substeps
                self._shown_capped = self.canvas.substeps_capped
                self.lbl_method.setText(self._method_text())
            self._sim_time += self.canvas.last_advance

        fps = self.fps_counter.tick() if panel.simulation_running else None
        if fps is not None:
            self.lbl_time.setText(f"模拟时间 {self._sim_time:.1f}")
            self.lbl_fps.setText(f"帧率 {fps:.1f}")
            # |ψ|² 的归约会强制一次 GPU 同步，没必要每帧都做
            self._norm_frames += 1
            if self._norm_frames % 10 == 0:
                self._norm_value = self._read_norm()
            self.lbl_norm.setText(f"积分 |ψ|² {self._norm_value:.3e}")

    def _read_norm(self):
        """按离散方式选范数：RK4 的 Neumann 格点墙要用梯形权重。"""
        panel = self.control_panel
        if panel.method == "ssfm" and self.canvas._ssfm_async is not None:
            return self.canvas._ssfm_norm
        if panel.method == "ssfm" and self.canvas.ssfm is not None:
            return self.canvas.ssfm.norm()
        if panel.method == "rk4" and panel.bc == NEUMANN:
            return compute_norm_trapezoid()
        return compute_norm()

    def closeEvent(self, event):
        if self.canvas._ssfm_async is not None:
            self.canvas._ssfm_async.stop()
            self.canvas._ssfm_async = None
        self.timer.stop()
        event.accept()


@ti.kernel
def compute_norm() -> ti.f32:
    """等权格点和：Dirichlet（边界为零）和 SSFM（半格墙，中点积分）用它。"""
    s = 0.0
    for i, j in psi:
        v = psi[i, j]
        s += v[0] * v[0] + v[1] * v[1]
    # Grid spacing is 1/resolution[1] in both directions.
    return s / (resolution[1] * resolution[1])


@ti.kernel
def compute_norm_trapezoid() -> ti.f32:
    """RK4 + Neumann 的自伴范数：边格点权 1/2、角点 1/4。

    格点墙的差分矩阵在等权内积下不对称（L[0,1]=2、L[1,0]=1），
    乘上梯形权重后才自伴，所以守恒的是这个加权范数，不是等权和。
    """
    s = 0.0
    for i, j in psi:
        v = psi[i, j]
        w = 1.0
        if i == 0 or i == resolution[0] - 1:
            w *= 0.5
        if j == 0 or j == resolution[1] - 1:
            w *= 0.5
        s += w * (v[0] * v[0] + v[1] * v[1])
    return s / (resolution[1] * resolution[1])


def main():
    raise SystemExit(run_app(MainWindow, gl=True))


if __name__ == "__main__":
    main()
