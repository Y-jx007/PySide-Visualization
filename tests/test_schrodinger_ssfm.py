# -*- coding: utf-8 -*-
"""SSFM 推进器：硬墙本征模、酉性，以及应用里 RK4 的 Neumann 边界。

镜像网格对盒子的 sin/cos 本征模是精确的，所以“动能 + 墙”可以用解析的
exp(-i k² t) 逐点对比；这比只检查“不发散”有力得多。
"""
import os
import subprocess
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from support.physics.schrodinger_ssfm import (  # noqa: E402
    DIRICHLET,
    NEUMANN,
    SplitStepSchrodinger,
)

SHAPE = (48, 32)
DT = 0.05


def _mode(shape, bc, m, n):
    """盒子的本征模：墙在最外圈样本外半格处。"""
    nx, ny = shape
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    if bc == DIRICHLET:
        return np.sin(np.pi * m * (i + 0.5) / nx) * np.sin(np.pi * n * (j + 0.5) / ny)
    return np.cos(np.pi * m * (i + 0.5) / nx) * np.cos(np.pi * n * (j + 0.5) / ny)


class TestHardWallModes(unittest.TestCase):
    """本征模只应积累 exp(-i k² t) 的相位，形状不变。"""

    def _assert_exact(self, bc, use_torch=False):
        steps = 37
        for m, n in ((1, 1), (2, 3), (5, 4)):
            solver = SplitStepSchrodinger(SHAPE, bc=bc, dt=DT, use_torch=use_torch)
            psi0 = _mode(SHAPE, bc, m, n).astype(np.complex128)
            solver.set_psi(psi0)
            solver.step(steps)
            kx = np.pi * m / SHAPE[0]
            ky = np.pi * n / SHAPE[1]
            exact = psi0 * np.exp(-1j * (kx ** 2 + ky ** 2) * DT * steps)
            error = np.abs(solver.psi_block() - exact).max()
            # numpy 走 float64，误差只来自 FFT 的舍入
            self.assertLess(error, 1e-10, f"{bc} 模 ({m},{n}) 偏离解析解 {error:.2e}")

    def test_dirichlet_modes_are_exact(self):
        self._assert_exact(DIRICHLET)

    def test_neumann_modes_are_exact(self):
        self._assert_exact(NEUMANN)


class TestUnitarity(unittest.TestCase):
    """势能半步在实空间做，整个步子是酉的：总概率不应漂移。"""

    def _packet(self):
        nx, ny = SHAPE
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        psi = np.exp(-((i - 16) ** 2 + (j - 16) ** 2) / 40.0) * np.exp(0.3j * i)
        potential = np.where((i > 28) & (i < 32), 2.5, 0.0).astype(np.float32)
        return psi.astype(np.complex128), potential

    def test_norm_is_conserved(self):
        psi, potential = self._packet()
        for bc in (DIRICHLET, NEUMANN):
            solver = SplitStepSchrodinger(SHAPE, bc=bc, dt=0.02, use_torch=False)
            solver.set_psi(psi)
            solver.set_potential(potential)
            before = solver.norm()
            solver.step(200)
            self.assertAlmostEqual(solver.norm() / before, 1.0, places=10)

    def test_gpu_backend_agrees_with_numpy(self):
        psi, potential = self._packet()
        results = {}
        for use_torch in (False, True):
            solver = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02,
                                          use_torch=use_torch)
            if use_torch and solver.backend != "torch":
                self.skipTest("CUDA 上的 torch 不可用")
            solver.set_psi(psi)
            solver.set_potential(potential)
            solver.step(40)
            results[use_torch] = solver.psi_block()
        difference = np.abs(results[True] - results[False]).max()
        # complex64 的 cuFFT 精度 ~1e-6
        self.assertLess(difference, 1e-4)

    def test_renormalize_restores_reference(self):
        psi, potential = self._packet()
        solver = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=True)
        if solver.backend != "torch":
            solver = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=False)
        solver.set_psi(psi)
        solver.set_potential(potential)
        reference = solver.norm()
        solver.step(300)
        solver.renormalize()
        self.assertAlmostEqual(solver.norm() / reference, 1.0, places=6)

    def test_float32_drift_is_roundoff(self):
        """范数漂移只来自 complex64 的 cuFFT，不是分裂步的方法误差。"""
        psi, potential = self._packet()
        exact = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=False)
        exact.set_psi(psi)
        exact.set_potential(potential)
        reference = exact.norm()
        exact.step(400)
        self.assertLess(abs(exact.norm() / reference - 1.0), 1e-10)

        fast = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=True)
        if fast.backend != "torch":
            self.skipTest("CUDA 不可用")
        fast.set_psi(psi)
        fast.set_potential(potential)
        before = fast.norm()
        fast.step(400)
        self.assertLess(abs(fast.norm() / before - 1.0), 1e-4)
        fast.renormalize()
        self.assertLess(abs(fast.norm() / before - 1.0), 1e-6)

    def test_packet_bounces_off_the_wall(self):
        nx, ny = 96, 16
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        envelope = np.exp(-((i - 70.0) ** 2) / (2 * 5.0 ** 2))
        mode_y = np.sin(np.pi * (j + 0.5) / ny)
        psi = (envelope * mode_y * np.exp(1j * 1.0 * i)).astype(np.complex128)
        x = i.astype(float)

        def centroid(field):
            weight = np.abs(field) ** 2
            return float((weight * x).sum() / weight.sum())

        solver = SplitStepSchrodinger((nx, ny), bc=DIRICHLET, dt=0.02, use_torch=False)
        solver.set_psi(psi)
        before = solver.norm()
        track = [centroid(solver.psi_block())]
        for _ in range(14):
            solver.step(100)          # 每段 2 个时间单位
            track.append(centroid(solver.psi_block()))
        # k = 1 → 群速度 2 格/时间；70 → 96 的墙约 13 个时间单位
        self.assertGreater(max(track), 85.0, f"波包没走到墙边: {max(track):.1f}")
        self.assertLess(track[-1], max(track) - 10.0, "波包没有从墙上反射回来")
        self.assertAlmostEqual(solver.norm() / before, 1.0, places=9)

    def test_boundary_switch_keeps_the_field(self):
        psi, potential = self._packet()
        solver = SplitStepSchrodinger(SHAPE, bc=NEUMANN, dt=0.02, use_torch=False)
        solver.set_psi(psi)
        solver.step(20)
        before = solver.psi_block()
        solver.set_bc(DIRICHLET)
        after = solver.psi_block()
        np.testing.assert_allclose(after, before, atol=1e-12)
        solver.step(20)
        self.assertTrue(np.all(np.isfinite(solver.psi_block())))

    def test_grouped_steps_equal_single_steps(self):
        """step(n) 把相邻的势能半步合并成整步；结果必须与 n 次 step(1) 相同。"""
        psi, potential = self._packet()
        grouped = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=False)
        single = SplitStepSchrodinger(SHAPE, bc=DIRICHLET, dt=0.02, use_torch=False)
        for solver in (grouped, single):
            solver.set_psi(psi)
            solver.set_potential(potential)
        grouped.step(9)
        for _ in range(9):
            single.step(1)
        np.testing.assert_allclose(
            grouped.psi_block(), single.psi_block(), atol=1e-12)


class TestValidation(unittest.TestCase):
    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            SplitStepSchrodinger((2, 8))
        with self.assertRaises(ValueError):
            SplitStepSchrodinger((8, 8), bc="periodic")
        with self.assertRaises(ValueError):
            SplitStepSchrodinger((8, 8), dt=0.0)
        solver = SplitStepSchrodinger((8, 8), use_torch=False)
        with self.assertRaises(ValueError):
            solver.set_psi(np.zeros((7, 8), dtype=np.complex128))
        with self.assertRaises(ValueError):
            solver.set_potential(np.zeros((7, 8), dtype=np.float32))


# 在独立进程里验证应用里的 RK4：Taichi 进程内重复 init 会伤到别的测试。
# 1) 两种边界的格点位置：用盒子的本征模，对比离散本征值 exp(-i λ t)。
#    Dirichlet 的墙在最外圈格点上（sin 在 i=0、N-1 为零），
#    Neumann 的墙也在格点上（cos 在 i=0、N-1 导数为零，ghost 取镜像）。
# 2) 存一个自由波包的 RK4 轨迹，给父进程和 SSFM 对照。
# 3) Neumann 的自伴范数：撞墙后等权和漂移 ~11%，梯形加权只剩 1e-7。
# 4) 高频保真：近 Nyquist 本征模在自动子步下的一步振幅/相位误差。
# 5) 求解器状态迁移：RK4 → SSFM → RK4 之后再改边界，波函数不能回滚。
_APP_PROBE = r'''
import importlib.util
import os
import sys

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
spec = importlib.util.spec_from_file_location("probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

nx, ny = module.resolution
i = np.arange(nx)[:, None]
j = np.arange(ny)[None, :]
w_i = np.ones(nx)
w_i[0] = w_i[-1] = 0.5
w_j = np.ones(ny)
w_j[0] = w_j[-1] = 0.5
TRAPEZOID = (w_i[:, None] * w_j[None, :]).astype(np.float32)


def mode(bc, m, n):
    if bc == 0:
        base = np.sin(np.pi * m * i / (nx - 1)) * np.sin(np.pi * n * j / (ny - 1))
    else:
        base = np.cos(np.pi * m * i / (nx - 1)) * np.cos(np.pi * n * j / (ny - 1))
    buf = np.zeros((nx, ny, 2), dtype=np.float32)
    buf[..., 0] = base
    return buf


def norms():
    raw = module.psi.to_numpy()
    power = raw[..., 0] ** 2 + raw[..., 1] ** 2
    return float(power.sum()) / ny ** 2, float((TRAPEZOID * power).sum()) / ny ** 2


def field():
    raw = module.psi.to_numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def load(buf):
    module.psi.from_numpy(buf)


module.init_parameters()
module.potential_params[None].strength = 0.0
dt, steps = 0.05, 100

for bc in (0, 1):
    m, n = 200, 100
    start = mode(bc, m, n)
    load(start)
    if bc == 0:
        module.zero_dirichlet_walls()
        raw = module.psi.to_numpy()
        assert np.allclose(raw[0, :, 0], 0.0, atol=1e-6), "Dirichlet 边界不为零"
        assert np.allclose(raw[:, 0, 0], 0.0, atol=1e-6)
    for _ in range(steps):
        module.update_psi(bc, dt)
    got = field()
    lam = 4.0 * np.sin(np.pi * m / (2.0 * (nx - 1))) ** 2 \
        + 4.0 * np.sin(np.pi * n / (2.0 * (ny - 1))) ** 2
    exact = start[..., 0] * np.exp(-1j * lam * dt * steps)
    err = np.abs(got - exact).max()
    assert err < 2e-4, ("bc", bc, "err", err)

# 自由波包：RK4 跑 60 步，起点/终点存给父进程做 SSFM 对照
packet = np.exp(-((i - 0.35 * nx) ** 2 + (j - 0.5 * ny) ** 2) / (2 * 30.0 ** 2)) \
    * np.exp(1j * 0.25 * i)
start = np.zeros((nx, ny, 2), dtype=np.float32)
start[..., 0] = packet.real
start[..., 1] = packet.imag
load(start)
module.zero_dirichlet_walls()
for _ in range(60):
    module.update_psi(0, 0.05)
np.savez(sys.argv[2], start=start, final=field())

# Neumann：窄波包撞墙，等权范数漂移，梯形加权范数守恒
wall_packet = np.exp(-((i - (nx - 30)) ** 2 + (j - 0.5 * ny) ** 2) / (2 * 8.0 ** 2)) \
    * np.exp(1j * 1.0 * i)
buf = np.zeros((nx, ny, 2), dtype=np.float32)
buf[..., 0] = wall_packet.real
buf[..., 1] = wall_packet.imag
load(buf)
plain0, weighted0 = norms()
for _ in range(750):
    module.update_psi(1, 0.02)
plain1, weighted1 = norms()
plain_drift = abs(plain1 / plain0 - 1.0)
weighted_drift = abs(weighted1 / weighted0 - 1.0)
assert plain_drift > 1e-2, ("等权范数本应明显漂移", plain_drift)
assert weighted_drift < 1e-5, ("梯形加权范数不守恒", weighted_drift)

# RK4 高频保真：2D 棋盘格本征模（λ 最大的模式），单步与解析传播子 R(-i y) 对比。
# 子步只用**稳定**判据（λ_max·Δt ≤ 2.6），默认 dt=0.2 时 y=1.6：网格尺度的
# 这个非物理模式单步概率只剩 0.84、一帧就基本被抹掉——这是显式 RK4 的固有
# 数值滤波（物理波包的 k 远低于 π，不受影响）。测试只验证传播子和解析式一致，
# 并把三个指标记录下来，避免再把「稳定」当「精度」。
mx, my = nx - 2, ny - 2
high_mode = np.sin(np.pi * mx * i / (nx - 1)) * np.sin(np.pi * my * j / (ny - 1))
buf = np.zeros((nx, ny, 2), dtype=np.float32)
buf[..., 0] = high_mode
load(buf)
module.zero_dirichlet_walls()
lam = 4.0 * np.sin(np.pi * mx / (2.0 * (nx - 1))) ** 2 \
    + 4.0 * np.sin(np.pi * my / (2.0 * (ny - 1))) ** 2
frame_dt = 0.2
sub, capped = module.rk4_substep_plan(frame_dt, 0.0)
assert not capped, "默认参数不应该触到子步上限"
assert sub == 1, ("默认参数应该恢复到 1 个子步（和旧版一样快）", sub)
sub_dt = frame_dt / sub
module.update_psi(0, sub_dt)
got = field()
coef = (high_mode * got).sum() / (high_mode * high_mode).sum()
y = lam * sub_dt
amplitude = abs(coef)                          # 单子步振幅倍率
prob_sub = amplitude ** 2
exact_prob = float(max(0.0, 1.0 - y ** 6 * (8.0 - y * y) / 576.0))
# RK4 的传播子 R(-i y)：实部 1 - y²/2 + y⁴/24，虚部 -(y - y³/6)
r_real = 1.0 - y * y / 2.0 + y ** 4 / 24.0
r_imag = -(y - y ** 3 / 6.0)
assert abs(prob_sub - exact_prob) < 1e-4, ("单步概率倍率与 |R(iy)|² 不符",
                                           prob_sub, exact_prob)
assert abs(np.angle(coef) - np.arctan2(r_imag, r_real)) < 5e-3, "单步相位与 R(-iy) 不符"
# 和精确传播子 exp(-iy) 的偏差：y=1.6 时单步 ~2e-2 rad，属正常量级
assert abs(np.angle(coef) + y) < 0.05, ("单步相位偏离精确解过多", np.angle(coef), y)

frame_steps = 12 * sub                         # 默认 12 步/帧 × 子步
prob_frame = amplitude ** (2 * frame_steps)
assert prob_frame > 0.05, ("最高频单帧概率损失过大", prob_frame, frame_steps)

# 子步上限：自定义强势能会触顶，必须能被识别出来
assert module.rk4_substep_plan(0.25, 200.0) == (16, True)
assert module.rk4_substep_plan(0.2, 1.0) == (1, False)

# 方势：居中的正方形，内部 V=1、外部 0
module.potential_params[None].strength = 1.0
module.potential_params[None].preset = 3
module.potential_params[None].square_size = 100.0
module.compute_potential_field()
values = module.potential_temp.to_numpy()
inside = np.abs(values) > 0.5
count = int(inside.sum())
assert 0.9 * 100 * 100 < count < 1.1 * 100 * 100, ("方势面积不对", count)
rows, cols = np.nonzero(inside)
assert abs(rows.mean() - (nx - 1) / 2) < 2.0, "方势不居中（x）"
assert abs(cols.mean() - (ny - 1) / 2) < 2.0, "方势不居中（y）"
assert np.abs(values[~inside]).max() < 1e-6, "方势外部不为零"

# 隐藏势能：同一帧里 visualize(1) 让方块变灰、visualize(0) 只剩波函数（全黑）
module.psi.fill(0.0)
module.visualize(1)
on = int(module.texture_output.to_numpy()[270, 540] & 255)      # R 字节
module.visualize(0)
off = int(module.texture_output.to_numpy()[270, 540] & 255)
assert on > 40, ("势能着色没有出现", on)
assert off == 0, ("隐藏势能后仍有着色", off)

# 状态迁移：RK4 → SSFM → RK4 之后再改边界，不能把旧 SSFM 状态灌回来
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])
window = module.MainWindow()
window.timer.stop()
panel = window.control_panel
panel.solver_combo.setCurrentIndex(panel.solver_combo.findData("ssfm"))
app.processEvents()
for _ in range(2):
    window.canvas.update_simulation()
panel.solver_combo.setCurrentIndex(panel.solver_combo.findData("rk4"))
app.processEvents()
for _ in range(2):
    window.canvas.update_simulation()
before = module.psi.to_numpy().copy()
panel.boundary_combo.setCurrentIndex(panel.boundary_combo.findData("neumann"))
app.processEvents()
if np.abs(module.psi.to_numpy() - before).max() > 1e-6:
    raise AssertionError("改边界时波函数被旧 SSFM 状态覆盖")

# 显示的范数要按离散方式选：RK4 + Neumann 用梯形权重
power = module.psi.to_numpy()[..., 0] ** 2 + module.psi.to_numpy()[..., 1] ** 2
expected = float((TRAPEZOID * power).sum()) / ny ** 2
assert abs(window._read_norm() - expected) < 1e-6, "Neumann 的显示范数不是加权范数"

# SSFM + Dirichlet 重置：最外圈样本是物理区域内部的值，不能被清零。
# 把波包挪到左墙，让边界值明显非零（默认高斯在边界上 ~e^-70，测不出来）。
panel.solver_combo.setCurrentIndex(panel.solver_combo.findData("ssfm"))
panel.boundary_combo.setCurrentIndex(panel.boundary_combo.findData("dirichlet"))
panel.sliders["center_x"].setValue(0)
app.processEvents()
module.initialize()
expected_field = module.psi.to_numpy().copy()
panel.reset_btn.click()
app.processEvents()
got = module.psi.to_numpy()
assert np.abs(got - expected_field).max() < 1e-6, "SSFM+Dirichlet 重置把最外圈样本清零了"
assert np.abs(got[0, :, 0]).max() > 1e-3, "初始波包在左墙上本来就非零（测试没布置好）"
block = (window.canvas._ssfm_async.snapshot()
         if window.canvas._ssfm_async is not None
         else window.canvas.ssfm.psi_block())
assert np.abs(block[0, :] - (expected_field[0, :, 0]
                             + 1j * expected_field[0, :, 1])).max() < 1e-6

# 换回 RK4 + Dirichlet 重置时，墙格点仍应清零
panel.solver_combo.setCurrentIndex(panel.solver_combo.findData("rk4"))
panel.reset_btn.click()
app.processEvents()
assert np.abs(module.psi.to_numpy()[0, :, 0]).max() < 1e-6, "RK4+Dirichlet 的墙格点没有清零"

window.close()
app.processEvents()
print("ok")
'''


class TestFiniteDifferenceWalls(unittest.TestCase):
    """RK4 侧的全部检查（子进程里跑 Taichi）：格点墙位置、Neumann 加权范数、
    高频保真、求解器状态迁移，以及与 SSFM 的自由波包对照。"""

    @classmethod
    def setUpClass(cls):
        app = os.path.join(ROOT, "apps", "Physics", "Schrödinger.py")
        if not os.path.exists(app):
            raise unittest.SkipTest("应用文件不在预期位置")
        import tempfile
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data = os.path.join(cls._tmp.name, "rk4_packet.npz")
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        try:
            cls.result = subprocess.run(
                [sys.executable, "-c", _APP_PROBE, app, cls.data],
                cwd=ROOT, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=300,
            )
        except subprocess.TimeoutExpired:
            cls.result = None

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_rk4_probe_checks(self):
        if self.result is None:
            self.skipTest("Taichi 初始化超时")
        self.assertEqual(
            self.result.returncode, 0,
            (self.result.stdout + self.result.stderr)[-800:])

    def test_rk4_matches_ssfm_for_a_free_packet(self):
        if self.result is None:
            self.skipTest("Taichi 初始化超时")
        if self.result.returncode != 0:
            self.skipTest("RK4 探针失败，见上一个用例")

        with np.load(self.data) as data:
            start = np.array(data["start"])
            final = np.array(data["final"])
        solver = SplitStepSchrodinger(start.shape[:2], bc=DIRICHLET, dt=0.05,
                                      use_torch=True)
        if solver.backend != "torch":
            self.skipTest("需要 CUDA 才能 60 步跑完 1080×540")
        solver.set_psi(start[..., 0] + 1j * start[..., 1])
        solver.step(60)
        reference = solver.psi_block()

        scale = float(np.abs(final).max())
        self.assertGreater(scale, 0.0)
        difference = float(np.abs(reference - final).max()) / scale
        # 两套空间离散不同（五点差分 vs 谱方法），相位差 O(dx²)，几个百分点
        self.assertLess(difference, 0.05, f"SSFM 与 RK4 的波包差异 {difference:.1%}")

        def centroid(field):
            weight = np.abs(field) ** 2
            x = np.arange(field.shape[0])[:, None]
            return float((weight * x).sum() / weight.sum())

        self.assertLess(abs(centroid(reference) - centroid(final)), 1.0,
                        "两个求解器的波包中心差超过 1 个格点")


if __name__ == "__main__":
    unittest.main()
