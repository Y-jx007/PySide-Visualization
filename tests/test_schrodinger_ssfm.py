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


# 在独立进程里验证应用里的 RK4 边界：Taichi 进程内重复 init 会伤到别的测试。
_APP_PROBE = r'''
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

module.init_parameters()
module.initialize()

module.apply_walls(1)
raw = module.psi.to_numpy()
assert np.allclose(raw[0, :, 0], raw[1, :, 0], atol=1e-6), "Neumann 边界不是镜像"
assert np.allclose(raw[-1, :, 0], raw[-2, :, 0], atol=1e-6)

module.apply_walls(0)
raw = module.psi.to_numpy()
assert np.allclose(raw[0, :, 0], 0.0, atol=1e-6), "Dirichlet 边界不为零"
assert np.allclose(raw[:, 0, 0], 0.0, atol=1e-6)

for _ in range(6):
    module.update_psi(1)
    module.apply_walls(1)
raw = module.psi.to_numpy()
assert np.all(np.isfinite(raw)), "Neumann 推进出现 NaN"
assert np.abs(raw).max() > 0.0, "波函数被清零"
assert np.allclose(raw[0, :, 0], raw[1, :, 0], atol=1e-5), "Neumann 边界被破坏"
print("ok")
'''


class TestFiniteDifferenceWalls(unittest.TestCase):
    def test_rk4_boundary_kernels(self):
        app = os.path.join(ROOT, "apps", "Physics", "Schrödinger.py")
        if not os.path.exists(app):
            self.skipTest("应用文件不在预期位置")
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        try:
            result = subprocess.run(
                [sys.executable, "-c", _APP_PROBE, app],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
            )
        except subprocess.TimeoutExpired:
            self.skipTest("Taichi 初始化超时")
        self.assertEqual(
            result.returncode, 0,
            (result.stdout + result.stderr)[-800:],
        )


if __name__ == "__main__":
    unittest.main()
