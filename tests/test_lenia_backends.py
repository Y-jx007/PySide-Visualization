# -*- coding: utf-8 -*-
"""跨后端数值一致性：Taichi 直接卷积 vs SciPy FFT。

同一份核、同一份初值、同一套生长函数，两条路径算出的新状态必须一致。
非对称单点核那条同时把 (dx, dy) 的坐标约定钉死：有人把行列偏移对调，
唯一的那个 0 就会跑到转置后的位置，测试立刻失败。
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
APP = os.path.join(ROOT, "apps", "Cellular Automata", "Lenia.py")
SIZE = 256


def _import_app():
    spec = importlib.util.spec_from_file_location("lenia_backend_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    try:
        return _import_app()
    except Exception as exc:          # 缺 taichi / PySide6 的机器上跳过
        pytest.skip(f"Lenia 模块无法导入：{exc}")


@pytest.fixture(scope="module")
def sim(mod):
    try:
        return mod.LeniaSimulation(SIZE, backend="taichi")
    except Exception as exc:          # 没有 GPU 时跳过，CI 仍能跑
        pytest.skip(f"Taichi GPU 不可用：{exc}")


def test_single_tap_orientation(mod, sim):
    """非对称单点核：卷积必须落在 (i-dy, j-dx)，而不是转置或反号的位置。

    Lenia 的定义是 U(x) = Σ K(y-x)·A(y) = Σ K[d]·A(x+d)，所以位于 d 的抽样
    会把 (x+d) 处的值搬到 x 上，也就是把 (140,160) 的 δ 标记在 (140-dy, 160-dx)。
    """
    window, center = mod.KERNEL_WINDOW, mod.MAX_KERNEL_RADIUS
    tap_dy, tap_dx = -5, 3
    kernel = np.zeros((window, window), dtype=np.float32)
    kernel[center + tap_dy, center + tap_dx] = 1.0

    start = np.zeros((SIZE, SIZE), dtype=np.float32)
    start[140, 160] = 1.0

    sim.backend = "taichi"
    sim._install_kernel(kernel, 8)
    sim.set_state_numpy(start)
    sim.step(0.2, 0.7, 1.0, 3)        # 阶跃生长：卷积 0 -> +1，卷积 1 -> -1
    direct = sim.get_state_numpy()

    want = ((140 - tap_dy) % SIZE, (160 - tap_dx) % SIZE)
    zeros = np.argwhere(direct < 0.5)
    assert len(zeros) == 1, f"应当只有一个格子被压到 0，实际 {len(zeros)} 个"
    assert tuple(zeros[0]) == want, f"卷积方向错了：零点在 {tuple(zeros[0])}，应为 {want}"

    sim.backend = "scipy_fft"
    sim.set_state_numpy(start)
    sim.step(0.2, 0.7, 1.0, 3)
    fft = sim.get_state_numpy()
    np.testing.assert_allclose(fft, direct, atol=1e-4)
    sim.backend = "taichi"


def test_symmetric_kernel_matches_fft(mod, sim):
    """常规径向对称核：多步演化后两条路径仍应在 float32 容差内一致。"""
    rng = np.random.default_rng(20261208)
    start = rng.random((SIZE, SIZE), dtype=np.float32)
    args = (13, 3, 0.5, 0.15, [1.0, 0.7, 0.4, 0.0, 0.0, 0.0], 2)

    sim.backend = "taichi"
    sim.update_kernel(*args)
    sim.set_state_numpy(start)
    for _ in range(3):
        sim.step(0.15, 0.02, 0.1, 0)
    direct = sim.get_state_numpy()

    sim.backend = "scipy_fft"
    sim.set_state_numpy(start)
    for _ in range(3):
        sim.step(0.15, 0.02, 0.1, 0)
    fft = sim.get_state_numpy()
    np.testing.assert_allclose(fft, direct, atol=1e-4)
    sim.backend = "taichi"


def test_life_core_rim_is_zero(mod, sim):
    """r == 1 的核外缘必须是 0（曾因 ring_idx 折回而拿到 0.5·β）。"""
    sim.update_kernel(15, 3, 0.5, 0.15, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 5)
    kernel = sim.get_kernel_preview()
    center = mod.MAX_KERNEL_RADIUS
    dy, dx = np.ogrid[-center:center + 1, -center:center + 1]
    rim = np.sqrt(dx * dx + dy * dy) / 15.0 == 1.0
    assert rim.any(), "R=15 应当有整数勾股点落在圆周上"
    assert float(kernel[rim].max()) == 0.0


def test_kernel_is_normalized(mod, sim):
    sim.update_kernel(40, 6, 0.5, 0.15, [1.0] * 6, 1)
    vals = sim.kernel_vals.to_numpy()[: sim._kernel_count_py]
    assert abs(float(vals.sum()) - 1.0) < 1e-5


def test_negative_beta_preserves_the_kernel_sign(mod, sim):
    """负 β 是减去的环，不是 |β|：L1 归一化后总和必须为 -1。"""
    sim.update_kernel(40, 6, 0.5, 0.15, [-1.0] * 6, 1)
    vals = sim.kernel_vals.to_numpy()[: sim._kernel_count_py]
    assert abs(float(vals.sum()) + 1.0) < 1e-5
    assert float(vals.min()) < 0.0


def test_mixed_beta_near_zero_sum_is_not_blown_up(mod, sim):
    """正负抵消时不能用有符号和归一化，否则分母接近 0。"""
    betas = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    sim.update_kernel(40, 6, 0.5, 0.15, betas, 1)
    vals = sim.kernel_vals.to_numpy()[: sim._kernel_count_py]
    assert np.isfinite(vals).all()
    assert float(np.max(np.abs(vals))) < 10.0


def test_corrupt_preset_file_is_never_overwritten(mod, tmp_path):
    """损坏的预设库不能把整个画廊搞崩，也不能被一次保存静默吞掉。"""
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a zip archive")
    old_file, old_error = mod.PRESET_FILE, mod._PRESET_LOAD_ERROR
    mod.PRESET_FILE = str(broken)
    try:
        assert mod.PresetGallery.load_preset_dict() == {}
        with pytest.raises(RuntimeError):
            mod.PresetGallery.save_preset_dict({})
        assert broken.read_bytes() == b"not a zip archive"
    finally:
        mod.PRESET_FILE = old_file
        mod._PRESET_LOAD_ERROR = old_error


def test_preset_save_is_atomic(mod, tmp_path):
    path = tmp_path / "presets.npz"
    old_file, old_error = mod.PRESET_FILE, mod._PRESET_LOAD_ERROR
    mod.PRESET_FILE = str(path)
    mod._PRESET_LOAD_ERROR = None
    try:
        data = {"demo": {
            "state": np.zeros((4, 4), dtype=np.float32),
            "params": np.arange(16, dtype=np.float32),
        }}
        mod.PresetGallery.save_preset_dict(data)
        assert path.exists()
        assert not os.path.exists(str(path) + ".tmp"), "临时文件应当已被原子替换"
        assert list(mod.PresetGallery.load_preset_dict()) == ["demo"]
    finally:
        mod.PRESET_FILE = old_file
        mod._PRESET_LOAD_ERROR = old_error


# ---------------------------------------------------------------------------
# 下面两条用子进程跑：都会新建 LeniaSimulation（ti.reset 会作废同进程里
# 其它模拟实例的字段），隔离起来才不会污染上面的模块级 fixture。
# ---------------------------------------------------------------------------
_PROBE_BACKEND = r"""
import importlib.util, sys
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("lenia_probe", sys.argv[2])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import torch
if not torch.cuda.is_available():
    print("SKIP")
    raise SystemExit(0)
sim = m.LeniaSimulation(512, backend="scipy_fft")
sim.update_kernel(20, 3, 0.5, 0.15, [1.0, 0.8, 0.6, 0.0, 0.0, 0.0], 2)
sim.random_state()
sim.step(0.15, 0.02, 0.1, 0)
state = sim.get_state_numpy()
print("torch_state", sim._torch_state is not None)
print("backend", sim.active_backend())
print("mean", float(state.mean()))
"""


def test_explicit_backend_does_not_duplicate_state(tmp_path):
    """显式 scipy_fft 时不能再偷偷建一份 torch 状态。

    否则 512 以上会变成：random_state() 写 torch、step() 读 Taichi、读回又是
    torch——两套状态各自"正常"，合起来每一步都算在空场上。
    """
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", _PROBE_BACKEND, ROOT, APP],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if "SKIP" in result.stdout:
        pytest.skip("本机没有 CUDA")
    lines = dict(line.split(" ", 1) for line in result.stdout.strip().splitlines()
                 if " " in line)
    assert lines["torch_state"] == "False"
    assert lines["backend"] == "scipy_fft"
    assert float(lines["mean"]) > 0.0


def test_explicit_torch_without_cuda_raises(mod):
    """显式要 torch 却没 CUDA 时应当报错，而不是悄悄退回 Taichi。"""
    try:
        import torch
    except ImportError:
        pytest.skip("没有安装 torch")
    if torch.cuda.is_available():
        pytest.skip("本机有 CUDA，无法验证失败路径")
    with pytest.raises(RuntimeError):
        mod.LeniaSimulation(256, backend="torch")


_PROBE_BETA = r"""
import importlib.util, os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, sys.argv[1])
import numpy as np
from PySide6.QtWidgets import QApplication
spec = importlib.util.spec_from_file_location("lenia_probe", sys.argv[2])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
app = QApplication.instance() or QApplication([])
win = m.LeniaApp()
presets = m.PresetGallery.load_preset_dict()
name, data = max(presets.items(),
                 key=lambda kv: float(np.max(np.asarray(kv[1]["params"])[4:10])))
raw = float(np.max(np.asarray(data["params"])[4:10]))
win._apply_preset_data(data)
loaded = max(win.betas)
win.sliders["R"].setValue(win.sliders["R"].value() - 2)   # 动一个无关参数
app.processEvents()
after = max(win.betas)
print("raw", repr(raw))
print("loaded", repr(loaded))
print("after", repr(after))
"""


def test_beta_precision_survives_other_param_edits():
    """β 只由自己的滑块回写：动 R 不能把 1.2487 悄悄量化成 1.249。"""
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", _PROBE_BETA, ROOT, APP],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-1500:]
    values = dict(line.split(" ", 1) for line in result.stdout.strip().splitlines()
                  if " " in line)
    raw = float(values["raw"])
    assert abs(float(values["loaded"]) - raw) < 1e-6, "载入就已经被量化了"
    assert abs(float(values["after"]) - raw) < 1e-6, (
        f"动 R 之后 β 从 {raw} 变成了 {values['after']}"
    )
