# -*- coding: utf-8 -*-
"""Nonlinear optics in one window: three regimes of the same idea.

    space  i psi_t = -1/2 lap(psi) - |psi|^2 psi     (self-focusing, filaments)
    time   i A_z   = (beta2/2) A_tt - |A|^2 A        (SPM, solitons)
    double dA1/dz  = i kappa A2 A1* exp(-i dk z)     (chi-2, phase matching)

The first two are cubic nonlinearities (chi-3, present in every medium); the
third is quadratic and only exists where the crystal lacks inversion symmetry.
The mode selector swaps the model, the panel and the canvas; the solvers live in
support/physics/nls.py, spm.py and shg.py.
"""
import time

import numpy as np

from PySide6.QtCore import QEvent
from PySide6.QtGui import QFont, QImage, QPalette

from common.lab_window import LabWindow
from common.qt_base import (
    LabeledSlider, QCheckBox, QColor, QComboBox, QFileDialog, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPainter, QPen, QPointF, QPushButton,
    QRectF, QScrollArea, QSizePolicy, QSlider, QStackedWidget, QTabWidget,
    QTimer, QVBoxLayout, QWidget, Qt, run_app,
)
from common.field_canvas import ArrayCanvas
from support.physics.nls import MODELS, NLSE, PALETTE, PRESETS, palette_lut
from support.physics.mixing import PulseSHG, SFGMap, cascaded_phase_shift
from support.physics.beam2d import CascadedBeam, TwinBeamField
from support.physics.coupled import (
    CoupledNLSE, DFGCoupling, Field, FWMCoupling, NumericalDivergence,
    SFGCoupling, SHGCoupling, grid,
)
from support.physics.quantum import photon_difference_variance, shot_noise_variance
from support.physics.shg import SHGMap, beam_lut
from support.physics.spm import TemporalNLSE

MODES = ("空间孤子", "时间孤子", "调频")
SPACE_PROCESSES = ("单场", "双场倍频", "三场和频", "三场差频", "四波混频")
SINGLE_VIEWS = ("场", "动量谱")
COUPLED_VIEWS = ("基频", "倍频", "总强度", "相位 A₁", "相位 A₂")
SFG_VIEWS = ("A₁ 强度", "A₂ 强度", "A₃ 强度", "总强度",
             "相位 A₁", "相位 A₂", "相位 A₃")
DFG_VIEWS = ("泵浦", "信号", "闲频", "总强度",
             "相位 泵浦", "相位 信号", "相位 闲频")
FWM_VIEWS = DFG_VIEWS
PHASE_LUT_SIZE = 720
PHASE_GAIN = 1.5           # Oklab 相位色按 |A|/max 调制，和 Schrödinger 一致

MIX_HTML = {
    "孪生光束": (
        '<div style="font-size:12px; color:#1b1b1b;">aₛ(out) = aₛ cosh r + aᵢ† sinh r</div>'
        '<div style="font-size:12px; color:#1b1b1b;">aᵢ(out) = aᵢ cosh r + aₛ† sinh r</div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "泵浦未耗尽：每产生一对光子，两臂各加一个 → 差值噪声被压到真空底。</div>"
    ),
    "级联 χ²": (
        '<div style="font-size:12px; color:#1b1b1b;">Δφ ≈ −(κ²/2Δk)·I·L&thinsp;&thinsp;(|Δk| ≫ κ√I)</div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "倍频长不起来，却仍回踢基频：失配的 χ⁽²⁾ 等效成 χ⁽³⁾，符号随 Δk 翻转"
        "（此演示固定 Δk=+40，故为自散焦）。</div>"
    ),
    "脉冲倍频": (
        '<div style="font-size:12px; color:#1b1b1b;">∂A₁/∂z = iκA₂A₁*e<sup>−iΔkz</sup> − i(β₁/2)∂²A₁/∂t²</div>'
        '<div style="font-size:12px; color:#1b1b1b;">∂A₂/∂z = i(κ/2)A₁²e<sup>+iΔkz</sup> − i(β₂/2)∂²A₂/∂t² + δ∂A₂/∂t</div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "δ = 1/v_g(2ω) − 1/v_g(ω)：倍频跑得快慢不同，会从泵浦里滑出去。</div>"
    ),
    "四波混频": (
        '<div style="font-size:12px; color:#1b1b1b;">dA₃/dz = iκ(2P²)A₃ + iκA₁A₂A₄*&thinsp;e<sup>+iΔkz</sup></div>'
        '<div style="font-size:12px; color:#1b1b1b;">dA₄/dz = iκ(2P²)A₄ + iκA₁A₂A₃*&thinsp;e<sup>+iΔkz</sup></div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "两束泵浦（各 P）未耗尽；第二项产生相位共轭波，第一项是交叉相位调制。</div>"
    ),
    "和频": (
        '<div style="font-size:12px; color:#1b1b1b;">da₁/dz = iκ·a₃a₂*&thinsp;e<sup>+iΔkz</sup></div>'
        '<div style="font-size:12px; color:#1b1b1b;">da₂/dz = iκ·a₃a₁*&thinsp;e<sup>+iΔkz</sup></div>'
        '<div style="font-size:12px; color:#1b1b1b;">da₃/dz = iκ·a₁a₂&thinsp;e<sup>−iΔkz</sup></div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "两束输入各出一个光子合成一个 ω₃：n₁+n₃、n₂+n₃ 守恒。</div>"
    ),
    "差频": (
        '<div style="font-size:12px; color:#1b1b1b;">da₁/dz = iκ·a₂a₃&thinsp;e<sup>+iΔkz</sup></div>'
        '<div style="font-size:12px; color:#1b1b1b;">da₂/dz = iκ·a₁a₃*&thinsp;e<sup>−iΔkz</sup></div>'
        '<div style="font-size:12px; color:#1b1b1b;">da₃/dz = iκ·a₁a₂*&thinsp;e<sup>−iΔkz</sup></div>'
        '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
        "一个泵浦光子劈成闲频+信号：n₁+n₂、n₁+n₃ 守恒。</div>"
    ),
}

SPACE_HTML = (
    '<div style="font-size:13px; color:#1b1b1b;">i&thinsp;∂ψ/∂t = −½∇²ψ − |ψ|²ψ</div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "Kerr：强光抬高折射率 n = n₀ + n₂I，亮处势更低 → 光束自透镜。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "衍射想摊开、自聚焦想收紧：低于阈值散开，超过则坍缩。</div>"
    '<div style="font-size:10px; color:#5c5c5c; margin-top:2px;">'
    "饱和 |ψ|²/(1+|ψ|²/I<sub>s</sub>)：强光时响应封顶，坍缩停在有限尺度。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "纯 Kerr：F=I；立方-五次：F=I(1−κI)，κI&gt;1 后转自散焦；"
    "光学晶格：V=−V₀[cos²(πx/a)+cos²(πy/a)]。</div>"
)

SPACE_FWM_HTML = (
    '<div style="font-size:12px; color:#1b1b1b;">∂Aₚ/∂z = iDₚ∇²Aₚ + 2iκAₚ*AₛAᵢ&thinsp;e<sup>+iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂Aₛ/∂z = iDₛ∇²Aₛ + iκAₚ²Aᵢ*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂Aᵢ/∂z = iDᵢ∇²Aᵢ + iκAₚ²Aₛ*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "简并 FWM：2ωₚ=ωₛ+ωᵢ，Δk=kₛ+kᵢ−2kₚ；图示仅 FWM 项，"
    "SPM/XPM 与饱和项见 support/physics/coupled.py。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "η = Pᵢ/Pₚ(0)；守恒：Pₚ+2Pₛ、Pₛ−Pᵢ。</div>"
)

SPACE_DFG_HTML = (
    '<div style="font-size:12px; color:#1b1b1b;">∂Aₚ/∂z = iDₚ∇²Aₚ + iκAₛAᵢ&thinsp;e<sup>+iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂Aₛ/∂z = iDₛ∇²Aₛ + iκAₚAᵢ*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂Aᵢ/∂z = iDᵢ∇²Aᵢ + iκAₚAₛ*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "ωₚ = ωₛ+ωᵢ，Δk = kₚ−kₛ−kᵢ；一束泵浦 + 一束信号，闲频从零开始。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "η = Pᵢ/Pₚ(0)；守恒：Pₚ+Pₛ、Pₚ+Pᵢ、Pₛ−Pᵢ。</div>"
)

SPACE_SFG_HTML = (
    '<div style="font-size:12px; color:#1b1b1b;">∂A₁/∂z = iD₁∇²A₁ + iκA₃A₂*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂A₂/∂z = iD₂∇²A₂ + iκA₃A₁*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂A₃/∂z = iD₃∇²A₃ + iκA₁A₂&thinsp;e<sup>+iΔkz</sup></div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "ω₃ = ω₁+ω₂，Δk = k₃−k₁−k₂；A₁、A₂ 是两束高斯泵浦，A₃ 从零开始。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "η = P₃/P₁(0)，不把三场复振幅直接相加；总强度 = I₁+I₂+I₃。</div>"
)

SPACE_SHG_HTML = (
    '<div style="font-size:12px; color:#1b1b1b;">∂A₁/∂z = iD₁∇²A₁ + iκA₂A₁*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">∂A₂/∂z = iD₂∇²A₂ + i(κ/2)A₁²&thinsp;e<sup>+iΔkz</sup></div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "两个频率的二维场：基频一边衍射一边把能量交给倍频；D₂ = D₁/2。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "视图可切到相位；η 是倍频占的能流份额，默认每帧 z+0.03，"
    "要跑一段 z 才明显。</div>"
)

TIME_HTML = (
    '<div style="font-size:13px; color:#1b1b1b;">i&thinsp;∂A/∂z + ½β₂&thinsp;∂²A/∂t² + |A|²A = 0</div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "色散让脉冲展宽、非线性让它自相位调制；两者平衡就是孤子。</div>"
    '<div style="font-size:10px; color:#4a4a4a; margin-top:2px;">'
    "阶数 N = √(γP₀T₀²/|β₂|)：1 不变、2 呼吸、≥3 分裂。</div>"
)

DOUBLE_HTML = (
    '<div style="font-size:12px; color:#1b1b1b;">dA₁/dz = iκ·A₂A₁*&thinsp;e<sup>−iΔkz</sup></div>'
    '<div style="font-size:12px; color:#1b1b1b;">dA₂/dz = i(κ/2)·A₁²&thinsp;e<sup>+iΔkz</sup></div>'
    '<div style="font-size:10px; color:#4a4a4a; margin-top:4px;">'
    "κ ∝ χ⁽²⁾ 只在非中心对称介质里；小图就是 Δk 被补平的过程。</div>"
)

TIPS = {
    "空间孤子": (
        "左键可再种一束光；「空间过程」可切到双场倍频、三场和频/差频；"
        "「光学晶格」给单场加周期势 V(x,y)。"
    ),
    "时间孤子": (
        "横轴是延迟时间 t = t_lab − z/v_g，竖轴是传播距离 z；"
        "下方小图是当前频谱，自相位调制让它对称展宽——超连续谱的起点。"
    ),
    "调频": (
        "横轴是晶体位置 z，竖轴是 Δk，颜色越深表示该过程的产物越强；"
        "倍频时扇形条纹就是 Maker 条纹，左侧色带是同一套色阶的图例。"
    ),
}

_PHASE_LUT = None


def phase_lut():
    """Oklab hue ramp (L=0.8, chroma=0.4), the same one the Schrödinger app uses."""
    global _PHASE_LUT
    if _PHASE_LUT is None:
        angle = np.linspace(0.0, 2.0 * np.pi, PHASE_LUT_SIZE, endpoint=False)
        light = np.full_like(angle, 0.8)
        a = 0.4 * np.cos(angle)
        b = 0.4 * np.sin(angle)
        lms = np.stack([
            light + 0.3963377774 * a + 0.2158037573 * b,
            light - 0.1055613458 * a - 0.0638541728 * b,
            light - 0.0894841775 * a - 1.2914855480 * b,
        ], axis=1)
        lms3 = lms ** 3
        rgb = np.stack([
            4.0767416621 * lms3[:, 0] - 3.3077115913 * lms3[:, 1]
            + 0.2309699292 * lms3[:, 2],
            -1.2684380046 * lms3[:, 0] + 2.6097574011 * lms3[:, 1]
            - 0.3413193965 * lms3[:, 2],
            -0.0041960863 * lms3[:, 0] - 0.7034186147 * lms3[:, 1]
            + 1.7076147010 * lms3[:, 2],
        ], axis=1)
        srgb = np.where(
            rgb <= 0.0031308,
            12.92 * rgb,
            1.055 * np.power(np.clip(rgb, 0.0, None), 1.0 / 2.4) - 0.055,
        )
        _PHASE_LUT = np.clip(srgb * 255.0, 0.0, 255.0).astype(np.uint8)
    return _PHASE_LUT


class ResponsePlot(QWidget):
    """空间模式：响应因子与两能级布居随光强的变化。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(96)
        self.sim = None
        self.peak = 0.0
        self.setToolTip(
            "横轴光强，纵轴响应因子与能级布居：ΔN/N = 1/(1+I/Iₛ) 是还能响应的比例，"
            "N₁、N₂ 在强光下趋于均分（漂白）；立方-五次模型里响应可以变负（自散焦）。"
        )

    def update_state(self, sim, peak):
        self.sim = sim
        self.peak = float(peak)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.fillRect(rect, QColor(255, 255, 255))
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        sim = self.sim
        if sim is None:
            painter.end()
            return
        left, top, right, bottom = 24.0, 14.0, 8.0, 18.0
        plot = QRectF(left, top, max(10.0, rect.width() - left - right),
                      max(10.0, rect.height() - top - bottom))
        saturable = sim.model == "饱和"
        saturating = sim.model in ("饱和", "双光子吸收", "饱和吸收")
        negative = sim.model == "立方-五次"
        if saturating:
            x_max = 2.0 * sim.saturation
        elif sim.model == "纯 Kerr":
            x_max = max(2.0 * self.peak, 1.0)
        elif negative:
            x_max = min(2.0 / max(sim.kappa, 1e-6), 200.0)
        else:
            x_max = max(1.0 / max(sim.kappa, 1e-6), 1.0)
        x = np.linspace(0.0, x_max, 140)
        y_lo = -1.0 if negative else 0.0

        def sx(value):
            return plot.left() + plot.width() * min(max(value / x_max, 0.0), 1.0)

        def sy(value):
            frac = (value - y_lo) / (1.0 - y_lo)
            return plot.bottom() - plot.height() * min(max(frac, 0.0), 1.0)

        painter.setPen(QPen(QColor(238, 238, 238), 1))
        for fraction in (0.25, 0.5, 0.75):
            y = sy(y_lo + fraction * (1.0 - y_lo))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if negative:
            painter.setPen(QPen(QColor(170, 170, 170), 1, Qt.DashLine))
            painter.drawLine(QPointF(plot.left(), sy(0.0)),
                             QPointF(plot.right(), sy(0.0)))
        painter.setPen(QPen(QColor(190, 190, 190), 1))
        painter.drawLine(QPointF(plot.left(), plot.bottom()),
                         QPointF(plot.right(), plot.bottom()))
        painter.drawLine(QPointF(plot.left(), plot.top()),
                         QPointF(plot.left(), plot.bottom()))
        curve = sim.response(x)
        painter.setPen(QPen(QColor(24, 96, 150), 1.8))
        painter.drawPolyline([QPointF(sx(xi), sy(yi)) for xi, yi in zip(x, curve)])
        if saturable:
            s = x / sim.saturation
            painter.setPen(QPen(QColor(150, 150, 150), 1.0, Qt.DashLine))
            for share in ((s + 2.0) / (2.0 * (1.0 + s)), s / (2.0 * (1.0 + s))):
                painter.drawPolyline(
                    [QPointF(sx(xi), sy(yi)) for xi, yi in zip(x, share)]
                )
        painter.setPen(QPen(QColor(200, 120, 40), 1.2, Qt.DashLine))
        cursor = sx(self.peak)
        painter.drawLine(QPointF(cursor, plot.top()), QPointF(cursor, plot.bottom()))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(200, 120, 40))
        painter.drawEllipse(QPointF(cursor, sy(float(sim.response(self.peak)))), 3.0, 3.0)
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        # 和振子 P(E) 一致的轴标注：纵轴名在轴上方，横轴名在轴右端
        ratio = (1.0 / (1.0 + self.peak / sim.saturation) if saturating
                 else (1.0 if sim.model == "纯 Kerr"
                       else 1.0 - sim.kappa * self.peak))
        painter.drawText(QRectF(plot.left() + 2, plot.top() - 14, 90, 12),
                         Qt.AlignLeft, "响应 ↑ %.2f" % ratio)
        painter.drawText(QRectF(plot.right() - 40, plot.bottom() + 2, 38, 12),
                         Qt.AlignRight, "I →")
        painter.end()


class SpectrumPlot(QWidget):
    """时间模式：当前脉冲的频谱（dB）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(88)
        self.sim = None
        self.setToolTip("脉冲的频谱（对数）：自相位调制越强，谱越宽。")

    def update_state(self, sim):
        self.sim = sim
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.fillRect(rect, QColor(255, 255, 255))
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        sim = self.sim
        if sim is None:
            painter.end()
            return
        left, top, right, bottom = 6.0, 6.0, 6.0, 16.0
        plot = QRectF(left, top, max(10.0, rect.width() - left - right),
                      max(10.0, rect.height() - top - bottom))
        curve = sim.spectrum_db()
        x = np.linspace(0.0, 1.0, curve.size)
        painter.setPen(QPen(QColor(24, 96, 150), 1.5))
        painter.drawPolyline(
            [QPointF(plot.left() + plot.width() * xi,
                     plot.bottom() - plot.height() * yi)
             for xi, yi in zip(x, curve)]
        )
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(plot.left(), rect.bottom() - 14, 90, 12),
                         Qt.AlignLeft, "−ω ← 0 → +ω")
        painter.drawText(QRectF(rect.right() - 110, rect.bottom() - 14, 104, 12),
                         Qt.AlignRight, "Δω = %.2f" % sim.spectral_width())
        painter.end()


class FringePlot(QWidget):
    """倍频模式：出射面效率 vs Δk。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(58)
        self.model = None
        self.setToolTip(
            "出射面的倍频效率随相位失配的变化（扫描看到的 Maker 曲线）。\n"
            "按能量算：相位匹配且晶体够长时泵浦被耗尽，效率可达 100%。"
        )

    def update_model(self, model):
        self.model = model
        self.update()

    def peak_text(self, model):
        """倍频/和频/差频按百分比，四波混频按共轭转换率（0..1）。"""
        peak = model.peak_efficiency()
        if getattr(model, "branch", "") == "四波混频":
            return "共轭 %.1f%%" % (peak * 100.0)
        return "峰值 %.1f%%" % (peak * 100.0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.fillRect(rect, QColor(255, 255, 255))
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        model = self.model
        if model is None:
            painter.end()
            return
        left, top, right, bottom = 6.0, 6.0, 6.0, 16.0
        plot = QRectF(left, top, max(10.0, rect.width() - left - right),
                      max(10.0, rect.height() - top - bottom))
        curve = model.efficiency()
        peak = float(curve.max()) or 1.0
        x = np.linspace(0.0, 1.0, curve.size)
        painter.setPen(QPen(QColor(24, 96, 150), 1.4))
        painter.drawPolyline(
            [QPointF(plot.left() + plot.width() * xi,
                     plot.bottom() - plot.height() * (yi / peak))
             for xi, yi in zip(x, curve)]
        )
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(plot.left(), rect.bottom() - 14, 120, 12),
                         Qt.AlignLeft, "−Δk ← 0 → +Δk")
        painter.drawText(QRectF(rect.right() - 120, rect.bottom() - 14, 114, 12),
                         Qt.AlignRight, self.peak_text(model))
        painter.end()


class BeamStrip(QWidget):
    """倍频模式：完整光谱色标 + 当前转换率游标。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(34)
        self.model = None
        self.left_text = "800 nm"
        self.right_text = "400 nm"
        self.unit = "已转换"
        self.setToolTip(
            "与图像同一套墨青色阶的图例：浅端是 800 nm 基频，深端是 400 nm 倍频，"
            "游标标出当前转换率。"
        )

    def update_model(self, model):
        self.model = model
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor(255, 255, 255))
        model = self.model
        if model is None:
            painter.end()
            return
        table = np.ascontiguousarray(beam_lut()[None, :, :])
        width = table.shape[1]
        image = QImage(table.data, width, 1, 3 * width, QImage.Format_RGB888).copy()
        band = QRectF(4.0, 3.0, rect.width() - 8.0, 12.0)
        painter.drawImage(band, image)
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(band)
        converted = float(model.conversions()[-1])
        marker = band.left() + band.width() * min(max(converted, 0.0), 1.0)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 2.6))
        painter.drawLine(QPointF(marker, band.top() - 1.0),
                         QPointF(marker, band.bottom() + 1.0))
        painter.setPen(QPen(QColor(40, 40, 40, 200), 1.2))
        painter.drawLine(QPointF(marker, band.top() - 1.0),
                         QPointF(marker, band.bottom() + 1.0))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(4, 16, 80, 14), Qt.AlignLeft, self.left_text)
        painter.drawText(QRectF(rect.width() - 84, 16, 80, 14),
                         Qt.AlignRight, self.right_text)
        painter.drawText(QRectF(4, 16, rect.width() - 8, 14), Qt.AlignCenter,
                         "%s %.0f%%" % (self.unit, converted * 100.0))
        painter.end()


class PhaseStrip(QWidget):
    """相位色带图例：−π … +π。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(18)
        self.setToolTip(
            "Schrödinger 的 Oklab 色带（L=0.8, C=0.4）。"
            "亮度 = 1.5·|A|/max（超过 255 截断）；"
            "|A|/max < 0.5% 全遮罩，0.5–3.5% 线性渐显。"
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor(255, 255, 255))
        table = np.ascontiguousarray(phase_lut()[None, :, :])
        width = table.shape[1]
        image = QImage(table.data, width, 1, 3 * width, QImage.Format_RGB888).copy()
        band = QRectF(4.0, 3.0, rect.width() - 8.0, 12.0)
        painter.drawImage(band, image)
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(band)
        painter.end()


class EtaPlot(QWidget):
    """倍频占比 η 随传播距离 z 的曲线。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(78)
        self.zs = []
        self.etas = []
        self.title = "η 占比"
        self.setToolTip("倍频/闲频能流份额 η 随 z 的演化。")

    def set_title(self, title):
        self.title = title
        self.update()

    def set_data(self, zs, etas):
        self.zs = list(zs)
        self.etas = list(etas)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor(255, 255, 255))
        plot = QRectF(34.0, 14.0, max(20.0, rect.width() - 44.0),
                      max(20.0, rect.height() - 30.0))
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(plot)
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        if len(self.zs) < 2:
            painter.drawText(rect, Qt.AlignCenter, "η(z)  等待传播")
            painter.end()
            return
        z_max = max(self.zs[-1], 1e-9)
        eta_max = max(0.02, min(1.0, max(self.etas) * 1.1))

        def sx(z):
            return plot.left() + plot.width() * min(max(z / z_max, 0.0), 1.0)

        def sy(eta):
            return plot.bottom() - plot.height() * min(max(eta / eta_max, 0.0), 1.0)

        painter.setPen(QPen(QColor(238, 238, 238), 1))
        for fraction in (0.25, 0.5, 0.75):
            y = sy(eta_max * fraction)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        painter.setPen(QPen(QColor(48, 112, 130), 1.8))
        points = [QPointF(sx(z), sy(e)) for z, e in zip(self.zs, self.etas)]
        segments = []
        start = 0
        gap_limit = max(0.05, 0.08 * z_max)
        for i in range(1, len(self.zs)):
            gap = self.zs[i] - self.zs[i - 1]
            if gap <= 0.0 or gap > gap_limit:
                if i - start >= 2:
                    segments.append(points[start:i])
                start = i
        if len(points) - start >= 2:
            segments.append(points[start:])
        for segment in segments:
            painter.drawPolyline(segment)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(2, 1, 60, 12), Qt.AlignLeft, self.title)
        painter.drawText(QRectF(2, plot.top() + 2, 28, 12), Qt.AlignRight,
                         "%.0f%%" % (100.0 * eta_max))
        painter.drawText(QRectF(2, plot.bottom() - 12, 28, 12), Qt.AlignRight, "0")
        painter.drawText(QRectF(plot.right() - 60, plot.top() - 12, 60, 12),
                         Qt.AlignRight, "%.1f%%" % (100.0 * self.etas[-1]))
        painter.drawText(QRectF(plot.right() - 60, plot.bottom() + 1, 60, 12),
                         Qt.AlignRight, "z %.2f" % z_max)
        painter.end()


class OscillatorPlot(QWidget):
    """P–E 曲线：线性振子 vs 非简谐振子，游标在当前峰值场强上。"""

    BETA = 0.02          # 示意用的非谐系数（不是物理单位）
    E_MAX = 8.0          # 与场上峰值量级对齐，游标才不会一直贴边

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(82)
        self.field = 0.0
        self.setToolTip(
            "横轴场强 E、纵轴极化 P：直线是简谐（线性）响应，"
            "弯上去这条是非简谐——高次项就是从这里来的。\n"
            "弯曲越早出现，同样场强下非线性越明显；竖线是当前的峰值场强。"
        )

    def update_state(self, field):
        self.field = float(field)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.fillRect(rect, QColor(255, 255, 255))
        painter.setPen(QPen(QColor(214, 214, 214), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)
        left, top, right, bottom = 20.0, 16.0, 8.0, 22.0
        plot = QRectF(left, top, max(10.0, rect.width() - left - right),
                      max(10.0, rect.height() - top - bottom))
        e = np.linspace(0.0, self.E_MAX, 120)
        cubic = e + self.BETA * e ** 3
        y_max = float(cubic[-1])

        def sx(value):
            return plot.left() + plot.width() * min(max(value / self.E_MAX, 0.0), 1.0)

        def sy(value):
            return plot.bottom() - plot.height() * min(max(value / y_max, 0.0), 1.0)

        painter.setPen(QPen(QColor(190, 190, 190), 1))
        painter.drawLine(QPointF(plot.left(), plot.bottom()),
                         QPointF(plot.right(), plot.bottom()))
        painter.drawLine(QPointF(plot.left(), plot.top()),
                         QPointF(plot.left(), plot.bottom()))
        painter.setPen(QPen(QColor(160, 160, 160), 1.0, Qt.DashLine))
        painter.drawPolyline([QPointF(sx(xi), sy(xi / y_max * y_max)) for xi in e])
        painter.setPen(QPen(QColor(24, 96, 150), 1.8))
        painter.drawPolyline([QPointF(sx(xi), sy(yi)) for xi, yi in zip(e, cubic)])
        cursor = sx(self.field)
        painter.setPen(QPen(QColor(200, 120, 40), 1.2, Qt.DashLine))
        painter.drawLine(QPointF(cursor, plot.top()), QPointF(cursor, plot.bottom()))
        peak = self.field + self.BETA * self.field ** 3
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(200, 120, 40))
        painter.drawEllipse(QPointF(cursor, sy(peak)), 3.0, 3.0)
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(plot.left() + 2, plot.top() - 14, 40, 12),
                         Qt.AlignLeft, "P ↑")
        painter.drawText(QRectF(plot.right() - 40, plot.bottom() + 2, 38, 12),
                         Qt.AlignRight, "E →")
        painter.drawText(QRectF(plot.left() + 2, plot.top() + 1, 120, 12),
                         Qt.AlignLeft, "实线 非简谐 / 虚线 线性")
        painter.end()


class MomentumSketch(QWidget):
    """2k₁ 与 k₂ 的动量示意；开周期极化时补上 K = 2π/Λ。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(38)
        self.show_qpm = False
        self.period = 0.0
        self.setToolTip(
            "相位匹配就是动量守恒：倍频波的波矢 k₂ 要等于两个基频光子之和 2k₁。"
            "\n差出来的那一段就是 Δk；周期极化用 K = 2π/Λ 把它补平。"
        )

    def update_state(self, show_qpm, period):
        self.show_qpm = bool(show_qpm)
        self.period = float(period)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor(255, 255, 255))
        x0 = 26.0
        y1 = 13.0
        y2 = 28.0
        base = 120.0
        gap = 34.0
        ink = QColor(24, 96, 150)
        painter.setPen(QPen(ink, 1.6))
        painter.drawLine(QPointF(x0, y1), QPointF(x0 + base, y1))
        painter.drawLine(QPointF(x0 + base, y1 - 4), QPointF(x0 + base, y1 + 4))
        painter.drawLine(QPointF(x0, y2), QPointF(x0 + base + gap, y2))
        painter.drawLine(QPointF(x0 + base + gap, y2 - 4),
                         QPointF(x0 + base + gap, y2 + 4))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QColor(110, 110, 110))
        painter.drawText(QRectF(2, y1 - 6, 24, 12), Qt.AlignLeft, "2k₁")
        painter.drawText(QRectF(2, y2 - 6, 24, 12), Qt.AlignLeft, "k₂")
        if self.show_qpm:
            painter.setPen(QPen(QColor(200, 120, 40), 1.6, Qt.DashLine))
            painter.drawLine(QPointF(x0 + base, y2), QPointF(x0 + base + gap, y2))
            painter.setPen(QColor(200, 120, 40))
            painter.drawText(QRectF(x0 + base - 6, y2 + 2, 90, 12), Qt.AlignLeft,
                             "K = 2π/Λ")
        else:
            painter.setPen(QPen(QColor(200, 120, 40), 1.2, Qt.DashLine))
            painter.drawLine(QPointF(x0 + base, y1), QPointF(x0 + base + gap, y1))
            painter.setPen(QColor(200, 120, 40))
            painter.drawText(QRectF(x0 + base - 4, y1 - 14, 90, 12), Qt.AlignLeft,
                             "Δk")
        painter.end()


class OpticsCanvas(ArrayCanvas):
    """一个画布，三种模式：场 / 水落图 / 相位匹配图。"""

    def __init__(self, window, parent=None):
        super().__init__(aspect=1.0, minimum=(480, 480), parent=parent)
        # 固定方形画布：图像按 640×640 出，窗口变大时四周留白，不再假装可扩展。
        self.setFixedSize(640, 640)
        self.setCursor(Qt.CrossCursor)
        self.window = window
        self.mode = MODES[0]
        # 直接在启动时就要 GPU：640² 比原来的 192² 细三倍多，画面不再靠放大糊上去。
        self.space = NLSE(size=640, backend="torch")
        self.time = TemporalNLSE(backend="torch")
        self.torch_ok = self._prepare_torch()
        if not self.torch_ok:
            # 384² 是晶格验证通过的工作分辨率；192² 对晶格有 ~40% 复振幅误差。
            # NumPy 384² 约 20 ms/步，3 步/帧仍可交互。
            self.space = NLSE(size=384, backend="numpy")
            self.time = TemporalNLSE(backend="numpy")
        self.doubling = SHGMap()
        self.sfg = SFGMap()
        self.pulse = PulseSHG()
        self.beam = CascadedBeam()
        self.quantum_gain = 4.0
        self.process = "倍频"
        self.log_view = False
        self.space_view = "场"
        self.space_process = SPACE_PROCESSES[0]
        self.coupled = None
        self.coupled_mr0 = 0.0
        self._coupled_fields = None
        self._coupled_metrics = None
        self.sfg_coupled = None
        self.sfg_p1_0 = 0.0
        self.sfg_q1_0 = 0.0
        self.sfg_q2_0 = 0.0
        self._sfg_fields = None
        self._sfg_metrics = None
        self.dfg_coupled = None
        self.dfg_p0 = 0.0
        self.dfg_q_ps0 = 0.0
        self.dfg_q_pi0 = 0.0
        self.dfg_q_si0 = 0.0
        self._dfg_fields = None
        self._dfg_metrics = None
        self.fwm_coupled = None
        self.fwm_p0 = 0.0
        self.fwm_q_p2s0 = 0.0
        self.fwm_q_si0 = 0.0
        self._fwm_fields = None
        self._fwm_metrics = None
        self.z_history = []
        self.eta_history = []
        self._coupled_lut = None
        self._coupled_lut_key = None
        self._phase_lut_torch = None
        self._phase_lut_key = None
        self._r2_torch = None
        self._r2_key = None

    def _prepare_torch(self):
        """在窗口出现之前把 torch / cuFFT 全部预热好，运行期不再切换后端。"""
        try:
            import torch  # noqa: F401 - 启动期一次性 import
        except ImportError:
            return False
        try:
            ok_space = self.space.enable_torch() and self.space.warm_torch()
            ok_time = self.time.enable_torch() and self.time.warm_torch()
            return bool(ok_space and ok_time)
        except Exception:
            return False

    def reset_coupled(self, preset, amplitude, noise, kappa, detune):
        """Reset the two-field x-y solver from the same preset as the single field."""
        self.space.reset(preset, amplitude, noise)
        psi1 = np.array(self.space.psi, copy=True)
        if self.coupled is None:
            _, k2 = grid(self.space.n, self.space.extent)
            self.coupled = CoupledNLSE(
                [Field(psi1, k2, 0.5, "fundamental"),
                 Field(np.zeros_like(psi1), k2, 0.25, "second_harmonic")],
                [SHGCoupling(0, 1, kappa=kappa, detune=detune)],
                dz=0.01,
            )
            if self.torch_ok:
                try:
                    if self.coupled.enable_torch():
                        self.coupled.warm_torch()
                except Exception:
                    pass
        else:
            sim = self.coupled
            sim.couplings[0].kappa = float(kappa)
            sim.couplings[0].detune = float(detune)
            sim.fields[0].psi = sim.ops.from_numpy(psi1)
            sim.fields[1].psi = sim.ops.zeros_like(sim.fields[0].psi)
            sim.z = 0.0
            sim.steps = 0
        self.coupled_mr0 = self.coupled.total((1.0, 2.0))
        self._coupled_fields = None
        self._coupled_metrics = None
        self.z_history = []
        self.eta_history = []

    def _record_eta(self, z, eta):
        if self.z_history and abs(z - self.z_history[-1]) < 1e-12:
            self.eta_history[-1] = float(eta)
        else:
            self.z_history.append(float(z))
            self.eta_history.append(float(eta))
        if len(self.z_history) > 800:
            self.z_history = self.z_history[::2]
            self.eta_history = self.eta_history[::2]

    def coupled_arrays(self):
        """CPU copy of both fields, for the NumPy fallback path only."""
        if self._coupled_fields is None and self.coupled is not None:
            self._coupled_fields = (self.coupled.to_numpy(0),
                                    self.coupled.to_numpy(1))
        return self._coupled_fields

    def set_coupled_params(self, kappa, detune):
        """Update the χ² coupling in place: no reset, the running fields continue."""
        if self.coupled is not None:
            self.coupled.couplings[0].kappa = float(kappa)
            self.coupled.couplings[0].detune = float(detune)

    def reset_sfg(self, amplitude1, amplitude2, kappa, detune):
        """Two Gaussian pumps A1/A2 at w1/w2, empty sum-frequency A3."""
        X, Y = self.space.X, self.space.Y
        psi1 = (float(amplitude1)
                * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 2.0 ** 2)))
        psi2 = (float(amplitude2)
                * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 1.8 ** 2)))
        psi1 = psi1.astype(np.complex128)
        psi2 = psi2.astype(np.complex128)
        if self.sfg_coupled is None:
            _, k2 = grid(self.space.n, self.space.extent)
            self.sfg_coupled = CoupledNLSE(
                [Field(psi1, k2, 0.5, "A1"),
                 Field(psi2, k2, 0.5, "A2"),
                 Field(np.zeros_like(psi1), k2, 0.25, "A3")],
                [SFGCoupling(0, 1, 2, kappa=kappa, detune=detune)],
                dz=0.01,
            )
            if self.torch_ok:
                try:
                    if self.sfg_coupled.enable_torch():
                        self.sfg_coupled.warm_torch()
                except Exception:
                    pass
        else:
            sim = self.sfg_coupled
            sim.couplings[0].kappa = float(kappa)
            sim.couplings[0].detune = float(detune)
            sim.fields[0].psi = sim.ops.from_numpy(psi1)
            sim.fields[1].psi = sim.ops.from_numpy(psi2)
            sim.fields[2].psi = sim.ops.zeros_like(sim.fields[0].psi)
            sim.z = 0.0
            sim.steps = 0
        self.sfg_p1_0 = float(self.sfg_coupled.power(0))
        self.sfg_q1_0 = self.sfg_coupled.total((1.0, 0.0, 1.0))
        self.sfg_q2_0 = self.sfg_coupled.total((0.0, 1.0, 1.0))
        self._sfg_fields = None
        self._sfg_metrics = None
        self.z_history = []
        self.eta_history = []

    def set_sfg_params(self, kappa, detune):
        if self.sfg_coupled is not None:
            self.sfg_coupled.couplings[0].kappa = float(kappa)
            self.sfg_coupled.couplings[0].detune = float(detune)

    def sfg_arrays(self):
        if self._sfg_fields is None and self.sfg_coupled is not None:
            self._sfg_fields = (self.sfg_coupled.to_numpy(0),
                                self.sfg_coupled.to_numpy(1),
                                self.sfg_coupled.to_numpy(2))
        return self._sfg_fields

    def sfg_metrics(self):
        if self.sfg_coupled is None or self._sfg_metrics is None:
            return None
        if self._sfg_metrics[-1] != self.sfg_coupled.z:
            return None
        return self._sfg_metrics

    def reset_dfg(self, amplitude_pump, amplitude_signal, kappa, detune):
        """Pump and signal Gaussian inputs, empty idler."""
        X, Y = self.space.X, self.space.Y
        psi_p = (float(amplitude_pump)
                 * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 2.0 ** 2)))
        psi_s = (float(amplitude_signal)
                 * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 1.8 ** 2)))
        psi_p = psi_p.astype(np.complex128)
        psi_s = psi_s.astype(np.complex128)
        if self.dfg_coupled is None:
            _, k2 = grid(self.space.n, self.space.extent)
            self.dfg_coupled = CoupledNLSE(
                [Field(psi_p, k2, 0.5, "pump"),
                 Field(psi_s, k2, 0.5, "signal"),
                 Field(np.zeros_like(psi_p), k2, 0.5, "idler")],
                [DFGCoupling(0, 1, 2, kappa=kappa, detune=detune)],
                dz=0.01,
            )
            if self.torch_ok:
                try:
                    if self.dfg_coupled.enable_torch():
                        self.dfg_coupled.warm_torch()
                except Exception:
                    pass
        else:
            sim = self.dfg_coupled
            sim.couplings[0].kappa = float(kappa)
            sim.couplings[0].detune = float(detune)
            sim.fields[0].psi = sim.ops.from_numpy(psi_p)
            sim.fields[1].psi = sim.ops.from_numpy(psi_s)
            sim.fields[2].psi = sim.ops.zeros_like(sim.fields[0].psi)
            sim.z = 0.0
            sim.steps = 0
        self.dfg_p0 = float(self.dfg_coupled.power(0))
        self.dfg_q_ps0 = self.dfg_coupled.total((1.0, 1.0, 0.0))
        self.dfg_q_pi0 = self.dfg_coupled.total((1.0, 0.0, 1.0))
        self.dfg_q_si0 = self.dfg_coupled.total((0.0, 1.0, -1.0))
        self._dfg_fields = None
        self._dfg_metrics = None
        self.z_history = []
        self.eta_history = []

    def set_dfg_params(self, kappa, detune):
        if self.dfg_coupled is not None:
            self.dfg_coupled.couplings[0].kappa = float(kappa)
            self.dfg_coupled.couplings[0].detune = float(detune)

    def dfg_arrays(self):
        if self._dfg_fields is None and self.dfg_coupled is not None:
            self._dfg_fields = (self.dfg_coupled.to_numpy(0),
                                self.dfg_coupled.to_numpy(1),
                                self.dfg_coupled.to_numpy(2))
        return self._dfg_fields

    def dfg_metrics(self):
        if self.dfg_coupled is None or self._dfg_metrics is None:
            return None
        if self._dfg_metrics[-1] != self.dfg_coupled.z:
            return None
        return self._dfg_metrics

    def reset_fwm(self, amplitude_pump, amplitude_signal, kappa, detune,
                  gamma_p=None, gamma_s=None, gamma_i=None,
                  saturation=None):
        """Degenerate FWM: pump/signal Gaussian inputs, empty idler."""
        X, Y = self.space.X, self.space.Y
        psi_p = (float(amplitude_pump)
                 * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 2.0 ** 2)))
        psi_s = (float(amplitude_signal)
                 * np.exp(-(X ** 2 + Y ** 2) / (2.0 * 1.8 ** 2)))
        psi_p = psi_p.astype(np.complex128)
        psi_s = psi_s.astype(np.complex128)
        if self.fwm_coupled is None:
            _, k2 = grid(self.space.n, self.space.extent)
            self.fwm_coupled = CoupledNLSE(
                [Field(psi_p, k2, 0.5, "pump"),
                 Field(psi_s, k2, 0.5, "signal"),
                 Field(np.zeros_like(psi_p), k2, 0.5, "idler")],
                [FWMCoupling(0, 1, 2, kappa=kappa, detune=detune,
                             gamma=kappa, gamma_p=gamma_p,
                             gamma_s=gamma_s, gamma_i=gamma_i,
                             saturation=saturation)],
                dz=0.01, max_abs=100.0,
            )
            if self.torch_ok:
                try:
                    if self.fwm_coupled.enable_torch():
                        self.fwm_coupled.warm_torch()
                except Exception:
                    pass
        else:
            sim = self.fwm_coupled
            sim.couplings[0].kappa = float(kappa)
            sim.couplings[0].detune = float(detune)
            sim.fields[0].psi = sim.ops.from_numpy(psi_p)
            sim.fields[1].psi = sim.ops.from_numpy(psi_s)
            sim.fields[2].psi = sim.ops.zeros_like(sim.fields[0].psi)
            sim.z = 0.0
            sim.steps = 0
            sim.dz = 0.01
            sim.max_abs = 100.0
            sim.diverged = False
            sim.couplings[0].gamma_p = float(
                kappa if gamma_p is None else gamma_p)
            sim.couplings[0].gamma_s = float(
                kappa if gamma_s is None else gamma_s)
            sim.couplings[0].gamma_i = float(
                kappa if gamma_i is None else gamma_i)
            sim.couplings[0].saturation = saturation
        self.fwm_p0 = float(self.fwm_coupled.power(0))
        self.fwm_q_p2s0 = self.fwm_coupled.total((1.0, 2.0, 0.0))
        self.fwm_q_si0 = self.fwm_coupled.total((0.0, 1.0, -1.0))
        self._fwm_fields = None
        self._fwm_metrics = None
        self.z_history = []
        self.eta_history = []

    def set_fwm_params(self, kappa, detune, gamma_p=None, gamma_s=None,
                       gamma_i=None, saturation=None):
        if self.fwm_coupled is not None:
            self.fwm_coupled.couplings[0].kappa = float(kappa)
            self.fwm_coupled.couplings[0].detune = float(detune)
            self.fwm_coupled.couplings[0].gamma = float(kappa)
            self.fwm_coupled.couplings[0].gamma_p = float(
                kappa if gamma_p is None else gamma_p)
            self.fwm_coupled.couplings[0].gamma_s = float(
                kappa if gamma_s is None else gamma_s)
            self.fwm_coupled.couplings[0].gamma_i = float(
                kappa if gamma_i is None else gamma_i)
            self.fwm_coupled.couplings[0].saturation = saturation

    def fwm_arrays(self):
        if self._fwm_fields is None and self.fwm_coupled is not None:
            self._fwm_fields = (self.fwm_coupled.to_numpy(0),
                                self.fwm_coupled.to_numpy(1),
                                self.fwm_coupled.to_numpy(2))
        return self._fwm_fields

    def fwm_metrics(self):
        if self.fwm_coupled is None or self._fwm_metrics is None:
            return None
        if self._fwm_metrics[-1] != self.fwm_coupled.z:
            return None
        return self._fwm_metrics

    def coupled_metrics(self):
        """(eta, MR drift, w1, w2, z) from the last rendered frame, if fresh."""
        if self.coupled is None or self._coupled_metrics is None:
            return None
        if self._coupled_metrics[-1] != self.coupled.z:
            return None
        return self._coupled_metrics

    def _r2_on(self, ref):
        sim = self.coupled or self.sfg_coupled or self.dfg_coupled or self.fwm_coupled
        torch = sim._torch
        key = (tuple(ref.shape), ref.device)
        if self._r2_torch is None or self._r2_key != key:
            self._r2_torch = torch.as_tensor(
                self.space.X ** 2 + self.space.Y ** 2,
                dtype=ref.real.dtype, device=ref.device,
            )
            self._r2_key = key
        return self._r2_torch

    def _reference_torch(self, field):
        sim = self.coupled or self.sfg_coupled or self.dfg_coupled or self.fwm_coupled
        torch = sim._torch
        sample = field[::4, ::4].flatten()
        k = max(1, min(sample.numel(), int(0.995 * (sample.numel() - 1)) + 1))
        return float(torch.kthvalue(sample, k).values)

    def _palette_image_torch(self, field, palette=PALETTE, reference=None):
        sim = self.coupled or self.sfg_coupled or self.dfg_coupled or self.fwm_coupled
        torch = sim._torch
        key = (field.device, palette)
        if self._coupled_lut is None or self._coupled_lut_key != key:
            self._coupled_lut = torch.as_tensor(
                palette_lut(palette, gamma=0.7), dtype=torch.uint8,
                device=field.device,
            )
            self._coupled_lut_key = key
        if reference is None:
            reference = self._reference_torch(field)
        if reference <= 0.0:
            reference = float(field.max())
        if reference <= 0.0:
            return np.full(tuple(field.shape) + (3,), (250, 248, 242),
                           dtype=np.uint8)
        ratio = torch.clamp(field / reference, min=1e-12, max=1.0)
        if self.log_view:
            db = 10.0 * torch.log10(ratio)
            norm = torch.clamp((db + 30.0) / 30.0, 0.0, 1.0)
        else:
            norm = torch.clamp(field / reference, 0.0, 1.0) ** 0.7
        index = torch.clamp(norm * 255.0, 0, 255).to(torch.long)
        return self._coupled_lut[index].cpu().numpy()

    def _phase_image_torch(self, field, intensity):
        sim = self.coupled or self.sfg_coupled or self.dfg_coupled or self.fwm_coupled
        torch = sim._torch
        key = field.device
        if self._phase_lut_torch is None or self._phase_lut_key != key:
            self._phase_lut_torch = torch.as_tensor(
                phase_lut(), dtype=torch.float32, device=field.device)
            self._phase_lut_key = key
        size = self._phase_lut_torch.shape[0]
        # Schrödinger visualize(): idx = int(phase/(2*pi)*lut) % lut
        index = ((torch.angle(field) / (2.0 * np.pi) * size)
                 .to(torch.long) % size)
        rgb = self._phase_lut_torch[index]
        mag = torch.sqrt(torch.clamp(intensity, min=0.0))
        mag = mag / torch.clamp(mag.max(), min=1e-12)
        # gate 作用在归一化振幅上：<0.5% 全遮，0.5–3.5% 渐显。
        gate = torch.clamp((mag - 0.005) / 0.030, 0.0, 1.0)
        scale = (mag * PHASE_GAIN * gate).unsqueeze(-1)
        return torch.clamp(rgb * scale, 0.0, 255.0).to(torch.uint8).cpu().numpy()

    def _render_coupled_torch(self, sim):
        torch = sim._torch
        psi1 = sim.fields[0].psi
        psi2 = sim.fields[1].psi
        i1 = psi1.abs() ** 2
        i2 = psi2.abs() ** 2
        p1 = float(i1.sum().item())
        p2 = float(i2.sum().item())
        total = p1 + 2.0 * p2
        eta = 2.0 * p2 / total if total > 0.0 else 0.0
        mr = abs(total - self.coupled_mr0) / self.coupled_mr0 \
            if self.coupled_mr0 > 0.0 else 0.0
        r2 = self._r2_on(psi1)
        w1 = float(torch.sqrt((i1 * r2).sum() / p1).item()) if p1 > 0.0 else 0.0
        w2 = float(torch.sqrt((i2 * r2).sum() / p2).item()) if p2 > 0.0 else 0.0
        self._coupled_metrics = (eta, mr, w1, w2, sim.z)
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = i1 + i2
        reference = self._reference_torch(total_field)
        if view.startswith("相位"):
            first = view.endswith("A₁")
            image = self._phase_image_torch(psi1 if first else psi2,
                                            i1 if first else i2)
        elif view == "基频":
            image = self._palette_image_torch(i1, PALETTE, reference)
        elif view == "倍频":
            image = self._palette_image_torch(i2, PALETTE, reference)
        else:
            image = self._palette_image_torch(total_field, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _reference_numpy(self, field):
        return float(np.percentile(field[::4, ::4], 99.5))

    def _palette_image_numpy(self, field, palette=PALETTE, reference=None):
        if reference is None:
            reference = self._reference_numpy(field)
        if reference <= 0.0:
            reference = float(field.max())
        if reference <= 0.0:
            return np.full(tuple(field.shape) + (3,), (250, 248, 242),
                           dtype=np.uint8)
        if self.log_view:
            db = 10.0 * np.log10(np.clip(field / reference, 1e-12, 1.0))
            norm = np.clip((db + 30.0) / 30.0, 0.0, 1.0)
        else:
            norm = np.clip(field / reference, 0.0, 1.0) ** 0.7
        index = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
        return palette_lut(palette, gamma=0.7)[index]

    def _render_coupled_numpy(self, sim):
        a1, a2 = sim.to_numpy(0), sim.to_numpy(1)
        self._coupled_fields = (a1, a2)
        i1 = np.abs(a1) ** 2
        i2 = np.abs(a2) ** 2
        p1 = float(i1.sum())
        p2 = float(i2.sum())
        total = p1 + 2.0 * p2
        eta = 2.0 * p2 / total if total > 0.0 else 0.0
        mr = abs(total - self.coupled_mr0) / self.coupled_mr0 \
            if self.coupled_mr0 > 0.0 else 0.0
        r2 = self.space.X ** 2 + self.space.Y ** 2
        w1 = float(np.sqrt(np.sum(i1 * r2) / p1)) if p1 > 0.0 else 0.0
        w2 = float(np.sqrt(np.sum(i2 * r2) / p2)) if p2 > 0.0 else 0.0
        self._coupled_metrics = (eta, mr, w1, w2, sim.z)
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = i1 + i2
        reference = self._reference_numpy(total_field)
        if view.startswith("相位"):
            field = a1 if view.endswith("A₁") else a2
            phase = np.angle(field)
            size = PHASE_LUT_SIZE
            index_map = ((phase / (2.0 * np.pi) * size)
                         .astype(np.int64) % size)
            rgb = phase_lut()[index_map].astype(np.float32)
            mag = np.abs(field)
            mag = mag / max(float(mag.max()), 1e-12)
            gate = np.clip((mag - 0.005) / 0.030, 0.0, 1.0)
            scale = (mag * PHASE_GAIN * gate)[..., None]
            self.set_array(np.ascontiguousarray(
                np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)))
            return
        if view == "基频":
            image = self._palette_image_numpy(i1, PALETTE, reference)
        elif view == "倍频":
            image = self._palette_image_numpy(i2, PALETTE, reference)
        else:
            image = self._palette_image_numpy(total_field, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_coupled(self):
        sim = self.coupled
        if sim is None:
            return
        if sim.backend == "torch":
            self._render_coupled_torch(sim)
        else:
            self._render_coupled_numpy(sim)

    def _render_sfg_torch(self, sim):
        torch = sim._torch
        psi1, psi2, psi3 = (sim.fields[0].psi, sim.fields[1].psi,
                            sim.fields[2].psi)
        i1, i2, i3 = psi1.abs() ** 2, psi2.abs() ** 2, psi3.abs() ** 2
        p1 = float(i1.sum().item())
        p2 = float(i2.sum().item())
        p3 = float(i3.sum().item())
        eta = p3 / self.sfg_p1_0 if self.sfg_p1_0 > 0.0 else 0.0
        q1 = p1 + p3
        q2 = p2 + p3
        mr = max(
            abs(q1 - self.sfg_q1_0) / self.sfg_q1_0 if self.sfg_q1_0 > 0 else 0.0,
            abs(q2 - self.sfg_q2_0) / self.sfg_q2_0 if self.sfg_q2_0 > 0 else 0.0,
        )
        r2 = self._r2_on(psi1)
        w1 = float(torch.sqrt((i1 * r2).sum() / p1).item()) if p1 > 0 else 0.0
        w2 = float(torch.sqrt((i2 * r2).sum() / p2).item()) if p2 > 0 else 0.0
        w3 = float(torch.sqrt((i3 * r2).sum() / p3).item()) if p3 > 0 else 0.0
        self._sfg_metrics = (eta, mr, w1, w2, w3, sim.z)
        self._sfg_fields = None
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = i1 + i2 + i3
        reference = self._reference_torch(total_field)
        if view.startswith("相位"):
            if view.endswith("A₃"):
                field, intensity = psi3, i3
            elif view.endswith("A₂"):
                field, intensity = psi2, i2
            else:
                field, intensity = psi1, i1
            image = self._phase_image_torch(field, intensity)
        elif view == "A₂ 强度":
            image = self._palette_image_torch(i2, PALETTE, reference)
        elif view == "A₃ 强度":
            image = self._palette_image_torch(i3, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_torch(total_field, PALETTE, reference)
        else:
            image = self._palette_image_torch(i1, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_sfg_numpy(self, sim):
        a1, a2, a3 = sim.to_numpy(0), sim.to_numpy(1), sim.to_numpy(2)
        self._sfg_fields = (a1, a2, a3)
        i1, i2, i3 = np.abs(a1) ** 2, np.abs(a2) ** 2, np.abs(a3) ** 2
        p1 = float(i1.sum())
        p2 = float(i2.sum())
        p3 = float(i3.sum())
        eta = p3 / self.sfg_p1_0 if self.sfg_p1_0 > 0.0 else 0.0
        q1 = p1 + p3
        q2 = p2 + p3
        mr = max(
            abs(q1 - self.sfg_q1_0) / self.sfg_q1_0 if self.sfg_q1_0 > 0 else 0.0,
            abs(q2 - self.sfg_q2_0) / self.sfg_q2_0 if self.sfg_q2_0 > 0 else 0.0,
        )
        r2 = self.space.X ** 2 + self.space.Y ** 2
        w1 = float(np.sqrt(np.sum(i1 * r2) / p1)) if p1 > 0 else 0.0
        w2 = float(np.sqrt(np.sum(i2 * r2) / p2)) if p2 > 0 else 0.0
        w3 = float(np.sqrt(np.sum(i3 * r2) / p3)) if p3 > 0 else 0.0
        self._sfg_metrics = (eta, mr, w1, w2, w3, sim.z)
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = i1 + i2 + i3
        reference = self._reference_numpy(total_field)
        if view.startswith("相位"):
            if view.endswith("A₃"):
                field, intensity = a3, i3
            elif view.endswith("A₂"):
                field, intensity = a2, i2
            else:
                field, intensity = a1, i1
            phase = np.angle(field)
            size = PHASE_LUT_SIZE
            index_map = ((phase / (2.0 * np.pi) * size).astype(np.int64) % size)
            rgb = phase_lut()[index_map].astype(np.float32)
            mag = np.abs(field)
            mag = mag / max(float(mag.max()), 1e-12)
            gate = np.clip((mag - 0.005) / 0.030, 0.0, 1.0)
            scale = (mag * PHASE_GAIN * gate)[..., None]
            image = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
        elif view == "A₂ 强度":
            image = self._palette_image_numpy(i2, PALETTE, reference)
        elif view == "A₃ 强度":
            image = self._palette_image_numpy(i3, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_numpy(total_field, PALETTE, reference)
        else:
            image = self._palette_image_numpy(i1, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_sfg(self):
        sim = self.sfg_coupled
        if sim is None:
            return
        if sim.backend == "torch":
            self._render_sfg_torch(sim)
        else:
            self._render_sfg_numpy(sim)

    def _render_dfg_torch(self, sim):
        torch = sim._torch
        pp, ps, pi = (sim.fields[0].psi, sim.fields[1].psi,
                      sim.fields[2].psi)
        ip, isig, iid = pp.abs() ** 2, ps.abs() ** 2, pi.abs() ** 2
        p_p = float(ip.sum().item())
        p_s = float(isig.sum().item())
        p_i = float(iid.sum().item())
        eta = p_i / self.dfg_p0 if self.dfg_p0 > 0.0 else 0.0
        q_ps, q_pi, q_si = p_p + p_s, p_p + p_i, p_s - p_i
        mr = max(
            abs(q_ps - self.dfg_q_ps0) / abs(self.dfg_q_ps0)
            if self.dfg_q_ps0 else 0.0,
            abs(q_pi - self.dfg_q_pi0) / abs(self.dfg_q_pi0)
            if self.dfg_q_pi0 else 0.0,
            abs(q_si - self.dfg_q_si0) / abs(self.dfg_q_si0)
            if self.dfg_q_si0 else 0.0,
        )
        r2 = self._r2_on(pp)
        w_p = float(torch.sqrt((ip * r2).sum() / p_p).item()) if p_p > 0 else 0.0
        w_s = float(torch.sqrt((isig * r2).sum() / p_s).item()) if p_s > 0 else 0.0
        w_i = float(torch.sqrt((iid * r2).sum() / p_i).item()) if p_i > 0 else 0.0
        self._dfg_metrics = (eta, mr, w_p, w_s, w_i, sim.z)
        self._dfg_fields = None
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = ip + isig + iid
        reference = self._reference_torch(total_field)
        if view.startswith("相位"):
            if view.endswith("泵浦"):
                field, intensity = pp, ip
            elif view.endswith("信号"):
                field, intensity = ps, isig
            else:
                field, intensity = pi, iid
            image = self._phase_image_torch(field, intensity)
        elif view == "信号":
            image = self._palette_image_torch(isig, PALETTE, reference)
        elif view == "闲频":
            image = self._palette_image_torch(iid, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_torch(total_field, PALETTE, reference)
        else:
            image = self._palette_image_torch(ip, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_dfg_numpy(self, sim):
        ap, a_s, a_i = sim.to_numpy(0), sim.to_numpy(1), sim.to_numpy(2)
        self._dfg_fields = (ap, a_s, a_i)
        ip, isig, iid = np.abs(ap) ** 2, np.abs(a_s) ** 2, np.abs(a_i) ** 2
        p_p = float(ip.sum())
        p_s = float(isig.sum())
        p_i = float(iid.sum())
        eta = p_i / self.dfg_p0 if self.dfg_p0 > 0.0 else 0.0
        q_ps, q_pi, q_si = p_p + p_s, p_p + p_i, p_s - p_i
        mr = max(
            abs(q_ps - self.dfg_q_ps0) / abs(self.dfg_q_ps0)
            if self.dfg_q_ps0 else 0.0,
            abs(q_pi - self.dfg_q_pi0) / abs(self.dfg_q_pi0)
            if self.dfg_q_pi0 else 0.0,
            abs(q_si - self.dfg_q_si0) / abs(self.dfg_q_si0)
            if self.dfg_q_si0 else 0.0,
        )
        r2 = self.space.X ** 2 + self.space.Y ** 2
        w_p = float(np.sqrt(np.sum(ip * r2) / p_p)) if p_p > 0 else 0.0
        w_s = float(np.sqrt(np.sum(isig * r2) / p_s)) if p_s > 0 else 0.0
        w_i = float(np.sqrt(np.sum(iid * r2) / p_i)) if p_i > 0 else 0.0
        self._dfg_metrics = (eta, mr, w_p, w_s, w_i, sim.z)
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = ip + isig + iid
        reference = self._reference_numpy(total_field)
        if view.startswith("相位"):
            if view.endswith("泵浦"):
                field, intensity = ap, ip
            elif view.endswith("信号"):
                field, intensity = a_s, isig
            else:
                field, intensity = a_i, iid
            phase = np.angle(field)
            size = PHASE_LUT_SIZE
            index_map = ((phase / (2.0 * np.pi) * size).astype(np.int64) % size)
            rgb = phase_lut()[index_map].astype(np.float32)
            mag = np.abs(field)
            mag = mag / max(float(mag.max()), 1e-12)
            gate = np.clip((mag - 0.005) / 0.030, 0.0, 1.0)
            scale = (mag * PHASE_GAIN * gate)[..., None]
            image = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
        elif view == "信号":
            image = self._palette_image_numpy(isig, PALETTE, reference)
        elif view == "闲频":
            image = self._palette_image_numpy(iid, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_numpy(total_field, PALETTE, reference)
        else:
            image = self._palette_image_numpy(ip, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_dfg(self):
        sim = self.dfg_coupled
        if sim is None:
            return
        if sim.backend == "torch":
            self._render_dfg_torch(sim)
        else:
            self._render_dfg_numpy(sim)

    def _render_fwm_torch(self, sim):
        torch = sim._torch
        pp, ps, pi = (sim.fields[0].psi, sim.fields[1].psi,
                      sim.fields[2].psi)
        ip, isig, iid = pp.abs() ** 2, ps.abs() ** 2, pi.abs() ** 2
        p_p = float(ip.sum().item())
        p_s = float(isig.sum().item())
        p_i = float(iid.sum().item())
        eta = p_i / self.fwm_p0 if self.fwm_p0 > 0.0 else 0.0
        q_p2s, q_si = p_p + 2.0 * p_s, p_s - p_i
        mr = max(
            abs(q_p2s - self.fwm_q_p2s0) / abs(self.fwm_q_p2s0)
            if self.fwm_q_p2s0 else 0.0,
            abs(q_si - self.fwm_q_si0) / abs(self.fwm_q_si0)
            if self.fwm_q_si0 else 0.0,
        )
        r2 = self._r2_on(pp)
        w_p = float(torch.sqrt((ip * r2).sum() / p_p).item()) if p_p > 0 else 0.0
        w_s = float(torch.sqrt((isig * r2).sum() / p_s).item()) if p_s > 0 else 0.0
        w_i = float(torch.sqrt((iid * r2).sum() / p_i).item()) if p_i > 0 else 0.0
        self._fwm_metrics = (eta, mr, w_p, w_s, w_i, sim.z)
        self._fwm_fields = None
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = ip + isig + iid
        reference = self._reference_torch(total_field)
        if view.startswith("相位"):
            if view.endswith("泵浦"):
                field, intensity = pp, ip
            elif view.endswith("信号"):
                field, intensity = ps, isig
            else:
                field, intensity = pi, iid
            image = self._phase_image_torch(field, intensity)
        elif view == "信号":
            image = self._palette_image_torch(isig, PALETTE, reference)
        elif view == "闲频":
            image = self._palette_image_torch(iid, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_torch(total_field, PALETTE, reference)
        else:
            image = self._palette_image_torch(ip, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_fwm_numpy(self, sim):
        ap, a_s, a_i = sim.to_numpy(0), sim.to_numpy(1), sim.to_numpy(2)
        self._fwm_fields = (ap, a_s, a_i)
        ip, isig, iid = np.abs(ap) ** 2, np.abs(a_s) ** 2, np.abs(a_i) ** 2
        p_p = float(ip.sum())
        p_s = float(isig.sum())
        p_i = float(iid.sum())
        eta = p_i / self.fwm_p0 if self.fwm_p0 > 0.0 else 0.0
        q_p2s, q_si = p_p + 2.0 * p_s, p_s - p_i
        mr = max(
            abs(q_p2s - self.fwm_q_p2s0) / abs(self.fwm_q_p2s0)
            if self.fwm_q_p2s0 else 0.0,
            abs(q_si - self.fwm_q_si0) / abs(self.fwm_q_si0)
            if self.fwm_q_si0 else 0.0,
        )
        r2 = self.space.X ** 2 + self.space.Y ** 2
        w_p = float(np.sqrt(np.sum(ip * r2) / p_p)) if p_p > 0 else 0.0
        w_s = float(np.sqrt(np.sum(isig * r2) / p_s)) if p_s > 0 else 0.0
        w_i = float(np.sqrt(np.sum(iid * r2) / p_i)) if p_i > 0 else 0.0
        self._fwm_metrics = (eta, mr, w_p, w_s, w_i, sim.z)
        self._record_eta(sim.z, eta)
        view = self.space_view
        total_field = ip + isig + iid
        reference = self._reference_numpy(total_field)
        if view.startswith("相位"):
            if view.endswith("泵浦"):
                field, intensity = ap, ip
            elif view.endswith("信号"):
                field, intensity = a_s, isig
            else:
                field, intensity = a_i, iid
            phase = np.angle(field)
            size = PHASE_LUT_SIZE
            index_map = ((phase / (2.0 * np.pi) * size).astype(np.int64) % size)
            rgb = phase_lut()[index_map].astype(np.float32)
            mag = np.abs(field)
            mag = mag / max(float(mag.max()), 1e-12)
            gate = np.clip((mag - 0.005) / 0.030, 0.0, 1.0)
            scale = (mag * PHASE_GAIN * gate)[..., None]
            image = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
        elif view == "信号":
            image = self._palette_image_numpy(isig, PALETTE, reference)
        elif view == "闲频":
            image = self._palette_image_numpy(iid, PALETTE, reference)
        elif view == "总强度":
            image = self._palette_image_numpy(total_field, PALETTE, reference)
        else:
            image = self._palette_image_numpy(ip, PALETTE, reference)
        self.set_array(np.ascontiguousarray(image))

    def _render_fwm(self):
        sim = self.fwm_coupled
        if sim is None:
            return
        if sim.backend == "torch":
            self._render_fwm_torch(sim)
        else:
            self._render_fwm_numpy(sim)

    def render_frame(self):
        if self.mode == "时间孤子":
            self.set_array(self.time.render_waterfall())
        elif self.mode == "调频":
            if self.process == "孪生光束":
                field_s, field_i, field_d = TwinBeamField(
                    gain=self.quantum_gain, seed=7
                ).place()
                lut = palette_lut(PALETTE, gamma=0.85)
                # 三条带共用“信号带”的 99 分位标尺。若各带各自归一化，
                # 差值的幅度差会被抵消，三条带看起来一模一样（原来那个 bug）。
                reference = float(np.percentile(np.abs(field_s), 99.0)) or 1.0
                bands = []
                for band in (field_s, field_i, field_d):
                    index = (np.clip(np.abs(band) / reference, 0.0, 1.0) * 255)
                    image = lut[index.astype(np.uint8)]
                    bands.append(image)
                    bands.append(np.full((3, image.shape[1], 3), 255, dtype=np.uint8))
                self.set_array(np.ascontiguousarray(np.vstack(bands[:-1])))
                return
            if self.process == "级联 χ²":
                # 二维光场：基频的相位随 x、z 累积（级联克尔透镜）
                beam = self.beam
                beam.length = self.window.length_slider.value() / 100.0
                beam.dz = beam.length / beam.steps
                beam.kappa = self.window.crystal_kappa_slider.value() / 100.0
                beam.detune = 40.0
                beam.reset()
                beam.step(beam.steps)
                field = np.abs(beam.phase_map())
                reference = float(field.max()) or 1.0
                norm = np.clip(field / reference, 0.0, 1.0)
                self.set_array(np.ascontiguousarray(
                    palette_lut(PALETTE, gamma=1.0)[(norm * 255).astype(np.uint8)]
                ))
                return
            if self.process == "脉冲倍频":
                field = self.pulse.map().T
                reference = float(field.max()) or 1.0
                norm = np.clip(field / reference, 0.0, 1.0) ** 0.7
                self.set_array(palette_lut(PALETTE, gamma=0.8)[(norm * 255).astype(np.uint8)])
                return
            model = self.doubling if self.process == "倍频" else self.sfg
            self.set_array(np.ascontiguousarray(np.flipud(model.render())))
        elif self.space_process.startswith("四波"):
            self._render_fwm()
        elif self.space_process.startswith("三场差频"):
            self._render_dfg()
        elif self.space_process.startswith("三场"):
            self._render_sfg()
        elif self.space_process.startswith("双场"):
            self._render_coupled()
        elif self.space_view == "动量谱":
            self.set_array(self.space.render_spectrum(floor_db=35.0))
        else:
            self.set_array(self.space.render(PALETTE, log=self.log_view))

    def axis_labels(self):
        """画布上的轴标注：横轴名在右下，纵轴名在左上。"""
        if self.mode == "空间孤子":
            return "x →", "y ↑"
        if self.mode == "时间孤子":
            return "t（延迟）→", "z ↑"
        if self.process == "孪生光束":
            return "采样 →", "信号 / 闲频 / 差值 ↓"
        if self.process == "级联 χ²":
            return "x →", "z ↑（相位）"
        if self.process == "脉冲倍频":
            return "z →", "t ↓"
        return "z →", "Δk ↑"

    def paintEvent(self, event):
        super().paintEvent(event)
        horizontal, vertical = self.axis_labels()
        painter = QPainter(self)
        font = painter.font()
        font.setPointSizeF(8.0)
        painter.setFont(font)
        phase_view = (self.mode == "空间孤子"
                      and (self.space_process.startswith("双场")
                           or self.space_process.startswith("三场")
                           or self.space_process.startswith("四波"))
                      and self.space_view.startswith("相位"))
        painter.setPen(QColor(215, 215, 215) if phase_view else QColor(120, 120, 120))
        rect = self.rect()
        painter.drawText(rect.adjusted(0, 0, -10, -6), Qt.AlignRight | Qt.AlignBottom,
                         horizontal)
        painter.drawText(rect.adjusted(10, 6, 0, 0), Qt.AlignLeft | Qt.AlignTop,
                         vertical)
        painter.end()

    def world_point(self, pos):
        mapped = self.map_pos(pos)
        if mapped is None:
            return None
        u, v = mapped
        half = self.space.extent / 2.0
        return (u - 0.5) * 2.0 * half, (v - 0.5) * 2.0 * half

    def mousePressEvent(self, event):
        if self.mode == "空间孤子" and event.button() == Qt.LeftButton:
            point = self.world_point(event.position())
            if point is not None:
                x, y = point
                if self.space_process.startswith("双场") and self.coupled is not None:
                    envelope = self.window.amplitude() * np.exp(
                        -((self.space.X - x) ** 2 + (self.space.Y - y) ** 2)
                        / (2.0 * 1.6 ** 2)
                    )
                    self.coupled.add_seed(0, envelope)
                elif (self.space_process.startswith("三场和频")
                      and self.sfg_coupled is not None):
                    envelope = self.window.amplitude() * np.exp(
                        -((self.space.X - x) ** 2 + (self.space.Y - y) ** 2)
                        / (2.0 * 1.6 ** 2)
                    )
                    self.sfg_coupled.add_seed(0, envelope)
                    self.sfg_coupled.add_seed(1, 0.6 * envelope)
                elif (self.space_process.startswith("三场差频")
                      and self.dfg_coupled is not None):
                    envelope = self.window.amplitude() * np.exp(
                        -((self.space.X - x) ** 2 + (self.space.Y - y) ** 2)
                        / (2.0 * 1.6 ** 2)
                    )
                    self.dfg_coupled.add_seed(0, envelope)
                    self.dfg_coupled.add_seed(1, 0.25 * envelope)
                elif (self.space_process.startswith("四波")
                      and self.fwm_coupled is not None):
                    envelope = self.window.amplitude() * np.exp(
                        -((self.space.X - x) ** 2 + (self.space.Y - y) ** 2)
                        / (2.0 * 1.6 ** 2)
                    )
                    self.fwm_coupled.add_seed(0, envelope)
                    self.fwm_coupled.add_seed(1, 0.25 * envelope)
                else:
                    self.space.add_seed(x, y, self.window.amplitude())
                self.render_frame()
        super().mousePressEvent(event)


class MainWindow(LabWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("非线性光学 · 空间孤子 / 时间孤子 / 倍频")
        self.setStyleSheet("")
        self.canvas = OpticsCanvas(self)
        self.mode = MODES[0]
        self.paused = False
        self._slider_drag = False
        self._pending_reset = None
        self._frames = 0
        self._fps_clock = time.perf_counter()
        self._steps_before_fwm = None
        self.init_ui()
        self.setMinimumSize(1000, 720)
        self.resize(1000, 720)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.reset()
        self.timer.start()
        self.setFocusPolicy(Qt.StrongFocus)

    # ---------- 界面 ----------
    def init_ui(self):
        central = QWidget()
        palette = central.palette()
        palette.setColor(QPalette.Window, QColor(255, 255, 255))
        palette.setColor(QPalette.Base, QColor(255, 255, 255))
        central.setPalette(palette)
        central.setAutoFillBackground(True)
        self.setPalette(palette)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        panel = QWidget()
        panel.setFixedWidth(330)
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.currentTextChanged.connect(self.on_mode)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.build_space_page())
        self.stack.addWidget(self.build_time_page())
        self.stack.addWidget(self.build_doubling_page())
        self.stack.setMinimumWidth(300)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.stack)
        column.addWidget(scroll, 1)

        # 默认 Sans Serif 在部分 Windows 上会整段丢掉 ∂/ψ；Segoe UI Symbol 有完整数学字形。
        math_font = QFont("Segoe UI Symbol")
        math_font.setPointSizeF(10.0)
        for label in (self.space_label, self.time_label, self.double_label):
            label.setFont(math_font)

        self.pause_button = QPushButton("暂停", self)
        self.pause_button.clicked.connect(self.toggle_pause)
        reset_button = QPushButton("重置", self)
        reset_button.clicked.connect(self.reset)
        save_button = QPushButton("保存", self)
        save_button.clicked.connect(self.save)
        self.header_buttons = (self.pause_button, reset_button, save_button)

        root.addWidget(panel)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)
        header_widget = QWidget()
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 8, 0)
        header.addWidget(self.mode_combo)
        for button in self.header_buttons:
            header.addWidget(button)
        header.addStretch(1)
        right.addWidget(header_widget)
        right.addWidget(self.canvas)
        right.addStretch(1)
        root.addLayout(right, 1)
        self.setCentralWidget(central)
        # 面板此时才挂到窗口下，findChildren 才能拿到全部 QSlider。
        for slider in self.findChildren(QSlider):
            slider.installEventFilter(self)
        # 统一标签列宽，滑杆不再左一截右一截。
        for slider in self.findChildren(LabeledSlider):
            slider.label.setFixedWidth(96)

        self.readout_label = QLabel("")
        self.fps_label = QLabel("")
        self.backend_label = QLabel("")
        if not self.canvas.torch_ok:
            self.backend_label.setText("CPU 384²")
            self.backend_label.setToolTip(
                "没有 CUDA/torch：单场回退到 384² NumPy，帧率会明显低于 640² GPU。"
            )
            self.statusBar().addPermanentWidget(self.backend_label)
        self.statusBar().addPermanentWidget(self.readout_label)
        self.statusBar().addPermanentWidget(self.fps_label)
        self.statusBar().showMessage(TIPS[self.mode])

    def eventFilter(self, obj, event):
        """Any slider drag freezes the simulation until the mouse is released."""
        if isinstance(obj, QSlider):
            if event.type() == QEvent.MouseButtonPress:
                self._slider_drag = True
            elif event.type() == QEvent.MouseButtonRelease:
                self._slider_drag = False
                pending = self._pending_reset
                self._pending_reset = None
                if pending == "space":
                    self.reset_space()
                elif pending == "time":
                    self.reset_time()
        return super().eventFilter(obj, event)

    def build_space_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)

        self.space_process_combo = QComboBox()
        self.space_process_combo.addItems(SPACE_PROCESSES)
        self.space_process_combo.currentTextChanged.connect(self.on_space_process)
        self.space_process_combo.setToolTip(
            "单场：Kerr/饱和自聚焦；双场：SHG；三场：SFG/DFG。"
        )
        process_row = QHBoxLayout()
        process_row.setSpacing(6)
        process_row.addWidget(QLabel("空间过程"))
        process_row.addWidget(self.space_process_combo, 1)
        column.addLayout(process_row)

        equation_box = QGroupBox("方程")
        equation_layout = QVBoxLayout(equation_box)
        self.space_label = QLabel(SPACE_HTML)
        self.space_label.setTextFormat(Qt.RichText)
        self.space_label.setWordWrap(True)
        self.space_label.setToolTip(TIPS["空间孤子"])
        equation_layout.addWidget(self.space_label)
        column.addWidget(equation_box)

        init_box = QGroupBox("初始条件")
        init_layout = QVBoxLayout(init_box)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(PRESETS)
        self.preset_combo.setCurrentText("涡旋")
        self.preset_combo.currentTextChanged.connect(lambda _: self.reset_space())
        init_layout.addWidget(self.preset_combo)
        self.amp_slider = LabeledSlider(
            "振幅", 20, 120, 85, formatter=lambda v: "%.2f" % (v / 100.0)
        )
        self.amp_slider.valueChanged.connect(self.on_initial_param_changed)
        init_layout.addWidget(self.amp_slider)
        self.noise_slider = LabeledSlider(
            "噪声", 0, 100, 40, formatter=lambda v: "%.3f" % (v / 1000.0)
        )
        self.noise_slider.valueChanged.connect(self.on_initial_param_changed)
        init_layout.addWidget(self.noise_slider)
        column.addWidget(init_box)

        run_box = QGroupBox("演化")
        run_layout = QVBoxLayout(run_box)
        self.steps_slider = LabeledSlider("每帧步数", 1, 24, 3)
        run_layout.addWidget(self.steps_slider)
        self.log_check = QCheckBox("对数强度（−30 dB）")
        self.log_check.setChecked(False)
        self.log_check.setToolTip("线性档只看主瓣；对数档把 30 dB 内的辐射环压进色阶。")
        self.log_check.toggled.connect(self.on_log)
        run_layout.addWidget(self.log_check)
        selects = QHBoxLayout()
        selects.setSpacing(6)
        self.view_combo = QComboBox()
        self.view_combo.addItems(("场", "动量谱"))
        self.view_combo.currentTextChanged.connect(self.on_view)
        self.view_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.view_combo.setToolTip("动量谱是场的二维 FFT（dB），显示被选中的波矢。")
        selects.addWidget(self.view_combo, 1)
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODELS)
        self.model_combo.currentTextChanged.connect(self.on_model)
        self.model_combo.setToolTip(
            "饱和：1/(1+I/Iₛ)；纯 Kerr：F=I；立方-五次：F=I(1−κI)，"
            "κI>1 后转自散焦；双光子吸收：dI/dt = −βI²；"
            "饱和吸收：α = α₀/(1+I/Iₛ)，越亮越透明。"
        )
        selects.addWidget(self.model_combo, 1)
        run_layout.addLayout(selects)
        self.model_kappa_slider = LabeledSlider(
            "κ", 1, 80, 20, formatter=lambda v: "%.3f" % (v / 1000.0)
        )
        self.model_kappa_slider.valueChanged.connect(self.on_model_kappa)
        self.model_kappa_slider.setVisible(False)
        run_layout.addWidget(self.model_kappa_slider)
        self.phase_strip = PhaseStrip()
        self.phase_strip.setVisible(False)
        run_layout.addWidget(self.phase_strip)
        column.addWidget(run_box)

        self.coupled_box = QGroupBox("双场耦合")
        coupled_layout = QVBoxLayout(self.coupled_box)
        self.sfg_amp2_slider = LabeledSlider(
            "A₂ 振幅", 30, 120, 60, formatter=lambda v: "%.2f" % (v / 100.0))
        self.sfg_amp2_slider.valueChanged.connect(self.on_initial_param_changed)
        self.sfg_amp2_slider.setVisible(False)
        coupled_layout.addWidget(self.sfg_amp2_slider)
        self.dfg_signal_slider = LabeledSlider(
            "信号振幅", 2, 600, 200, formatter=lambda v: "%.3f" % (v / 1000.0))
        self.dfg_signal_slider.valueChanged.connect(self.on_initial_param_changed)
        self.dfg_signal_slider.setVisible(False)
        coupled_layout.addWidget(self.dfg_signal_slider)
        self.sfg_diffraction_note = QLabel(
            "D₁ = 0.50   D₂ = 0.50   D₃ = 0.25")
        self.sfg_diffraction_note.setVisible(False)
        coupled_layout.addWidget(self.sfg_diffraction_note)
        self.fwm_gamma_p_slider = LabeledSlider(
            "γₚ/κ", 20, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0))
        self.fwm_gamma_s_slider = LabeledSlider(
            "γₛ/κ", 20, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0))
        self.fwm_gamma_i_slider = LabeledSlider(
            "γᵢ/κ", 20, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0))
        for slider in (self.fwm_gamma_p_slider, self.fwm_gamma_s_slider,
                       self.fwm_gamma_i_slider):
            slider.valueChanged.connect(self.on_fwm_gammas)
            slider.setVisible(False)
            coupled_layout.addWidget(slider)
        self.fwm_saturation_slider = LabeledSlider(
            "饱和 Iₛ (0=纯χ³)", 0, 200, 0,
            formatter=lambda v: "%.1f" % (v / 10.0))
        self.fwm_saturation_slider.valueChanged.connect(self.on_fwm_saturation)
        self.fwm_saturation_slider.setToolTip(
            "只饱和 SPM/XPM 相位项；FWM 耦合 κ 不变。0 = 纯 χ³。"
        )
        self.fwm_saturation_slider.setVisible(False)
        coupled_layout.addWidget(self.fwm_saturation_slider)
        self.delta_k_slider = LabeledSlider(
            "相位失配 Δk", -200, 200, 0, formatter=lambda v: "%+.1f" % (v / 10.0)
        )
        self.delta_k_slider.valueChanged.connect(self.on_coupled_params)
        self.delta_k_slider.slider.sliderPressed.connect(self.begin_coupled_drag)
        self.delta_k_slider.slider.sliderReleased.connect(self.end_coupled_drag)
        coupled_layout.addWidget(self.delta_k_slider)
        self.coupling_kappa_slider = LabeledSlider(
            "χ² 耦合 κ", 20, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0)
        )
        self.coupling_kappa_slider.valueChanged.connect(self.on_coupled_params)
        self.coupling_kappa_slider.slider.sliderPressed.connect(
            self.begin_coupled_drag)
        self.coupling_kappa_slider.slider.sliderReleased.connect(
            self.end_coupled_drag)
        coupled_layout.addWidget(self.coupling_kappa_slider)
        self.eta_plot = EtaPlot()
        coupled_layout.addWidget(self.eta_plot)
        self.coupled_box.setVisible(False)
        column.addWidget(self.coupled_box)

        self.lattice_box = QGroupBox("光学晶格")
        lattice_layout = QVBoxLayout(self.lattice_box)
        self.lattice_check = QCheckBox("启用晶格")
        self.lattice_check.setToolTip(
            "V = −V₀[cos²(πx/a)+cos²(πy/a)]：负势阱把光拉向格点。"
        )
        self.lattice_check.toggled.connect(self.on_lattice)
        lattice_layout.addWidget(self.lattice_check)
        self.lattice_depth_slider = LabeledSlider(
            "晶格深度 V₀", 0, 200, 80, formatter=lambda v: "%.2f" % (v / 100.0))
        self.lattice_depth_slider.valueChanged.connect(self.on_lattice)
        self.lattice_depth_slider.setEnabled(False)
        lattice_layout.addWidget(self.lattice_depth_slider)
        self.lattice_period_slider = LabeledSlider(
            "晶格周期 a", 20, 80, 40, formatter=lambda v: "%.1f" % (v / 10.0))
        self.lattice_period_slider.valueChanged.connect(self.on_lattice)
        self.lattice_period_slider.setEnabled(False)
        lattice_layout.addWidget(self.lattice_period_slider)
        column.addWidget(self.lattice_box)

        self.micro_box = QGroupBox("微观响应")
        micro_box = self.micro_box
        micro_layout = QVBoxLayout(micro_box)
        self.response_tabs = QTabWidget()
        self.response_plot = ResponsePlot()
        self.oscillator_plot = OscillatorPlot()
        self.response_tabs.addTab(self.response_plot, "两能级布居")
        self.response_tabs.addTab(self.oscillator_plot, "振子 P(E)")
        micro_layout.addWidget(self.response_tabs)
        column.addWidget(micro_box)
        for box in (equation_box, init_box, run_box, self.coupled_box,
                    self.lattice_box, self.micro_box):
            box.layout().setContentsMargins(8, 6, 8, 6)
            box.layout().setSpacing(4)
        column.addStretch(1)
        return page

    def build_time_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)

        equation_box = QGroupBox("方程")
        equation_layout = QVBoxLayout(equation_box)
        self.time_label = QLabel(TIME_HTML)
        self.time_label.setTextFormat(Qt.RichText)
        self.time_label.setWordWrap(True)
        self.time_label.setToolTip(TIPS["时间孤子"])
        equation_layout.addWidget(self.time_label)
        column.addWidget(equation_box)

        pulse_box = QGroupBox("输入脉冲")
        pulse_layout = QVBoxLayout(pulse_box)
        self.order_slider = LabeledSlider(
            "阶数 N", 40, 340, 200, formatter=lambda v: "%.1f" % (v / 100.0)
        )
        self.order_slider.valueChanged.connect(self.on_time_param_changed)
        pulse_layout.addWidget(self.order_slider)
        self.width_slider = LabeledSlider(
            "脉宽 T₀", 60, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0)
        )
        self.width_slider.valueChanged.connect(self.on_time_param_changed)
        pulse_layout.addWidget(self.width_slider)
        column.addWidget(pulse_box)

        run_box = QGroupBox("演化")
        run_layout = QVBoxLayout(run_box)
        self.time_steps_slider = LabeledSlider("每帧步数", 1, 8, 2)
        run_layout.addWidget(self.time_steps_slider)
        self.raman_slider = LabeledSlider(
            "拉曼 f_R", 0, 300, 0, formatter=lambda v: "%.3f" % (v / 1000.0))
        self.raman_slider.setToolTip(
            "拉曼延迟响应所占比例 f_R；脉冲前沿把能量交给后沿，频谱红移。"
        )
        self.raman_slider.valueChanged.connect(self.on_raman)
        run_layout.addWidget(self.raman_slider)
        self.self_steepening_slider = LabeledSlider(
            "自陡峭 s", 0, 50, 0, formatter=lambda v: "%.3f" % (v / 1000.0))
        self.self_steepening_slider.setToolTip(
            "自陡峭项 −γs ∂ₜ(|A|²A)，让脉冲前后沿产生不同的非线性相移。"
        )
        self.self_steepening_slider.valueChanged.connect(self.on_self_steepening)
        run_layout.addWidget(self.self_steepening_slider)
        column.addWidget(run_box)

        spectrum_box = QGroupBox("当前频谱")
        spectrum_layout = QVBoxLayout(spectrum_box)
        self.spectrum_plot = SpectrumPlot()
        spectrum_layout.addWidget(self.spectrum_plot)
        column.addWidget(spectrum_box)
        column.addStretch(1)
        return page

    def build_doubling_page(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)

        equation_box = QGroupBox("方程")
        equation_layout = QVBoxLayout(equation_box)
        self.double_label = QLabel(DOUBLE_HTML)
        self.double_label.setTextFormat(Qt.RichText)
        self.double_label.setWordWrap(True)
        self.double_label.setToolTip(TIPS.get("调频", ""))
        equation_layout.addWidget(self.double_label)
        self.momentum_sketch = MomentumSketch()
        equation_layout.addWidget(self.momentum_sketch)
        column.addWidget(equation_box)

        crystal_box = QGroupBox("晶体")
        crystal_layout = QVBoxLayout(crystal_box)
        self.process_combo = QComboBox()
        self.process_combo.addItems(("倍频", "和频", "差频", "四波混频", "脉冲倍频",
            "孪生光束", "级联 χ²"))
        self.process_combo.currentTextChanged.connect(self.on_process)
        self.process_combo.setToolTip(
            "孪生光束：经典振幅采样，两臂光子数强关联、差值噪声压在真空底；"
            "真正的压缩需要算符方法。\n"
            "倍频：ω+ω→2ω；和频：ω₁+ω₂→ω₃（两个输入都消耗，就是 OPA 的正向过程）。"
        )
        crystal_layout.addWidget(self.process_combo)
        self.length_slider = LabeledSlider(
            "长度 L", 50, 300, 200, formatter=lambda v: "%.2f" % (v / 100.0)
        )
        self.length_slider.valueChanged.connect(self.refresh_doubling)
        crystal_layout.addWidget(self.length_slider)
        self.crystal_kappa_slider = LabeledSlider(
            "非线性 κ", 20, 200, 100, formatter=lambda v: "%.2f" % (v / 100.0)
        )
        self.crystal_kappa_slider.valueChanged.connect(self.refresh_doubling)
        crystal_layout.addWidget(self.crystal_kappa_slider)
        self.walk_slider = LabeledSlider(
            "走离 δ", 0, 200, 60, formatter=lambda v: "%.2f" % (v / 100.0))
        self.walk_slider.valueChanged.connect(self.refresh_doubling)
        crystal_layout.addWidget(self.walk_slider)
        self.pulse_gamma_slider = LabeledSlider(
            "χ³ γ", 0, 100, 0, formatter=lambda v: "%.2f" % (v / 100.0))
        self.pulse_gamma_slider.valueChanged.connect(self.refresh_doubling)
        crystal_layout.addWidget(self.pulse_gamma_slider)
        self.seed_slider = LabeledSlider(
            "输入 a₂", 10, 100, 60, formatter=lambda v: "%.2f" % (v / 100.0))
        self.seed_slider.valueChanged.connect(self.refresh_doubling)
        crystal_layout.addWidget(self.seed_slider)
        self.symmetric_check = QCheckBox("中心对称介质（χ⁽²⁾ = 0）")
        self.symmetric_check.toggled.connect(self.refresh_doubling)
        self.symmetric_check.setToolTip("玻璃、水、气体都是中心对称的，不会倍频。")
        crystal_layout.addWidget(self.symmetric_check)
        column.addWidget(crystal_box)

        qpm_box = QGroupBox("周期极化（QPM）")
        self.qpm_box = qpm_box
        qpm_layout = QVBoxLayout(qpm_box)
        self.qpm_check = QCheckBox("周期反转畴")
        self.qpm_check.toggled.connect(self.on_qpm)
        qpm_layout.addWidget(self.qpm_check)
        self.poling_slider = LabeledSlider(
            "周期 Λ", 5, 40, 10, formatter=lambda v: "%.2f" % (v / 10.0)
        )
        self.poling_slider.setEnabled(False)
        self.poling_slider.valueChanged.connect(self.on_poling)
        qpm_layout.addWidget(self.poling_slider)
        self.poling_note = QLabel("")
        qpm_layout.addWidget(self.poling_note)
        column.addWidget(qpm_box)

        self.beam_box = QGroupBox("光束颜色")
        beam_box = self.beam_box
        beam_layout = QVBoxLayout(beam_box)
        self.beam_strip = BeamStrip()
        beam_layout.addWidget(self.beam_strip)
        column.addWidget(beam_box)

        self.fringe_box = QGroupBox("出射面效率")
        fringe_box = self.fringe_box
        fringe_layout = QVBoxLayout(fringe_box)
        self.fringe_plot = FringePlot()
        fringe_layout.addWidget(self.fringe_plot)
        column.addWidget(fringe_box)
        column.addStretch(1)
        self._update_process_controls("倍频")
        return page

    # ---------- 参数 ----------
    def amplitude(self):
        return self.amp_slider.value() / 100.0

    def noise(self):
        return self.noise_slider.value() / 1000.0

    def preset(self):
        return self.preset_combo.currentText()

    def order(self):
        return self.order_slider.value() / 100.0

    def pulse_width(self):
        return self.width_slider.value() / 100.0

    # ---------- 回调 ----------
    def on_mode(self, name):
        if name not in MODES:
            return
        self.mode = name
        self.stack.setCurrentIndex(MODES.index(name))
        self.canvas.mode = name
        self._update_phase_strip()
        self._slider_drag = False
        self._pending_reset = None
        self.paused = False
        self.pause_button.setText("暂停")
        self.pause_button.setEnabled(name != "调频")
        self.statusBar().showMessage(TIPS[name])
        if name == "调频":
            self.refresh_doubling()
        else:
            self.canvas.render_frame()
            self.update_readout()

    def on_log(self, checked):
        self.canvas.log_view = bool(checked)
        if self.mode == "空间孤子":
            self.canvas.render_frame()

    def on_view(self, name):
        self.canvas.space_view = name
        if self.mode == "空间孤子":
            self.log_check.setEnabled(not name.startswith("相位"))
            self._update_phase_strip()
            self.canvas.render_frame()

    def on_model(self, name):
        sim = self.canvas.space
        sim.model = name
        self.model_kappa_slider.setVisible(name == "立方-五次")
        sim.kappa = self.model_kappa_slider.value() / 1000.0
        # 双光子吸收：吸收型的 χ⁽³⁾，强度越高耗得越快（系数固定在模型里）
        sim.two_photon = 0.05 if name == "双光子吸收" else 0.0
        sim.saturable_loss = 0.08 if name == "饱和吸收" else 0.0
        self.reset_space()

    def on_initial_param_changed(self, _value=None):
        """Amplitude/noise are initial conditions: reset once, on release."""
        if (self.amp_slider.slider.isSliderDown()
                or self.noise_slider.slider.isSliderDown()
                or self.sfg_amp2_slider.slider.isSliderDown()
                or self.dfg_signal_slider.slider.isSliderDown()):
            self._pending_reset = "space"
        else:
            self.reset_space()

    def on_time_param_changed(self, _value=None):
        if (self.order_slider.slider.isSliderDown()
                or self.width_slider.slider.isSliderDown()):
            self._pending_reset = "time"
        else:
            self.reset_time()

    def on_model_kappa(self, value):
        # 非线性系数是演化参数：直接改，不重置场。
        self.canvas.space.kappa = value / 1000.0
        if self.mode == "空间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def on_lattice(self, _value=None):
        enabled = self.lattice_check.isChecked()
        self.lattice_depth_slider.setEnabled(enabled)
        self.lattice_period_slider.setEnabled(enabled)
        self.apply_lattice()

    def apply_lattice(self, render=True):
        sim = self.canvas.space
        if not self.lattice_check.isChecked():
            sim.set_potential(None)
        else:
            depth = self.lattice_depth_slider.value() / 100.0
            period = max(self.lattice_period_slider.value() / 10.0, 0.5)
            sim.set_potential(
                -depth * (np.cos(np.pi * sim.X / period) ** 2
                          + np.cos(np.pi * sim.Y / period) ** 2)
            )
        if render and self.mode == "空间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def on_space_process(self, name):
        """单场、双场 SHG、三场 SFG 共用同一张画布与面板。"""
        self._slider_drag = False
        self._pending_reset = None
        is_sfg = name.endswith("和频")
        is_dfg = name.endswith("差频")
        is_fwm = name.startswith("四波")
        coupled = is_sfg or is_dfg or is_fwm or name.startswith("双场")
        self.canvas.space_process = name
        if is_fwm:
            self.space_label.setText(SPACE_FWM_HTML)
        elif is_dfg:
            self.space_label.setText(SPACE_DFG_HTML)
        elif is_sfg:
            self.space_label.setText(SPACE_SFG_HTML)
        elif coupled:
            self.space_label.setText(SPACE_SHG_HTML)
        else:
            self.space_label.setText(SPACE_HTML)
        self.space_label.setToolTip(TIPS["空间孤子"])
        if is_fwm:
            views = FWM_VIEWS
        elif is_dfg:
            views = DFG_VIEWS
        elif is_sfg:
            views = SFG_VIEWS
        elif coupled:
            views = COUPLED_VIEWS
        else:
            views = SINGLE_VIEWS
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.addItems(views)
        self.view_combo.setCurrentIndex(0)
        self.view_combo.blockSignals(False)
        self.canvas.space_view = views[0]
        if is_fwm:
            self.view_combo.setToolTip(
                "简并四波混频：2ωₚ=ωₛ+ωᵢ，泵浦/信号高斯输入，闲频从零开始；"
                "总强度 = Iₚ+Iₛ+Iᵢ；强度色标按总强度；ηᵢ = Pᵢ/Pₚ(0)。"
                "闲频从零开始，由 MR 新增信号光子数等于 Pᵢ；含 SPM/XPM，"
                "γₚ/γₛ/γᵢ 可调。"
            )
        elif is_dfg:
            self.view_combo.setToolTip(
                "三场差频：泵浦/信号两束高斯输入，闲频从零开始；"
                "总强度 = Iₚ+Iₛ+Iᵢ；强度色标按总强度；ηᵢ = Pᵢ/Pₚ(0)。"
                "闲频从零开始，由 MR 新增信号光子数等于 Pᵢ；"
                "相位对 |A|/max<0.5% 遮罩，闲频初始相位无定义。"
            )
        elif is_sfg:
            self.view_combo.setToolTip(
                "三场和频：A₁/A₂ 是两束高斯泵浦，A₃ 从零开始；"
                "总强度 = I₁+I₂+I₃；强度色标按总强度；η = P₃/P₁(0)。"
                "相位对 |A|/max<0.5% 遮罩，A₃(0)=0 时没有有效相位。"
            )
        elif coupled:
            self.view_combo.setToolTip(
                "双场：基频/倍频/总强度共用总强度 I₁+I₂ 的 99.5 分位色标；"
                "总强度 = I₁+I₂；相位固定 −π…+π。"
            )
        else:
            self.view_combo.setToolTip(
                "动量谱是场的二维 FFT（dB），显示被选中的波矢。"
            )
        self.model_combo.setVisible(not coupled)
        self.model_kappa_slider.setVisible(
            not coupled and self.model_combo.currentText() == "立方-五次"
        )
        self.micro_box.setVisible(not coupled)
        self.coupled_box.setVisible(coupled)
        self.coupling_kappa_slider.label.setText(
            "χ³ 参数耦合 κ" if is_fwm else "χ² 耦合 κ")
        if is_fwm:
            self.coupled_box.setTitle("四波混频")
            self.sfg_diffraction_note.setText(
                "Dₚ = 0.50   Dₛ = 0.50   Dᵢ = 0.50")
        elif is_dfg:
            self.coupled_box.setTitle("三场差频")
            self.sfg_diffraction_note.setText(
                "Dₚ = 0.50   Dₛ = 0.50   Dᵢ = 0.50")
        elif is_sfg:
            self.coupled_box.setTitle("三场和频")
            self.sfg_diffraction_note.setText(
                "D₁ = 0.50   D₂ = 0.50   D₃ = 0.25")
        else:
            self.coupled_box.setTitle("双场倍频")
        self.sfg_amp2_slider.setVisible(is_sfg)
        self.dfg_signal_slider.setVisible(is_dfg or is_fwm)
        for slider in (self.fwm_gamma_p_slider, self.fwm_gamma_s_slider,
                       self.fwm_gamma_i_slider):
            slider.setVisible(is_fwm)
        self.fwm_saturation_slider.setVisible(is_fwm)
        self.steps_slider.setVisible(True)
        if is_fwm and self._steps_before_fwm is None:
            self._steps_before_fwm = self.steps_slider.value()
            self.steps_slider.setValue(1)
        elif not is_fwm and self._steps_before_fwm is not None:
            self.steps_slider.setValue(self._steps_before_fwm)
            self._steps_before_fwm = None
        self.sfg_diffraction_note.setVisible(is_sfg or is_dfg or is_fwm)
        self.eta_plot.set_title("ηᵢ 占比" if (is_dfg or is_fwm) else "η 占比")
        self.preset_combo.setVisible(not (is_sfg or is_dfg or is_fwm))
        self.noise_slider.setVisible(not (is_sfg or is_dfg or is_fwm))
        self.lattice_box.setVisible(not coupled)
        self.lattice_depth_slider.setEnabled(
            (not coupled) and self.lattice_check.isChecked())
        self.lattice_period_slider.setEnabled(
            (not coupled) and self.lattice_check.isChecked())
        if not coupled:
            self.apply_lattice(render=False)
        self.log_check.setEnabled(True)
        self._update_phase_strip()
        if self.mode == "空间孤子":
            self.reset_space()

    def begin_coupled_drag(self):
        """拖动参数时先停住演化，只刷新当前帧。"""
        self._slider_drag = True

    def end_coupled_drag(self):
        self._slider_drag = False

    def on_coupled_params(self, _value=None):
        """Δk/κ 实时写入耦合项，不重置场，也不打断传播。"""
        if (self.canvas.space_process.startswith("四波")
                and self.canvas.fwm_coupled is not None):
            self.canvas.set_fwm_params(self.coupling_kappa(), self.delta_k(),
                                       *self.fwm_gammas(),
                                       self.fwm_saturation())
        elif (self.canvas.space_process.startswith("三场差频")
              and self.canvas.dfg_coupled is not None):
            self.canvas.set_dfg_params(self.coupling_kappa(), self.delta_k())
        elif (self.canvas.space_process.startswith("三场和频")
              and self.canvas.sfg_coupled is not None):
            self.canvas.set_sfg_params(self.coupling_kappa(), self.delta_k())
        elif (self.canvas.space_process.startswith("双场")
              and self.canvas.coupled is not None):
            self.canvas.set_coupled_params(self.coupling_kappa(), self.delta_k())
        else:
            return
        if self.mode == "空间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def fwm_gammas(self):
        kappa = self.coupling_kappa()
        return (kappa * self.fwm_gamma_p_slider.value() / 100.0,
                kappa * self.fwm_gamma_s_slider.value() / 100.0,
                kappa * self.fwm_gamma_i_slider.value() / 100.0)

    def fwm_saturation(self):
        value = self.fwm_saturation_slider.value()
        return None if value == 0 else value / 10.0

    def on_fwm_gammas(self, _value=None):
        if (self.canvas.space_process.startswith("四波")
                and self.canvas.fwm_coupled is not None):
            sim = self.canvas.fwm_coupled
            self.canvas.set_fwm_params(self.coupling_kappa(), self.delta_k(),
                                       *self.fwm_gammas(),
                                       self.fwm_saturation())
            if self.mode == "空间孤子":
                self.canvas.render_frame()
                self.update_readout()

    def on_fwm_saturation(self, _value=None):
        self.on_fwm_gammas()

    def _update_phase_strip(self):
        visible = (self.mode == "空间孤子"
                   and (self.canvas.space_process.startswith("双场")
                        or self.canvas.space_process.startswith("三场")
                        or self.canvas.space_process.startswith("四波"))
                   and self.canvas.space_view.startswith("相位"))
        self.phase_strip.setVisible(visible)

    def coupling_kappa(self):
        return self.coupling_kappa_slider.value() / 100.0

    def delta_k(self):
        return self.delta_k_slider.value() / 10.0

    def _update_process_controls(self, name):
        """只露出当前过程真正用得到的参数，避免滑杆看起来能调、其实无效。"""
        mixing = name in ("和频", "差频", "四波混频")
        self.qpm_box.setVisible(name == "倍频")
        self.momentum_sketch.setVisible(name == "倍频")
        self.length_slider.setVisible(name != "孪生光束")
        self.symmetric_check.setVisible(name != "孪生光束")
        self.walk_slider.setVisible(name == "脉冲倍频")
        self.pulse_gamma_slider.setVisible(name == "脉冲倍频")
        self.seed_slider.setVisible(mixing)

    def on_process(self, name):
        self.canvas.process = name
        self.double_label.setText(MIX_HTML.get(name, DOUBLE_HTML))
        self._update_process_controls(name)
        # 色带解释的是 800→400 nm 的倍频过程；和频/差频/四波混频的游标来自
        # 另一个模型，显示出来只会误导，所以只在倍频时露出。
        self.beam_box.setVisible(name == "倍频")
        # "出射面效率 vs Δk" 只对需要扫相位失配的过程有意义。
        self.fringe_box.setVisible(name in ("倍频", "和频", "差频", "四波混频"))
        labels = {
            "四波混频": ("探测 ω₃", "共轭 ω₄", "共轭"),
            "倍频": ("800 nm", "400 nm", "已转换"),
            "和频": ("800 nm", "266 nm", "n₃"),
            "差频": ("800 nm", "400 nm", "n₂"),
        }.get(name, ("800 nm", "400 nm", "已转换"))
        self.beam_strip.left_text, self.beam_strip.right_text = labels[0], labels[1]
        self.beam_strip.unit = labels[2]
        self.beam_strip.update()
        self.qpm_check.setEnabled(name == "倍频")
        self.fringe_box.setTitle(
            "共轭转换 vs Δk" if name == "四波混频" else "出射面效率"
        )
        self.qpm_check.setToolTip("" if name == "倍频" else "和频/差频用两个输入直接匹配，不涉及周期极化")
        self.refresh_doubling()

    def on_qpm(self, checked):
        self.poling_slider.setEnabled(bool(checked))
        self.refresh_doubling()

    def on_poling(self, _value):
        if self.qpm_check.isChecked():
            self.refresh_doubling()

    # ---------- 重置 / 刷新 ----------
    def reset_space(self):
        name = self.space_process_combo.currentText()
        if name.startswith("四波"):
            self.canvas.reset_fwm(
                self.amplitude(), self.dfg_signal_slider.value() / 1000.0,
                self.coupling_kappa(), self.delta_k(),
                *self.fwm_gammas(), self.fwm_saturation(),
            )
        elif name.endswith("差频"):
            self.canvas.reset_dfg(
                self.amplitude(), self.dfg_signal_slider.value() / 1000.0,
                self.coupling_kappa(), self.delta_k(),
            )
        elif name.endswith("和频"):
            self.canvas.reset_sfg(
                self.amplitude(), self.sfg_amp2_slider.value() / 100.0,
                self.coupling_kappa(), self.delta_k(),
            )
        elif name.startswith("双场"):
            self.canvas.reset_coupled(
                self.preset(), self.amplitude(), self.noise(),
                self.coupling_kappa(), self.delta_k(),
            )
        else:
            self.canvas.space.reset(self.preset(), self.amplitude(), self.noise())
        if self.mode == "空间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def on_raman(self, value):
        self.canvas.time.raman = value / 1000.0
        if self.mode == "时间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def on_self_steepening(self, value):
        self.canvas.time.self_steepening = value / 1000.0
        if self.mode == "时间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def reset_time(self):
        self.canvas.time.reset(self.order(), self.pulse_width())
        if self.mode == "时间孤子":
            self.canvas.render_frame()
            self.update_readout()

    def poling(self):
        return self.poling_slider.value() / 10.0 if self.qpm_check.isChecked() else None

    def _update_poling_note(self):
        period = self.poling()
        if not period:
            self.poling_note.setText("")
            return
        periods = self.length_slider.value() / 100.0 / period
        if periods < 1.0:
            self.poling_note.setText(
                "晶体只有 %.1f 个周期：Λ 太大，建议 Λ ≤ L/2" % periods
            )
        else:
            self.poling_note.setText("晶体含 %.1f 个反转周期" % periods)

    def refresh_doubling(self):
        """只重算当前过程需要的模型（以前每次滑杆都跑全套，约 74 ms）。"""
        process = self.canvas.process
        length = self.length_slider.value() / 100.0
        kappa = self.crystal_kappa_slider.value() / 100.0
        symmetric = self.symmetric_check.isChecked()
        self.canvas.quantum_gain = 2.0 + 9.0 * kappa

        model = self.canvas.doubling
        active = None
        if process == "倍频":
            model.configure(length=length, kappa=kappa, symmetric=symmetric,
                            poling=self.poling())
            active = model
        elif process in ("和频", "差频", "四波混频"):
            sfg = self.canvas.sfg
            sfg.branch = process
            sfg.configure(length=length,
                          seed2=self.seed_slider.value() / 100.0,
                          kappa=0.0 if symmetric else kappa)
            active = sfg
        elif process == "脉冲倍频":
            pulse = self.canvas.pulse
            pulse.walk = self.walk_slider.value() / 100.0
            pulse.gamma = self.pulse_gamma_slider.value() / 100.0
            pulse.length = length
            pulse.kappa = kappa
            pulse.dz = pulse.length / pulse.steps
            pulse.reset()
            pulse.step(pulse.steps)
        # 孪生光束是解析采样；级联 χ² 在 render_frame() 里按需重算。

        self._update_poling_note()
        if self.mode == "调频":
            self.canvas.render_frame()
            if active is not None:
                self.fringe_plot.update_model(active)
            if process == "倍频":
                self.beam_strip.update_model(model)
            self.momentum_sketch.update_state(
                self.qpm_check.isChecked(), self.poling() or 0.0
            )
            self.update_readout()

    def reset(self):
        self.paused = False
        self._slider_drag = False
        self._pending_reset = None
        self.pause_button.setText("暂停")
        if self.mode == "空间孤子":
            self.reset_space()
        elif self.mode == "时间孤子":
            self.reset_time()
        else:
            self.refresh_doubling()

    # ---------- 循环 ----------
    def toggle_pause(self):
        if self.mode == "调频":
            return
        if (self.paused
                and self.canvas.space_process.startswith("四波")
                and self.canvas.fwm_coupled is not None
                and self.canvas.fwm_coupled.diverged):
            sim = self.canvas.fwm_coupled
            sim.dz = max(0.00025, sim.dz * 0.5)
            sim.diverged = False
            self.readout_label.setText(
                "四波混频 · 继续，步长减半为 %.4f" % sim.dz)
        self.paused = not self.paused
        self.pause_button.setText("继续" if self.paused else "暂停")

    def tick(self):
        if self.paused or self._slider_drag or self.mode == "调频":
            return
        if self.mode == "空间孤子":
            if self.space_process_combo.currentText().startswith("四波"):
                if self.canvas.fwm_coupled is None:
                    self.reset_space()
                try:
                    self.canvas.fwm_coupled.step(
                        self.steps_slider.value())
                except NumericalDivergence:
                    sim = self.canvas.fwm_coupled
                    if sim.dz > 0.00025:
                        sim.dz = max(0.00025, sim.dz * 0.5)
                        sim.diverged = False
                        self.readout_label.setText(
                            "四波混频 · 自动缩小步长到 %.4f" % sim.dz)
                        return
                    self.paused = True
                    self.pause_button.setText("继续")
                    self.readout_label.setText(
                        "四波混频 · 数值发散，已回退上一帧；点继续会用半步长"
                    )
                    return
            elif self.space_process_combo.currentText().startswith("三场差频"):
                if self.canvas.dfg_coupled is None:
                    self.reset_space()
                self.canvas.dfg_coupled.step(self.steps_slider.value())
            elif self.space_process_combo.currentText().startswith("三场和频"):
                if self.canvas.sfg_coupled is None:
                    self.reset_space()
                self.canvas.sfg_coupled.step(self.steps_slider.value())
            elif self.space_process_combo.currentText().startswith("双场"):
                if self.canvas.coupled is None:
                    self.reset_space()
                self.canvas.coupled.step(self.steps_slider.value())
            else:
                self.canvas.space.step(self.steps_slider.value())
        else:
            self.canvas.time.step(self.time_steps_slider.value())
        self.canvas.render_frame()
        self._frames += 1
        now = time.perf_counter()
        elapsed = now - self._fps_clock
        if elapsed >= 1.0:
            self.fps_label.setText("%.0f fps" % (self._frames / elapsed))
            self._frames = 0
            self._fps_clock = now
        self.update_readout()

    def _beam_width(self, intensity):
        total = float(intensity.sum())
        if total <= 0.0:
            return 0.0
        r2 = self.canvas.space.X ** 2 + self.canvas.space.Y ** 2
        return float(np.sqrt(np.sum(intensity * r2) / total))

    def update_readout(self):
        if self.mode == "空间孤子":
            if self.canvas.space_process.startswith("四波"):
                sim = self.canvas.fwm_coupled
                if sim is None:
                    self.readout_label.setText("四波混频 · 初始化中")
                    return
                metrics = self.canvas.fwm_metrics()
                if metrics is not None:
                    eta, mr, wp, ws, wi, z = metrics
                else:
                    ap, a_s, a_i = self.canvas.fwm_arrays()
                    pp = float(np.sum(np.abs(ap) ** 2))
                    ps = float(np.sum(np.abs(a_s) ** 2))
                    pi = float(np.sum(np.abs(a_i) ** 2))
                    eta = pi / self.canvas.fwm_p0 \
                        if self.canvas.fwm_p0 > 0.0 else 0.0
                    mr = max(
                        abs((pp + 2.0 * ps) - self.canvas.fwm_q_p2s0)
                        / abs(self.canvas.fwm_q_p2s0)
                        if self.canvas.fwm_q_p2s0 else 0.0,
                        abs((ps - pi) - self.canvas.fwm_q_si0)
                        / abs(self.canvas.fwm_q_si0)
                        if self.canvas.fwm_q_si0 else 0.0,
                    )
                    wp = self._beam_width(np.abs(ap) ** 2)
                    ws = self._beam_width(np.abs(a_s) ** 2)
                    wi = self._beam_width(np.abs(a_i) ** 2)
                    z = sim.z
                self.eta_plot.set_data(self.canvas.z_history,
                                       self.canvas.eta_history)
                eta_pct = eta * 100.0
                if eta_pct < 0.01:
                    eta_text = "%.4f" % eta_pct
                elif eta_pct < 1.0:
                    eta_text = "%.3f" % eta_pct
                else:
                    eta_text = "%.1f" % eta_pct
                self.readout_label.setText(
                    "四波混频 · ηᵢ %s%% · MR 漂移 %.1e · 束宽 %.2f/%.2f/%.2f · z %.2f"
                    % (eta_text, mr, wp, ws, wi, z)
                )
                return
            if self.canvas.space_process.startswith("三场差频"):
                sim = self.canvas.dfg_coupled
                if sim is None:
                    self.readout_label.setText("三场差频 · 初始化中")
                    return
                metrics = self.canvas.dfg_metrics()
                if metrics is not None:
                    eta, mr, wp, ws, wi, z = metrics
                else:
                    ap, a_s, a_i = self.canvas.dfg_arrays()
                    pp = float(np.sum(np.abs(ap) ** 2))
                    ps = float(np.sum(np.abs(a_s) ** 2))
                    pi = float(np.sum(np.abs(a_i) ** 2))
                    eta = pi / self.canvas.dfg_p0 \
                        if self.canvas.dfg_p0 > 0.0 else 0.0
                    mr = max(
                        abs((pp + ps) - self.canvas.dfg_q_ps0)
                        / abs(self.canvas.dfg_q_ps0)
                        if self.canvas.dfg_q_ps0 else 0.0,
                        abs((pp + pi) - self.canvas.dfg_q_pi0)
                        / abs(self.canvas.dfg_q_pi0)
                        if self.canvas.dfg_q_pi0 else 0.0,
                        abs((ps - pi) - self.canvas.dfg_q_si0)
                        / abs(self.canvas.dfg_q_si0)
                        if self.canvas.dfg_q_si0 else 0.0,
                    )
                    wp = self._beam_width(np.abs(ap) ** 2)
                    ws = self._beam_width(np.abs(a_s) ** 2)
                    wi = self._beam_width(np.abs(a_i) ** 2)
                    z = sim.z
                self.eta_plot.set_data(self.canvas.z_history,
                                       self.canvas.eta_history)
                eta_pct = eta * 100.0
                if eta_pct < 0.01:
                    eta_text = "%.4f" % eta_pct
                elif eta_pct < 1.0:
                    eta_text = "%.3f" % eta_pct
                else:
                    eta_text = "%.1f" % eta_pct
                self.readout_label.setText(
                    "三场差频 · ηᵢ %s%% · MR 漂移 %.1e · 束宽 %.2f/%.2f/%.2f · z %.2f"
                    % (eta_text, mr, wp, ws, wi, z)
                )
                return
            if self.canvas.space_process.startswith("三场和频"):
                sim = self.canvas.sfg_coupled
                if sim is None:
                    self.readout_label.setText("三场和频 · 初始化中")
                    return
                metrics = self.canvas.sfg_metrics()
                if metrics is not None:
                    eta, mr, w1, w2, w3, z = metrics
                else:
                    a1, a2, a3 = self.canvas.sfg_arrays()
                    p1 = float(np.sum(np.abs(a1) ** 2))
                    p2 = float(np.sum(np.abs(a2) ** 2))
                    p3 = float(np.sum(np.abs(a3) ** 2))
                    eta = p3 / self.canvas.sfg_p1_0 \
                        if self.canvas.sfg_p1_0 > 0.0 else 0.0
                    q1 = p1 + p3
                    q2 = p2 + p3
                    mr = max(
                        abs(q1 - self.canvas.sfg_q1_0) / self.canvas.sfg_q1_0
                        if self.canvas.sfg_q1_0 > 0 else 0.0,
                        abs(q2 - self.canvas.sfg_q2_0) / self.canvas.sfg_q2_0
                        if self.canvas.sfg_q2_0 > 0 else 0.0,
                    )
                    w1 = self._beam_width(np.abs(a1) ** 2)
                    w2 = self._beam_width(np.abs(a2) ** 2)
                    w3 = self._beam_width(np.abs(a3) ** 2)
                    z = sim.z
                self.eta_plot.set_data(self.canvas.z_history,
                                       self.canvas.eta_history)
                eta_pct = eta * 100.0
                if eta_pct < 0.01:
                    eta_text = "%.4f" % eta_pct
                elif eta_pct < 1.0:
                    eta_text = "%.3f" % eta_pct
                else:
                    eta_text = "%.1f" % eta_pct
                self.readout_label.setText(
                    "三场和频 · η %s%% · MR 漂移 %.1e · 束宽 %.2f/%.2f/%.2f · z %.2f"
                    % (eta_text, mr, w1, w2, w3, z)
                )
                return
            if self.canvas.space_process.startswith("双场"):
                sim = self.canvas.coupled
                if sim is None:
                    self.readout_label.setText("双场倍频 · 初始化中")
                    return
                metrics = self.canvas.coupled_metrics()
                if metrics is not None:
                    eta, mr, w1, w2, z = metrics
                else:
                    a1, a2 = self.canvas.coupled_arrays()
                    p1 = float(np.sum(np.abs(a1) ** 2))
                    p2 = float(np.sum(np.abs(a2) ** 2))
                    total = p1 + 2.0 * p2
                    eta = 2.0 * p2 / total if total > 0.0 else 0.0
                    mr = abs(total - self.canvas.coupled_mr0)
                    if self.canvas.coupled_mr0 > 0.0:
                        mr /= self.canvas.coupled_mr0
                    w1 = self._beam_width(np.abs(a1) ** 2)
                    w2 = self._beam_width(np.abs(a2) ** 2)
                    z = sim.z
                self.eta_plot.set_data(self.canvas.z_history,
                                       self.canvas.eta_history)
                eta_pct = eta * 100.0
                if eta_pct < 0.01:
                    eta_text = "%.4f" % eta_pct
                elif eta_pct < 1.0:
                    eta_text = "%.3f" % eta_pct
                else:
                    eta_text = "%.1f" % eta_pct
                self.readout_label.setText(
                    "双场倍频 · η %s%% · MR 漂移 %.1e · 束宽 %.2f/%.2f · z %.2f"
                    % (eta_text, mr, w1, w2, z)
                )
                return
            sim = self.canvas.space
            peak = sim.peak()
            self.readout_label.setText(
                "功率 %.2f · 峰值 %.2f · 束宽 %.2f · 步数 %d"
                % (sim.power(), peak, sim.width(), sim.steps)
            )
            self.response_plot.update_state(sim, peak)
            self.oscillator_plot.update_state(np.sqrt(max(peak, 0.0)))
        elif self.mode == "时间孤子":
            sim = self.canvas.time
            self.readout_label.setText(
                "能量 %.2f · 峰值 %.2f · 时宽 %.2f · 谱宽 %.2f · z %.2f"
                % (sim.energy(), sim.peak(), sim.width(), sim.spectral_width(),
                   sim.steps * sim.dz)
            )
            self.spectrum_plot.update_state(sim)
        else:
            if self.canvas.process != "倍频":
                sfg = self.canvas.sfg
                if self.canvas.process == "级联 χ²":
                    kappa = self.crystal_kappa_slider.value() / 100.0
                    phase, _ = cascaded_phase_shift(kappa=kappa, detune=40.0)
                    self.readout_label.setText(
                        "级联 χ² · Δk 40 · 基频相位 %+.4f · 等效 n₂ ∝ −d²/Δk"
                        % phase
                    )
                    return
                if self.canvas.process == "孪生光束":
                    gain = self.canvas.quantum_gain
                    diff, mean = photon_difference_variance(gain, runs=1500)
                    shot = shot_noise_variance(gain, runs=1500)
                    db = 10.0 * np.log10(max(diff / shot, 1e-12))
                    self.readout_label.setText(
                        "孪生光束 · 压缩增益 %.1f · 每臂 %.1f 光子 · 差值/散粒 %+.1f dB"
                        % (gain, mean, db)
                    )
                    return
                if self.canvas.process == "脉冲倍频":
                    pulse = self.canvas.pulse
                    self.readout_label.setText(
                        "脉冲倍频 · L %.2f · 走离 %.2f · 时间偏移 %+.2f · 转换 %.1f%%"
                        % (pulse.length, pulse.walk, pulse.shift(),
                           pulse.efficiency() * 100.0)
                    )
                    return
                if self.canvas.process == "四波混频":
                    symbol = "共轭 %.0f%%" % (sfg.peak() * 100.0)
                elif self.canvas.process == "和频":
                    symbol = "n₃ %.2f" % sfg.peak()
                else:
                    symbol = "n₂ %.2f" % sfg.peak()
                self.readout_label.setText(
                    "%s · L %.2f · κ %.2f · %s · Δk ±%.0f"
                    % (self.canvas.process, sfg.length, sfg.kappa, symbol,
                       sfg.span)
                )
            else:
                model = self.canvas.doubling
                self.readout_label.setText(
                    "L %.2f · κ %.2f · 峰值效率 %.1f%% · Δk ±%.0f"
                    % (model.length, model.kappa, model.peak_efficiency() * 100.0,
                       model.span)
                )

    # ---------- 保存 ----------
    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "保存当前画面", "Nonlinear.png", "PNG (*.png)"
        )
        if not path:
            return
        if not self.canvas.grab().save(path):
            QMessageBox.warning(self, "保存失败", "无法写入 " + path)


if __name__ == "__main__":
    raise SystemExit(run_app(MainWindow))
