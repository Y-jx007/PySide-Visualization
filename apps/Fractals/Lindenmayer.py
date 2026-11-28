import threading

from common.qt_base import (ColorButton, QColor, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                            QGroupBox, QHBoxLayout, QLabel, QLineEdit, QLineF, QMainWindow, QMessageBox, QObject,
                            QPainter, QPen, QPixmap, QPushButton, QRectF, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
                            Signal, SquareContainer, math, run_app, time)
from common.numpy_base import (np)
from array import array

# ========== L-system 核心 ==========
class LSystem:
    """优化后的 L-system，字符串生成使用列表拼接，O(n) 复杂度"""
    TIME_BUDGET = 30.0         # 生成+建路径的总时间预算（秒）
    MAX_CHARS = 30_000_000     # 内存保险丝，正常情况由时间预算先触发

    def __init__(self):
        self.axiom = ""
        self.rules = {}
        self.angle = 25.0
        self.distance = 10.0
        self.generations = 4

    def set_axiom(self, axiom):
        self.axiom = axiom

    def add_rule(self, predecessor, successor):
        self.rules[predecessor] = successor

    def generate(self, generations=None, deadline=None, max_chars=None,
                 cancelled=None):
        """返回 (字符串, 截断原因)。原因：None / 'time' / 'size' / 'cancel'。"""
        if generations is None:
            generations = self.generations
        if deadline is None:
            deadline = time.perf_counter() + self.TIME_BUDGET
        cap = max_chars or self.MAX_CHARS
        result = self.axiom
        reason = None
        rules = self.rules
        for _ in range(generations):
            if cancelled is not None and cancelled():
                reason = 'cancel'
                break
            if time.perf_counter() > deadline:
                reason = 'time'
                break
            parts = []
            total = 0
            for i, char in enumerate(result):
                s = rules.get(char, char)
                parts.append(s)
                total += len(s)
                if total > cap:
                    reason = 'size'
                    break
                if (i & 0xFFF) == 0:
                    if cancelled is not None and cancelled():
                        reason = 'cancel'
                        break
                    if time.perf_counter() > deadline:
                        reason = 'time'
                        break
            result = ''.join(parts)
            if reason:
                break
        return result, reason

    def set_parameters(self, angle, distance, generations):
        self.angle = angle
        self.distance = distance
        self.generations = generations

# ========== 后台生成线程 ==========
class _LSystemSignals(QObject):
    pathReady = Signal(object)


class LSystemGenerator(threading.Thread):
    """在后台计算 L-system 路径，避免阻塞 GUI。

    Python thread rather than QThread: a QThread destroyed during Qt teardown
    can abort the process (0xC0000409) even after ``wait()``.
    """

    def __init__(self, lsystem, start_x, start_y, signals):
        super().__init__(daemon=True)
        self.lsystem = lsystem
        self.start_x = start_x
        self.start_y = start_y
        self.signals = signals
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        t0 = time.perf_counter()
        deadline = t0 + self.lsystem.TIME_BUDGET
        string, reason = self.lsystem.generate(
            deadline=deadline, cancelled=lambda: self._cancelled)
        if self._cancelled:
            return

        # 用 array('f') 累积坐标，最后零拷贝转成 numpy（比逐行写数组快得多）
        buf = array('f')
        seg = 0
        stack = []
        x, y = self.start_x, self.start_y

        # 用方向向量代替每步求 sin/cos：转角固定，只需一次三角函数
        step_angle = math.radians(self.lsystem.angle)
        cs = math.cos(step_angle)
        sn = math.sin(step_angle)
        distance = self.lsystem.distance
        dx, dy = 0.0, -1.0          # 初始朝上（屏幕坐标 y 向下）

        min_x = max_x = x
        min_y = max_y = y

        for index, char in enumerate(string):
            if (index & 0xFFF) == 0:
                if self._cancelled:
                    return
                if time.perf_counter() > deadline:
                    reason = 'time'
                    break
            if char == 'F':
                new_x = x + dx * distance
                new_y = y + dy * distance
                if new_x < min_x: min_x = new_x
                if new_x > max_x: max_x = new_x
                if new_y < min_y: min_y = new_y
                if new_y > max_y: max_y = new_y
                buf.extend((x, y, new_x, new_y))
                x, y = new_x, new_y
            elif char == 'f':
                x += dx * distance
                y += dy * distance
                if x < min_x: min_x = x
                if x > max_x: max_x = x
                if y < min_y: min_y = y
                if y > max_y: max_y = y
            elif char == '+':
                dx, dy = dx * cs - dy * sn, dx * sn + dy * cs
            elif char == '-':
                dx, dy = dx * cs + dy * sn, -dx * sn + dy * cs
            elif char == '[':
                stack.append((x, y, dx, dy))
            elif char == ']':
                if stack:
                    x, y, dx, dy = stack.pop()

        path = np.frombuffer(buf, dtype=np.float32).reshape(-1, 4).copy()
        self.signals.pathReady.emit({
            "path": path,
            "bbox": (min_x, min_y, max_x, max_y),
            "chars": len(string),
            "truncated": bool(reason),
            "reason": reason,
            "elapsed": time.perf_counter() - t0,
        })

# ========== L-system 绘图部件 ==========
class LSystemWidget(QWidget):
    """优化后的绘图部件：缓存路径、包围盒、缩放因子；支持后台生成"""
    statsReady = Signal(int, int, bool, float, str)   # 线段数, 字符数, 截断, 耗时, 原因

    def __init__(self):
        super().__init__()
        self.lsystem = None
        self.path = np.empty((0, 4), dtype=np.float32)   # 每行 (x1,y1,x2,y2)
        self.bounding_rect = QRectF()  # 包围盒
        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._pixmap = None             # 渲染缓存

        self.start_color = QColor(139, 69, 19)
        self.end_color = QColor(34, 139, 34)
        self.bg_color = QColor(255, 255, 255)

        self.setMinimumSize(400, 400)
        self._generator = None          # 当前后台线程
        self._signals = _LSystemSignals(self)
        self._signals.pathReady.connect(self._on_path_ready)
        self._closing = False

    def set_lsystem(self, lsystem):
        """设置新的 L-system 并启动后台生成"""
        if self._generator and self._generator.is_alive():
            self._generator.cancel()
            self._generator.join()
        self._generator = None
        self.lsystem = lsystem
        self._start_background_generation()

    def shutdown(self):
        """窗口关闭时停止后台生成线程。"""
        self._closing = True
        try:
            self._signals.pathReady.disconnect(self._on_path_ready)
        except (RuntimeError, TypeError):
            pass
        if self._generator and self._generator.is_alive():
            self._generator.cancel()
            self._generator.join()
        self._generator = None
    def _start_background_generation(self):
        """启动后台线程计算路径"""
        # 起点设置为画布中心底部（与原始逻辑一致）
        start_x = self.width() / 2.0
        start_y = self.height() - 50.0
        self._generator = LSystemGenerator(self.lsystem, start_x, start_y, self._signals)
        self._generator.start()

    def _on_path_ready(self, result):
        """后台计算完成，更新路径并重绘"""
        if self._closing:
            return
        path = result["path"]
        min_x, min_y, max_x, max_y = result["bbox"]
        self.path = path
        self.bounding_rect = QRectF(min_x, min_y, max_x - min_x, max_y - min_y)
        self._update_transform()
        self._pixmap = None
        self.update()
        self.statsReady.emit(int(path.shape[0]), int(result["chars"]),
                             bool(result["truncated"]), float(result["elapsed"]),
                             result.get("reason") or "")

    def _update_transform(self):
        """根据当前包围盒和窗口大小计算缩放和平移（居中）"""
        if self.path.shape[0] == 0:
            return
        rect = self.bounding_rect
        margin = 32
        avail_w = max(1.0, self.width() - 2 * margin)
        avail_h = max(1.0, self.height() - 2 * margin)
        span_w = max(rect.width(), 1e-6)
        span_h = max(rect.height(), 1e-6)
        if rect.width() < 0.01 and rect.height() < 0.01:
            self.scale = 1.0
            self.offset_x = self.width() / 2.0 - rect.center().x()
            self.offset_y = self.height() / 2.0 - rect.center().y()
            return
        scale_x = avail_w / span_w
        scale_y = avail_h / span_h
        self.scale = min(scale_x, scale_y)
        draw_w = rect.width() * self.scale
        draw_h = rect.height() * self.scale
        self.offset_x = (self.width() - draw_w) / 2.0 - rect.left() * self.scale
        self.offset_y = (self.height() - draw_h) / 2.0 - rect.top() * self.scale

    def set_colors(self, start, end, bg):
        self.start_color = start
        self.end_color = end
        self.bg_color = bg
        self._pixmap = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.bg_color)
        if self.path.shape[0] == 0:
            return
        if self._pixmap is None:
            self._pixmap = self._render_pixmap()
        painter.drawPixmap(0, 0, self._pixmap)

    def _render_pixmap(self):
        dpr = max(1.0, float(self.devicePixelRatioF()))
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        pm = QPixmap(w, h)
        pm.setDevicePixelRatio(dpr)
        pm.fill(self.bg_color)
        painter = QPainter(pm)
        painter.scale(dpr, dpr)
        # AA is affordable for normal L-systems; very large strings disable it
        # to keep the first frame responsive.
        if self.path.shape[0] <= 200_000:
            painter.setRenderHint(QPainter.Antialiasing, True)
        self._draw_path(painter)
        painter.end()
        return pm

    def _draw_path(self, painter):
        """Batch segments by colour bucket instead of one draw call each."""
        n = self.path.shape[0]
        if n == 0:
            return
        scale = self.scale
        off_x = self.offset_x
        off_y = self.offset_y
        sr, sg, sb = self.start_color.red(), self.start_color.green(), self.start_color.blue()
        er, eg, eb = self.end_color.red(), self.end_color.green(), self.end_color.blue()
        dr, dg, db = er - sr, eg - sg, eb - sb

        pen = QPen()
        pen.setWidth(max(1, int(round(2 * scale))))
        buckets = [[] for _ in range(64)]
        denom = n - 1 if n > 1 else 1
        rows = self.path.tolist()
        for i, (x1, y1, x2, y2) in enumerate(rows):
            t = i / denom if n > 1 else 0
            bucket = min(63, int(t * 64))
            buckets[bucket].append(QLineF(
                x1 * scale + off_x, y1 * scale + off_y,
                x2 * scale + off_x, y2 * scale + off_y))
        for bucket, lines in enumerate(buckets):
            if not lines:
                continue
            t = bucket / 63.0
            pen.setColor(QColor(int(sr + dr * t), int(sg + dg * t), int(sb + db * t)))
            painter.setPen(pen)
            painter.drawLines(lines)

    def save_image(self, filename):
        """将当前图形保存为图片文件"""
        if self.path.shape[0] == 0:
            return False
        return self._render_pixmap().save(filename)

    def resizeEvent(self, event):
        """窗口大小变化时重新计算变换"""
        super().resizeEvent(event)
        self._pixmap = None
        if self.path.shape[0] > 0:
            self._update_transform()

    def showEvent(self, event):
        # The QSplitter/SquareContainer layout settles after the first paint.
        super().showEvent(event)
        self._pixmap = None
        if self.path.shape[0] > 0:
            self._update_transform()
            self.update()

# ========== 主窗口 ==========
class LSystemWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lindenmayer · L-system")
        self.setMinimumSize(1000, 720)
        self.setGeometry(100, 100, 1000, 720)

        self.canvas = LSystemWidget()
        self.canvas.statsReady.connect(self.on_stats)
        self.init_ui()
        self.setup_default_systems()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        panel = QWidget()
        panel.setFixedWidth(400)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setSpacing(5)
        panel_layout.setContentsMargins(0, 0, 0, 0)

        self.create_system_parameters_section(panel_layout)
        self.create_rules_section(panel_layout)
        self.create_bottom_section(panel_layout)

        main_layout.addWidget(panel)
        self.canvas_holder = SquareContainer(
            self.canvas, background="#ffffff", border="0")
        main_layout.addWidget(self.canvas_holder, 1)

        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.lbl_status = QLabel("就绪")
        bar.addWidget(self.lbl_status)

    def create_system_parameters_section(self, layout):
        group = QGroupBox("参数")
        grid = QGridLayout(group)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)

        self.system_combo = QComboBox()
        self.system_combo.currentTextChanged.connect(self.on_system_changed)
        grid.addWidget(QLabel("预设"), 0, 0)
        grid.addWidget(self.system_combo, 0, 1, 1, 3)

        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 12)
        self.iterations_spin.setValue(4)
        self.iterations_spin.setFixedWidth(78)
        grid.addWidget(QLabel("迭代"), 1, 0)
        grid.addWidget(self.iterations_spin, 1, 1)

        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(1, 180)
        self.angle_spin.setValue(25)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setDecimals(1)
        self.angle_spin.setFixedWidth(86)
        grid.addWidget(QLabel("转角"), 1, 2)
        grid.addWidget(self.angle_spin, 1, 3)

        self.distance_spin = QDoubleSpinBox()
        self.distance_spin.setRange(1, 50)
        self.distance_spin.setValue(10)
        self.distance_spin.setFixedWidth(78)
        grid.addWidget(QLabel("步长"), 2, 0)
        grid.addWidget(self.distance_spin, 2, 1)

        colors = QWidget()
        color_row = QHBoxLayout(colors)
        color_row.setContentsMargins(0, 0, 0, 0)
        color_row.setSpacing(6)
        self.start_color_btn = ColorButton(self.canvas.start_color)
        self.start_color_btn.setFixedSize(18, 18)
        self.start_color_btn.colorChanged.connect(self.on_start_color_changed)
        self.end_color_btn = ColorButton(self.canvas.end_color)
        self.end_color_btn.setFixedSize(18, 18)
        self.end_color_btn.colorChanged.connect(self.on_end_color_changed)
        self.bg_color_btn = ColorButton(self.canvas.bg_color)
        self.bg_color_btn.setFixedSize(18, 18)
        self.bg_color_btn.colorChanged.connect(self.on_bg_color_changed)
        color_row.addWidget(self.start_color_btn)
        color_row.addWidget(QLabel("→"))
        color_row.addWidget(self.end_color_btn)
        color_row.addSpacing(6)
        color_row.addWidget(QLabel("背景"))
        color_row.addWidget(self.bg_color_btn)
        color_row.addStretch(1)
        grid.addWidget(QLabel("颜色"), 2, 2)
        grid.addWidget(colors, 2, 3)
        grid.setColumnStretch(3, 1)
        layout.addWidget(group)

    def create_rules_section(self, layout):
        group = QGroupBox("L-system 规则")
        vbox = QVBoxLayout(group)
        vbox.setSpacing(5)
        vbox.setContentsMargins(10, 8, 10, 8)

        axiom_row = QHBoxLayout()
        axiom_row.setSpacing(6)
        axiom_row.addWidget(QLabel("公理"))
        self.axiom_edit = QLineEdit()
        self.axiom_edit.setPlaceholderText("例如: F")
        axiom_row.addWidget(self.axiom_edit, 1)
        vbox.addLayout(axiom_row)

        self.rules_edit = QTextEdit()
        self.rules_edit.setPlaceholderText("每行一条：前驱->后继，例如 F->F+F-F-F+F")
        self.rules_edit.setToolTip(
            "规则每行一条：前驱->后继；F 前进、+/- 转向、[ ] 入栈出栈")
        vbox.addWidget(self.rules_edit, 1)
        layout.addWidget(group, 1)

    def create_bottom_section(self, layout):
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.generate_btn = QPushButton("生成")
        self.generate_btn.clicked.connect(self.generate_system)
        self.reset_btn = QPushButton("恢复预设")
        self.reset_btn.clicked.connect(
            lambda: self.on_system_changed(self.system_combo.currentText()))
        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self.save_image)
        for button in (self.generate_btn, self.reset_btn, self.save_btn):
            button.setFixedHeight(26)
            buttons.addWidget(button)
        layout.addLayout(buttons)

        self.lbl_stats = QLabel("—")
        self.lbl_stats.setStyleSheet("color:#667085;")
        layout.addWidget(self.lbl_stats)

    def on_stats(self, segments, chars, truncated, elapsed, reason):
        self.lbl_stats.setText(
            f"字符串 {chars:,}  ·  线段 {segments:,}  ·  {elapsed * 1000:.0f} ms")
        self.generate_btn.setEnabled(True)
        if reason == "time":
            self.lbl_status.setText(
                f"超过 {LSystem.TIME_BUDGET:.0f} 秒预算，已截断——降低迭代次数或简化规则")
        elif reason == "size":
            self.lbl_status.setText(
                f"字符串达到内存上限 {LSystem.MAX_CHARS:,} 字符，已截断")
        else:
            self.lbl_status.setText("完成")

    def setup_default_systems(self):
        self.systems = {
            "Koch曲线": {"axiom": "F", "rules": "F->F+F-F-F+F", "angle": 90, "distance": 10, "iterations": 4},
            "分形树1": {"axiom": "F", "rules": "F->F[+F]F[-F]F", "angle": 25.7, "distance": 10, "iterations": 4},
            "分形树2": {"axiom": "F", "rules": "F->F[+F]F[-F][F]", "angle": 20, "distance": 10, "iterations": 5},
            "Sierpinski三角": {"axiom": "F", "rules": "F->G-F-G\nG->F+G+F", "angle": 60, "distance": 10, "iterations": 6},
            "分形植物": {"axiom": "X", "rules": "X->F+[[X]-X]-F[-FX]+X\nF->FF", "angle": 25, "distance": 5, "iterations": 5},
            "龙形曲线": {"axiom": "FX", "rules": "X->X+YF+\nY->-FX-Y", "angle": 90, "distance": 5, "iterations": 8},
            "Hilbert曲线": {"axiom": "A", "rules": "A->-BF+AFA+FB-\nB->+AF-BFB-FA+", "angle": 90, "distance": 10, "iterations": 4}
        }
        for name in self.systems:
            self.system_combo.addItem(name)
        self.system_combo.setCurrentIndex(0)

    def on_system_changed(self, name):
        if name not in self.systems:
            return
        sys = self.systems[name]
        self.axiom_edit.setText(sys["axiom"])
        self.rules_edit.setText(sys["rules"])
        self.angle_spin.setValue(sys["angle"])
        self.distance_spin.setValue(sys["distance"])
        self.iterations_spin.setValue(sys["iterations"])
        self.generate_system()

    def generate_system(self):
        """构建 L-system 并传递给绘图部件（后台生成）"""
        lsys = LSystem()
        axiom = self.axiom_edit.text().strip()
        if not axiom:
            self.lbl_status.setText("公理为空，什么都不画")
            return
        lsys.set_axiom(axiom)
        rules_text = self.rules_edit.toPlainText().strip()
        n_rules = 0
        for line in rules_text.split('\n'):
            if '->' in line:
                pred, succ = line.split('->', 1)
                if pred.strip():
                    lsys.add_rule(pred.strip(), succ.strip())
                    n_rules += 1
        lsys.set_parameters(
            self.angle_spin.value(),
            self.distance_spin.value(),
            self.iterations_spin.value()
        )
        self.generate_btn.setEnabled(False)
        self.lbl_status.setText(
            f"生成中…（{self.iterations_spin.value()} 代，{n_rules} 条规则）")
        self.canvas.set_lsystem(lsys)

    def reset_parameters(self):
        self.axiom_edit.clear()
        self.rules_edit.clear()
        self.angle_spin.setValue(25)
        self.distance_spin.setValue(10)
        self.iterations_spin.setValue(4)
        self.canvas.path = np.empty((0, 4), dtype=np.float32)
        self.canvas._pixmap = None
        self.canvas.update()

    def on_start_color_changed(self, color):
        self.canvas.start_color = color
        self.canvas.update()

    def on_end_color_changed(self, color):
        self.canvas.end_color = color
        self.canvas.update()

    def on_bg_color_changed(self, color):
        self.canvas.bg_color = color
        self.canvas.update()

    def closeEvent(self, event):
        self.canvas.shutdown()
        super().closeEvent(event)

    def save_image(self):
        if not self.canvas.path:
            QMessageBox.warning(self, "警告", "没有可保存的图形，请先生成图形")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存图像", f"lsystem_{self.system_combo.currentText()}.png",
            "PNG Images (*.png);;All Files (*)"
        )
        if filename:
            if self.canvas.save_image(filename):
                QMessageBox.information(self, "成功", f"图像已保存到: {filename}")
            else:
                QMessageBox.warning(self, "错误", "保存图像失败")


if __name__ == "__main__":
    code = run_app(LSystemWindow)
    # Qt/Python 3.14 can abort during interpreter teardown after the window
    # has closed (0xC0000409).  All app state has already been shut down by
    # closeEvent, so skip the fragile destructor path and exit cleanly.
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code))