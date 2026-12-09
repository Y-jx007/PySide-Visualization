from common.qt_base import (QCheckBox, QColor, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
                            QOpenGLWidget, QPainter, QPen, QPushButton, QRect, QSlider, QSpinBox, QStyle,
                            QStyleOptionSlider, QTimer, QVBoxLayout, QWidget, Qt, run_app)
from common.numpy_base import (np)
from common.taichi_base import (ti)
from common.opengl_base import (GL_CLAMP_TO_EDGE, GL_COLOR_BUFFER_BIT, GL_LUMINANCE, GL_NEAREST, GL_QUADS, GL_TEXTURE_2D, GL_UNSIGNED_BYTE, glTexSubImage2D, GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, glBegin, glBindTexture, glClear, glEnable, glEnd, glGenTextures, glLoadIdentity, glTexCoord2f, glTexImage2D, glTexParameteri, glVertex2f, glViewport)

ti.init(arch=ti.gpu, offline_cache=True, advanced_optimization=True)

# ── 序参量曲线组件 ──────────────────────────
class OrderParameterWidget(QWidget):
    """在同一坐标系中显示磁化强度和能量演化曲线。"""

    Y_MIN = -1.0
    Y_MAX = 1.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(280)
        self.setMaximumHeight(360)
        self.mag_history = []
        self.eng_history = []
        self.max_len = 300

    def add_data(self, magnetization, energy):
        self.mag_history.append(float(magnetization))
        self.eng_history.append(float(energy))
        if len(self.mag_history) > self.max_len:
            self.mag_history.pop(0)
            self.eng_history.pop(0)
        self.update()

    def _draw_curve(self, painter, rect, values, color, y_offset=0):
        if len(values) < 2:
            return
        span = self.Y_MAX - self.Y_MIN
        step = rect.width() / max(1, len(values) - 1)
        painter.save()
        # Expand the clip a little: a curve at exactly +1/-1 sits on the
        # nominal boundary and would otherwise lose its upper/lower half.
        painter.setClipRect(rect.adjusted(-1, -4, 1, 4))
        painter.setPen(QPen(color, 2))
        points = []
        for i, value in enumerate(values):
            x = rect.left() + i * step
            value = max(self.Y_MIN, min(self.Y_MAX, value))
            y = rect.bottom() - (value - self.Y_MIN) / span * rect.height() + y_offset
            points.append((x, y))
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            painter.drawLine(int(x1), int(y1), int(x2), int(y2))
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(245, 245, 245))
        painter.setPen(QColor(45, 45, 45))
        painter.drawText(10, 17, "序参量曲线（最近 300 个采样点，纵轴固定 -1 ~ 1）")

        rect = self.rect().adjusted(8, 26, -8, -8)
        painter.fillRect(rect, QColor(252, 252, 252))
        painter.setPen(QPen(QColor(205, 205, 205), 1))
        painter.drawRect(rect)

        # 图例
        legend_y = rect.top() + 16
        painter.fillRect(rect.left() + 12, legend_y - 8, 9, 9, QColor(25, 105, 190))
        painter.setPen(QColor(55, 55, 55))
        painter.drawText(rect.left() + 26, legend_y, "M")
        painter.fillRect(rect.left() + 66, legend_y - 8, 9, 9, QColor(195, 55, 45))
        painter.drawText(rect.left() + 80, legend_y, "E/N")

        mag_now = self.mag_history[-1] if self.mag_history else float("nan")
        eng_now = self.eng_history[-1] if self.eng_history else float("nan")
        painter.drawText(rect.adjusted(0, 0, -10, 0), Qt.AlignRight | Qt.AlignTop,
                         f"M = {mag_now:.4f}    E/N = {eng_now:.4f}")

        inner = rect.adjusted(46, 40, -12, -30)
        if not inner.isValid():
            return
        # Inset the data area so a curve at exactly +1/-1 is not clipped by
        # the top/bottom border or the zero-width clip edge.
        plot = inner.adjusted(1, 4, -1, -4)

        # 固定纵轴 -1 ~ 1
        span = self.Y_MAX - self.Y_MIN
        for value in (1, 0, -1):
            y = int(plot.bottom() - (value - self.Y_MIN) / span * plot.height())
            painter.setPen(QPen(QColor(225, 225, 225), 1))
            painter.drawLine(plot.left(), y, plot.right(), y)
            painter.setPen(QColor(95, 95, 95))
            painter.drawText(QRect(rect.left() + 2, y - 7, 38, 14),
                             Qt.AlignRight | Qt.AlignVCenter, f"{value:d}")

        # 零线略深
        y0 = int(plot.bottom() - (0.0 - self.Y_MIN) / span * plot.height())
        painter.setPen(QPen(QColor(165, 165, 165), 1, Qt.DashLine))
        painter.drawLine(plot.left(), y0, plot.right(), y0)

        if len(self.mag_history) < 2:
            painter.setPen(QColor(120, 120, 120))
            painter.drawText(inner, Qt.AlignCenter, "等待采样...")
        else:
            # Same 2 px solid style.  A one-pixel vertical separation keeps
            # coincident curves from completely covering each other.
            self._draw_curve(painter, plot, self.mag_history, QColor(25, 105, 190), y_offset=-1)
            self._draw_curve(painter, plot, self.eng_history, QColor(195, 55, 45), y_offset=1)

        painter.setPen(QColor(120, 120, 120))
        x_label_y = rect.bottom() - 16
        painter.drawText(QRect(inner.left(), x_label_y, inner.width(), 14),
                         Qt.AlignLeft | Qt.AlignTop, "最早")
        painter.drawText(QRect(inner.left(), x_label_y, inner.width(), 14),
                         Qt.AlignRight | Qt.AlignTop, "最新")


class CriticalTemperatureSlider(QSlider):
    """温度滑块，在临界温度处画一个朴素的刻度。"""

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.critical_value = None

    def set_critical_value(self, value):
        self.critical_value = float(value)
        self.update()

    def critical_x(self):
        if self.critical_value is None or self.maximum() <= self.minimum():
            return None
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        if groove.width() <= 0:
            return None
        frac = ((self.critical_value - self.minimum())
                / (self.maximum() - self.minimum()))
        if not 0.0 <= frac <= 1.0:
            return None
        handle = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
        span = max(1, groove.width() - handle.width())
        pos = QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), int(round(self.critical_value)),
            span, opt.upsideDown)
        return groove.left() + handle.width() / 2 + pos

    def paintEvent(self, event):
        super().paintEvent(event)
        x = self.critical_x()
        if x is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(150, 70, 70), 1))
        tick_top = max(0, 4)
        painter.drawLine(int(x), tick_top, int(x), tick_top + 7)


class CriticalTemperatureScale(QWidget):
    """与滑块同宽的刻度条，把 T_c 标签放在真实临界位置。"""

    def __init__(self, slider, parent=None):
        super().__init__(parent)
        self.slider = slider
        self.setFixedHeight(22)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QColor(90, 90, 90))
        painter.drawText(0, 11, "0.01")
        painter.drawText(self.width() - 34, 11, "10.0")

        x = self.slider.critical_x()
        if x is None or self.slider.width() <= 0:
            return
        x = int(x * self.width() / self.slider.width())
        painter.setPen(QPen(QColor(150, 70, 70), 1))
        painter.drawLine(x, 0, x, 5)
        text = "T_c = 2.269"
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text)
        tx = min(max(0, x - tw // 2), max(0, self.width() - tw))
        painter.setPen(QColor(90, 90, 90))
        painter.drawText(tx, 21, text)


# ── 伊辛模型 (Taichi 数据导向) ─────────────────
@ti.data_oriented
class IsingModel:
    def __init__(self, size=1024):
        self.size = size
        self.temperature = 2.269
        self.steps_per_frame = 1
        self.is_paused = False
        self.use_wolff = False
        self.use_checkerboard = True

        total_spins = self.size * self.size
        self.updates_per_step = total_spins // 4

        # Taichi 字段
        self.spins = ti.field(ti.i8, (size, size))
        self.temperature_field = ti.field(ti.f32, ())
        self.updates_per_step_field = ti.field(ti.i32, ())
        self.texture_field = ti.field(ti.u8, (size, size))

        # 用于存储磁化和能量的输出字段
        self._mag_out = ti.field(ti.f32, ())
        self._eng_out = ti.field(ti.f32, ())

        self.temperature_field[None] = self.temperature
        self.updates_per_step_field[None] = self.updates_per_step
        self.reset_spins()

    @ti.kernel
    def update_texture(self):
        for i, j in self.spins:
            value = 255 if self.spins[i, j] > 0 else 0
            self.texture_field[i, j] = ti.cast(value, ti.u8)

    @ti.kernel
    def taichi_checkerboard_step(self, mask_type: ti.i32):
        grid = self.spins.shape[0]
        T = self.temperature_field[None]
        ups = self.updates_per_step_field[None]
        half = (grid * grid + 1) // 2
        p = ti.min(1.0, ups / half)

        # Launch only the selected colour of the checkerboard.  The old
        # version mapped the full grid and discarded half the threads.
        for a, j in ti.ndrange(grid // 2, grid):
            i = 2 * a + ((j + mask_type) % 2)
            if ti.random() < p:
                nb_sum = (self.spins[(i - 1) % grid, j] + self.spins[(i + 1) % grid, j] +
                          self.spins[i, (j - 1) % grid] + self.spins[i, (j + 1) % grid])
                dE = 2.0 * self.spins[i, j] * nb_sum
                if dE <= 0.0 or ti.random() < ti.exp(-dE / T):
                    self.spins[i, j] = -self.spins[i, j]

    @ti.kernel
    def taichi_monte_carlo_step(self):
        grid = self.spins.shape[0]
        T = self.temperature_field[None]
        ups = self.updates_per_step_field[None]

        ti.loop_config(serialize=True)
        for _ in range(ups):
            i = ti.cast(ti.floor(ti.random() * grid), ti.i32)
            j = ti.cast(ti.floor(ti.random() * grid), ti.i32)
            nb_sum = (self.spins[(i - 1) % grid, j] + self.spins[(i + 1) % grid, j] +
                      self.spins[i, (j - 1) % grid] + self.spins[i, (j + 1) % grid])
            dE = 2.0 * self.spins[i, j] * nb_sum
            if dE <= 0.0 or ti.random() < ti.exp(-dE / T):
                self.spins[i, j] = -self.spins[i, j]

    def cpu_wolff_step(self):
        spins_np = self.spins.to_numpy()
        size = self.size
        cluster_prob = 1.0 - np.exp(-2.0 / self.temperature)

        i0, j0 = np.random.randint(0, size, 2)
        cluster_sign = spins_np[i0, j0]
        cluster = set()
        stack = [(i0, j0)]

        while stack:
            i, j = stack.pop()
            if (i, j) in cluster:
                continue
            cluster.add((i, j))
            for ni, nj in [((i-1)%size, j), ((i+1)%size, j),
                           (i, (j-1)%size), (i, (j+1)%size)]:
                if (ni, nj) not in cluster and spins_np[ni, nj] == cluster_sign:
                    if np.random.random() < cluster_prob:
                        stack.append((ni, nj))

        for i, j in cluster:
            spins_np[i, j] *= -1
        self.spins.from_numpy(spins_np)

    @ti.kernel
    def _calc_observables(self):
        grid = self.spins.shape[0]
        mag_sum = 0.0
        eng_sum = 0.0
        for i, j in ti.ndrange(grid, grid):
            s = self.spins[i, j]
            mag_sum += ti.cast(s, ti.f32)
            nb = (self.spins[(i-1)%grid, j] + self.spins[(i+1)%grid, j] +
                  self.spins[i, (j-1)%grid] + self.spins[i, (j+1)%grid])
            eng_sum += -s * nb / 4.0
        N = grid * grid
        self._mag_out[None] = mag_sum / N
        self._eng_out[None] = eng_sum / N

    def calculate_observables(self):
        self._calc_observables()
        return self._mag_out[None], self._eng_out[None]

    def set_temperature(self, T):
        self.temperature = T
        self.temperature_field[None] = T

    def set_steps_per_frame(self, steps):
        self.steps_per_frame = steps

    def set_updates_per_step(self, ups):
        self.updates_per_step = ups
        self.updates_per_step_field[None] = ups

    def reset_spins(self):
        spins_np = np.random.choice([-1, 1], (self.size, self.size)).astype(np.int8)
        self.spins.from_numpy(spins_np)


# ── OpenGL 渲染组件 ─────────────────────────
class IsingModelGLWidget(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.grid_size = 1024
        self.sim = IsingModel(self.grid_size)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_model)
        self.timer.start(16)
        self.setFixedSize(680, 680)

        self.last_mask = 0
        self.texture_id = None
        self.texture_size = None
        self._sim_dirty = True
        self._measure_counter = 0
        self._measure_interval = 5

    def initializeGL(self):
        glEnable(GL_TEXTURE_2D)
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        for param in [GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER]:
            glTexParameteri(GL_TEXTURE_2D, param, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT)
        glLoadIdentity()
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        if self._sim_dirty:
            self.sim.update_texture()
            tex_data = self.sim.texture_field.to_numpy()
            if self.texture_size != self.grid_size:
                glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, self.grid_size, self.grid_size,
                             0, GL_LUMINANCE, GL_UNSIGNED_BYTE, tex_data)
                self.texture_size = self.grid_size
            else:
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.grid_size, self.grid_size,
                                GL_LUMINANCE, GL_UNSIGNED_BYTE, tex_data)
            self._sim_dirty = False
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(-1, -1)
        glTexCoord2f(1, 0); glVertex2f(1, -1)
        glTexCoord2f(1, 1); glVertex2f(1, 1)
        glTexCoord2f(0, 1); glVertex2f(-1, 1)
        glEnd()

    def set_grid_size(self, size):
        if size == self.grid_size:
            return
        T = self.sim.temperature
        paused = self.sim.is_paused
        wolff = self.sim.use_wolff
        checker = self.sim.use_checkerboard
        steps = self.sim.steps_per_frame

        self.sim = IsingModel(size)
        self.grid_size = size
        self.texture_size = None
        self._sim_dirty = True
        self._measure_counter = 0

        self.sim.set_temperature(T)
        self.sim.is_paused = paused
        self.sim.use_wolff = wolff
        self.sim.use_checkerboard = checker
        self.sim.steps_per_frame = steps

        if hasattr(self, 'updates_callback'):
            self.updates_callback(self.sim.updates_per_step)
        self.update()

    def update_model(self):
        if self.sim.is_paused:
            return
        for _ in range(self.sim.steps_per_frame):
            if self.sim.use_wolff:
                self.sim.cpu_wolff_step()
            else:
                if self.sim.use_checkerboard:
                    self.last_mask = 1 - self.last_mask
                    self.sim.taichi_checkerboard_step(self.last_mask)
                else:
                    self.sim.taichi_monte_carlo_step()

        self._sim_dirty = True
        self._measure_counter += 1
        if self._measure_counter >= self._measure_interval:
            self._measure_counter = 0
            mag, eng = self.sim.calculate_observables()
            if hasattr(self, 'data_callback'):
                self.data_callback(mag, eng)
        self.update()

    def set_data_callback(self, cb):
        self.data_callback = cb
    def set_updates_callback(self, cb):
        self.updates_callback = cb
    def set_temperature(self, T):
        self.sim.set_temperature(T)
    def set_steps_per_frame(self, steps):
        self.sim.set_steps_per_frame(steps)
    def set_updates_per_step(self, ups):
        self.sim.set_updates_per_step(ups)
    def set_use_checkerboard(self, val):
        self.sim.use_checkerboard = val
    def reset_spins(self):
        self.sim.reset_spins()
        self._sim_dirty = True
        self._measure_counter = 0
    def toggle_pause(self):
        self.sim.is_paused = not self.sim.is_paused
    def set_use_wolff(self, val):
        self.sim.use_wolff = val

    @property
    def is_paused(self):
        return self.sim.is_paused
    @property
    def updates_per_step(self):
        return self.sim.updates_per_step


# ── 主窗口 ──────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("二维伊辛模型 (Taichi + OpenGL)")
        self.setGeometry(50, 50, 1120, 720)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # ── 左侧控制面板 ──
        left = QWidget()
        left.setMaximumWidth(350)
        left_layout = QGridLayout(left)

        # 分辨率
        res_grp = QGroupBox("网格分辨率")
        res_vbox = QVBoxLayout(res_grp)
        self.grid_spin = QSpinBox()
        self.grid_spin.setRange(64, 2048)
        self.grid_spin.setValue(1024)
        self.grid_spin.valueChanged.connect(self._on_grid_changed)
        res_vbox.addWidget(self.grid_spin)
        preset_row = QHBoxLayout()
        for s in [512, 1024, 2048]:
            btn = QPushButton(str(s))
            btn.clicked.connect(lambda _, v=s: self.grid_spin.setValue(v))
            preset_row.addWidget(btn)
        res_vbox.addLayout(preset_row)
        left_layout.addWidget(res_grp, 0, 0)

        # 温度
        temp_grp = QGroupBox("温度控制")
        temp_vbox = QVBoxLayout(temp_grp)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.01, 10.0)
        self.temp_spin.setSingleStep(0.01)
        self.temp_spin.setDecimals(4)
        self.temp_spin.setValue(2.269)
        self.temp_spin.setKeyboardTracking(False)
        self.temp_spin.valueChanged.connect(self._on_temp_spin)
        temp_vbox.addWidget(self.temp_spin)

        self.temp_slider = CriticalTemperatureSlider(Qt.Horizontal)
        self.temp_slider.setMinimum(100)
        self.temp_slider.setMaximum(100000)
        self.temp_slider.setSingleStep(10)
        self.temp_slider.setPageStep(1000)
        self.temp_slider.setValue(int(2.269 * 10000))
        self.temp_slider.set_critical_value(2.269 * 10000)
        self.temp_slider.setToolTip("红色竖线标出二维伊辛模型的临界温度 T_c = 2.269")
        self.temp_slider.valueChanged.connect(self._on_temp_slider)
        temp_vbox.addWidget(self.temp_slider)

        self.temp_scale = CriticalTemperatureScale(self.temp_slider)
        temp_vbox.addWidget(self.temp_scale)

        self.temp_label = QLabel("当前 T = 2.2690  |  T/T_c = 1.00")
        temp_vbox.addWidget(self.temp_label)
        left_layout.addWidget(temp_grp, 1, 0, 1, 2)

        # 算法设置
        algo_grp = QGroupBox("算法设置")
        algo_vbox = QVBoxLayout(algo_grp)
        self.wolff_chk = QCheckBox("Wolff 算法")
        self.wolff_chk.toggled.connect(self._on_wolff_toggled)
        algo_vbox.addWidget(self.wolff_chk)
        self.checker_chk = QCheckBox("棋盘格优化")
        self.checker_chk.setChecked(True)
        self.checker_chk.toggled.connect(self._on_checker_toggled)
        algo_vbox.addWidget(self.checker_chk)
        self.perf_label = QLabel("性能: 棋盘格优化")
        algo_vbox.addWidget(self.perf_label)
        left_layout.addWidget(algo_grp, 0, 1)

        # 性能控制
        perf_grp = QGroupBox("性能控制")
        perf_vbox = QVBoxLayout(perf_grp)
        perf_vbox.addWidget(QLabel("每帧更新次数:"))
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 1000)
        self.steps_spin.setValue(1)
        self.steps_spin.valueChanged.connect(lambda v: self.gl_widget.set_steps_per_frame(v))
        perf_vbox.addWidget(self.steps_spin)

        perf_vbox.addWidget(QLabel("每次尝试次数:"))
        self.updates_spin = QSpinBox()
        self.updates_spin.setRange(1, 20000000)
        self.updates_spin.valueChanged.connect(lambda v: self.gl_widget.set_updates_per_step(v))
        perf_vbox.addWidget(self.updates_spin)
        left_layout.addWidget(perf_grp, 2, 0)

        # 状态控制
        ctrl_grp = QGroupBox("状态控制")
        ctrl_vbox = QVBoxLayout(ctrl_grp)
        row1 = QHBoxLayout()
        self.pause_btn = QPushButton("暂停")
        self.pause_btn.clicked.connect(self._toggle_pause)
        row1.addWidget(self.pause_btn)
        self.reset_btn = QPushButton("随机重置")
        self.reset_btn.clicked.connect(self._reset)
        row1.addWidget(self.reset_btn)
        ctrl_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        ferro_btn = QPushButton("铁磁")
        ferro_btn.clicked.connect(lambda: self._set_all_spins(1))
        row2.addWidget(ferro_btn)
        anti_btn = QPushButton("反铁磁")
        anti_btn.clicked.connect(self._set_antiferro)
        row2.addWidget(anti_btn)
        ctrl_vbox.addLayout(row2)
        left_layout.addWidget(ctrl_grp, 2, 1)

        # 序参量曲线
        self.order_widget = OrderParameterWidget()
        left_layout.addWidget(self.order_widget, 3, 0, 1, 2)

        # ── 右侧 OpenGL 视图 ──
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.gl_widget = IsingModelGLWidget()
        self.gl_widget.set_updates_callback(self._on_widget_updates_changed)
        self.gl_widget.set_data_callback(self.order_widget.add_data)
        right_layout.addWidget(self.gl_widget, 0, Qt.AlignTop | Qt.AlignHCenter)
        main_layout.addWidget(left)
        main_layout.addWidget(right, 1)

        # 初始同步
        self.updates_spin.setValue(self.gl_widget.updates_per_step)
        self.current_temp = 2.269

    # ── 内部辅助方法 ──
    def _set_temperature(self, T):
        self.current_temp = T
        self.gl_widget.set_temperature(T)
        ratio = T / 2.269
        self.temp_label.setText(f"当前 T = {T:.4f}  |  T/T_c = {ratio:.2f}")

    def _update_perf_label(self):
        if self.wolff_chk.isChecked():
            text = "性能: Wolff 算法"
        else:
            text = "性能: " + ("棋盘格优化" if self.checker_chk.isChecked() else "标准蒙特卡洛")
        self.perf_label.setText(text)

    # ── 信号槽 ──
    def _on_grid_changed(self, size):
        self.gl_widget.set_grid_size(size)
        self.order_widget.mag_history.clear()
        self.order_widget.eng_history.clear()
        self.order_widget.update()

    def _on_temp_spin(self, val):
        self._set_temperature(val)
        self.temp_slider.blockSignals(True)
        self.temp_slider.setValue(int(val * 10000))
        self.temp_slider.blockSignals(False)

    def _on_temp_slider(self, val):
        T = val / 10000.0
        self._set_temperature(T)
        self.temp_spin.blockSignals(True)
        self.temp_spin.setValue(T)
        self.temp_spin.blockSignals(False)

    def _on_wolff_toggled(self, checked):
        self.gl_widget.set_use_wolff(checked)
        self._update_perf_label()

    def _on_checker_toggled(self, checked):
        self.gl_widget.set_use_checkerboard(checked)
        if not self.wolff_chk.isChecked():
            self._update_perf_label()

    def _on_widget_updates_changed(self, val):
        self.updates_spin.setValue(val)

    def _toggle_pause(self):
        self.gl_widget.toggle_pause()
        self.pause_btn.setText("继续" if self.gl_widget.is_paused else "暂停")

    def _reset(self):
        self.gl_widget.reset_spins()
        self.order_widget.mag_history.clear()
        self.order_widget.eng_history.clear()
        self.order_widget.update()

    def _set_all_spins(self, val):
        arr = np.full((self.gl_widget.grid_size, self.gl_widget.grid_size), val, dtype=np.int8)
        self.gl_widget.sim.spins.from_numpy(arr)
        self.gl_widget._sim_dirty = True
        self.gl_widget.update()

    def _set_antiferro(self):
        sz = self.gl_widget.grid_size
        arr = np.ones((sz, sz), dtype=np.int8)
        arr[1::2, ::2] = -1
        arr[::2, 1::2] = -1
        self.gl_widget.sim.spins.from_numpy(arr)
        self.gl_widget._sim_dirty = True
        self.gl_widget.update()

    def closeEvent(self, event):
        self.gl_widget.timer.stop()
        event.accept()

if __name__ == "__main__":
    raise SystemExit(run_app(MainWindow, gl=True))
