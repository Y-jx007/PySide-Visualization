from common.field_canvas import ArrayCanvas
from common.lab_window import LabWindow
from common.numpy_base import (np)
from common.qt_base import (ColorButton, FPSCounter, LabeledSlider, QCheckBox, QColor, QComboBox, QFormLayout,
                            QGroupBox, QHBoxLayout, QLabel, QLineF, QMainWindow, QPen, QPushButton, QScrollArea,
                            QSpinBox, QTimer, QVBoxLayout, QWidget, Qt, run_app)

# ==================== 预设库 ====================
# 运行时只读取 assets/data/conway_presets.npz；这里不含任何硬编码图案。
from dataclasses import dataclass

from common.paths import DATA_DIR

_PRESET_PATH = DATA_DIR / "conway_presets.npz"


@dataclass(frozen=True)
class LifePreset:
    key: str
    short: str
    name: str
    category: str
    period: str
    rows: tuple[str, ...]
    cells: int
    width: int
    height: int
    author: str
    description: str
    source: str

    @property
    def label(self) -> str:
        return f"{self.short}  ·  {self.period}"


def _load_presets():
    with np.load(_PRESET_PATH, allow_pickle=False) as data:
        keys = [str(v) for v in data["keys"]]
        shorts = [str(v) for v in data["shorts"]]
        names = [str(v) for v in data["names"]]
        categories = [str(v) for v in data["categories"]]
        periods = [str(v) for v in data["periods"]]
        authors = [str(v) for v in data["authors"]]
        descriptions = [str(v) for v in data["descriptions"]]
        sources = [str(v) for v in data["sources"]]
        order = tuple(str(v) for v in data["category_order"])
        label_keys = [str(v) for v in data["category_labels_keys"]]
        label_values = [str(v) for v in data["category_labels_values"]]
        default = str(data["default"][0])
        presets = {}
        for i, key in enumerate(keys):
            grid = np.asarray(data[f"preset_{key}"], dtype=bool)
            rows = tuple(
                "".join("O" if cell else "." for cell in row)
                for row in grid
            )
            presets[key] = LifePreset(
                key=key,
                short=shorts[i],
                name=names[i],
                category=categories[i],
                period=periods[i],
                rows=rows,
                cells=int(grid.sum()),
                width=grid.shape[1],
                height=grid.shape[0],
                author=authors[i],
                description=descriptions[i],
                source=sources[i],
            )
    return presets, order, dict(zip(label_keys, label_values)), default


PRESETS, CATEGORY_ORDER, CATEGORY_LABELS, DEFAULT_PRESET = _load_presets()


def presets_for(category: str | None = None):
    """Presets in archive order, optionally filtered by category."""
    if not category:
        return list(PRESETS.values())
    return [p for p in PRESETS.values() if p.category == category]


class LifeAutomaton:
    """稠密 numpy 网格上的生命游戏，边界环绕。"""

    STABLE_AGE = 12      # 连续存活这么多代 → 视为“稳定”
    DIE_FADE = 2         # 死亡后只保留这么多代“衰亡”色（要快，否则一片糊）

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=bool)
        self.generation = 0
        self.trail = np.zeros((height, width), dtype=np.float32)
        self.trail_decay = 0.90
        # 连续存活代数（存活细胞）与死亡后经过的代数（255 = 长期死亡/从未活）
        self.age = np.zeros((height, width), dtype=np.uint16)
        self.dead_age = np.full((height, width), 255, dtype=np.uint8)

    # ---------- 状态操作 ----------
    def clear(self):
        self.grid[:] = False
        self.trail[:] = 0.0
        self.age[:] = 0
        self.dead_age[:] = 255
        self.generation = 0

    def set_cell(self, x, y, state):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.grid[y, x] = bool(state)
            if state:
                self.age[y, x] = 0
                self.dead_age[y, x] = 0
            else:
                self.age[y, x] = 0
                self.dead_age[y, x] = 255

    def get_cell(self, x, y):
        if 0 <= x < self.width and 0 <= y < self.height:
            return 1 if self.grid[y, x] else 0
        return 0

    def toggle_cell(self, x, y):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.set_cell(x, y, not self.grid[y, x])

    def resize(self, width, height):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=bool)
        self.trail = np.zeros((height, width), dtype=np.float32)
        self.age = np.zeros((height, width), dtype=np.uint16)
        self.dead_age = np.full((height, width), 255, dtype=np.uint8)
        self.generation = 0

    def randomize(self, density=0.28, margin=0):
        h, w = self.grid.shape
        rnd = np.random.random((h, w)) < density
        mask = np.zeros((h, w), dtype=bool)
        mask[margin:h - margin, margin:w - margin] = True
        self.grid[:] = rnd & mask
        self.trail[self.grid] = 1.0
        self.age[:] = 0
        self.dead_age[:] = 255
        self.dead_age[self.grid] = 0
        self.generation = 0

    def place_pattern(self, rows, cx, cy):
        """把字符图案以 (cx, cy) 为中心放置，返回实际放置的细胞数。"""
        pat_h = len(rows)
        pat_w = max(len(r) for r in rows)
        x0 = cx - pat_w // 2
        y0 = cy - pat_h // 2
        count = 0
        for j, row in enumerate(rows):
            for i, ch in enumerate(row):
                if ch in ". ":
                    continue
                x, y = x0 + i, y0 + j
                if 0 <= x < self.width and 0 <= y < self.height:
                    self.grid[y, x] = True
                    self.age[y, x] = 0
                    self.dead_age[y, x] = 0
                    count += 1
        self.trail[self.grid] = 1.0
        return count

    # ---------- 演化 ----------
    def step(self):
        g = self.grid
        h, w = g.shape
        padded = np.pad(g, 1, mode="wrap")
        n = padded[0:h, 0:w].astype(np.uint8)
        n += padded[0:h, 1:w + 1]
        n += padded[0:h, 2:w + 2]
        n += padded[1:h + 1, 0:w]
        n += padded[1:h + 1, 2:w + 2]
        n += padded[2:h + 2, 0:w]
        n += padded[2:h + 2, 1:w + 1]
        n += padded[2:h + 2, 2:w + 2]
        alive = n == 3
        alive |= g & (n == 2)
        self.grid = alive
        self.generation += 1
        self.trail *= self.trail_decay
        self.trail[self.grid] = 1.0

        # 存活代数：新生的从 1 开始；死亡后清 0 并开始累计 dead_age
        self.age[self.grid] += 1
        self.age[~self.grid] = 0
        self.dead_age[self.grid] = 0
        dead = ~self.grid
        self.dead_age[dead] = np.minimum(
            self.dead_age[dead].astype(np.uint16) + 1, 255).astype(np.uint8)

    def classify(self):
        """按年龄把细胞分成 稳定 / 活跃 / 衰亡 三类掩码。"""
        stable = self.grid & (self.age >= self.STABLE_AGE)
        active = self.grid & (self.age < self.STABLE_AGE)
        dying = (~self.grid) & (self.dead_age <= self.DIE_FADE)
        return stable, active, dying

    def count_states(self):
        stable, active, dying = self.classify()
        return int(stable.sum()), int(active.sum()), int(dying.sum())

    @property
    def population(self):
        return int(self.grid.sum())


# ==================== 画布 ====================
class LifeCanvas(ArrayCanvas):
    """整块画布用一个缩放 QImage 绘制，单帧开销与细胞数无关。"""

    def __init__(self, automaton, cell_size=2, main_window=None):
        super().__init__(minimum=None, renderer=self._render_image, smooth=False)
        self.automaton = automaton
        self.cell_size = cell_size
        self.main_window = main_window
        self.setMouseTracking(True)
        self.draw_mode = 1
        self.drawing = False
        self.dragging = False
        self.last_drag_pos = None
        self.last_cell = None

        self.alive_color = QColor(0, 128, 255)
        self.dead_color = QColor(248, 248, 248)
        self.grid_color = QColor(226, 226, 226)
        # 状态着色：活跃=高饱和橙红，稳定=存活色（默认蓝），衰亡=中性灰快速淡出
        self.active_color = QColor(255, 87, 34)
        self.dying_color = QColor(184, 184, 184)
        self.color_mode = "mono"          # mono | trail | state
        self.show_grid = True
        self.show_trail = False
        self._lut = None
        self._state_luts_cache = None
        self._update_size()

    # ---------- 尺寸与图像 ----------
    def _update_size(self):
        self.setFixedSize(self.automaton.width * self.cell_size,
                          self.automaton.height * self.cell_size)

    def set_colors(self, alive, dead):
        self.alive_color = alive
        self.dead_color = dead
        self._lut = None
        self._state_luts_cache = None
        self.invalidate()

    def _build_lut(self):
        """256 级 LUT：把轨迹强度映射成颜色，避免每帧做浮点混合。"""
        lut = np.empty((256, 3), dtype=np.uint8)
        ar, ag, ab = self.alive_color.red(), self.alive_color.green(), self.alive_color.blue()
        dr, dg, db = self.dead_color.red(), self.dead_color.green(), self.dead_color.blue()
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
        lut[:, 0] = np.clip(dr + (ar - dr) * t[:, 0], 0, 255)
        lut[:, 1] = np.clip(dg + (ag - dg) * t[:, 0], 0, 255)
        lut[:, 2] = np.clip(db + (ab - db) * t[:, 0], 0, 255)
        self._lut = lut

    def _render_image(self):
        if self.color_mode == "state":
            return self._render_state()
        if self._lut is None:
            self._build_lut()
        if self.show_trail:
            idx = (np.clip(self.automaton.trail, 0, 1) * 255).astype(np.uint8)
        else:
            idx = np.where(self.automaton.grid, 255, 0).astype(np.uint8)
        return self._lut[idx]

    def set_paint_mode(self, mode):
        self.color_mode = mode
        self.show_trail = mode == "trail"
        self.invalidate()

    def _state_luts(self):
        """稳定/活跃按年龄、衰亡按死亡代数的颜色查表（颜色变化时重建）。"""
        if self._state_luts_cache is not None:
            return self._state_luts_cache
        n = self.automaton.STABLE_AGE
        active = np.array([self.active_color.red(), self.active_color.green(),
                           self.active_color.blue()], dtype=np.float32)
        stable = np.array([self.alive_color.red(), self.alive_color.green(),
                           self.alive_color.blue()], dtype=np.float32)
        dead = np.array([self.dead_color.red(), self.dead_color.green(),
                         self.dead_color.blue()], dtype=np.float32)
        dying = np.array([self.dying_color.red(), self.dying_color.green(),
                          self.dying_color.blue()], dtype=np.float32)

        # 年龄 → 颜色：前几代保持纯橙，接近 12 代才快速转蓝，避免中间色糊成一片
        t = ((np.arange(n + 1, dtype=np.float32) / n) ** 2.2)[:, None]
        alive_lut = (active + (stable - active) * t).astype(np.uint8)
        f = (1.0 - np.arange(self.automaton.DIE_FADE, dtype=np.float32)
             / self.automaton.DIE_FADE)[:, None]
        dying_lut = (dead + (dying - dead) * f).astype(np.uint8)
        self._state_luts_cache = (alive_lut, dying_lut)
        return self._state_luts_cache

    def _render_state(self):
        """稳定（老细胞，存活色）/ 活跃（新生，暖橙）/ 衰亡（刚死，渐隐）。"""
        a = self.automaton
        h, w = a.grid.shape
        alive_lut, dying_lut = self._state_luts()
        dead = np.array([self.dead_color.red(), self.dead_color.green(),
                         self.dead_color.blue()], dtype=np.uint8)

        img = np.empty((h, w, 3), dtype=np.uint8)
        img[...] = dead

        dying_mask = (~a.grid) & (a.dead_age <= a.DIE_FADE) & (a.dead_age > 0)
        if dying_mask.any():
            idx = np.clip(a.dead_age[dying_mask].astype(np.int32) - 1,
                          0, a.DIE_FADE - 1)
            img[dying_mask] = dying_lut[idx]

        alive_mask = a.grid
        if alive_mask.any():
            idx = np.minimum(a.age[alive_mask], a.STABLE_AGE)
            img[alive_mask] = alive_lut[idx]
        return img

    def paint_overlay(self, painter, rect):
        if self.show_grid and self.cell_size >= 6:
            self._draw_grid(painter, self.rect())

    def _draw_grid(self, painter, rect):
        cs = self.cell_size
        x0 = max(0, rect.left() // cs)
        x1 = min(self.automaton.width, rect.right() // cs + 1)
        y0 = max(0, rect.top() // cs)
        y1 = min(self.automaton.height, rect.bottom() // cs + 1)
        painter.setPen(QPen(self.grid_color, 1))
        lines = []
        for x in range(x0, x1 + 1):
            lines.append(QLineF(x * cs, y0 * cs, x * cs, y1 * cs))
        for y in range(y0, y1 + 1):
            lines.append(QLineF(x0 * cs, y * cs, x1 * cs, y * cs))
        painter.drawLines(lines)

    # ---------- 鼠标 ----------
    def _cell_at(self, pos):
        return pos.x() // self.cell_size, pos.y() // self.cell_size

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            x, y = self._cell_at(event.position().toPoint())
            self._paint_cell(x, y)
            self.last_cell = (x, y)
        elif event.button() == Qt.MiddleButton:
            self.dragging = True
            self.last_drag_pos = event.globalPosition().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.drawing:
            x, y = self._cell_at(event.position().toPoint())
            if self.last_cell and (x, y) != self.last_cell:
                self._paint_line(self.last_cell, (x, y))
                self.last_cell = (x, y)
            elif not self.last_cell:
                self._paint_cell(x, y)
                self.last_cell = (x, y)
        elif self.dragging and self.last_drag_pos:
            pos = event.globalPosition().toPoint()
            delta = pos - self.last_drag_pos
            if self.main_window:
                self.main_window.pan_view(delta.x(), delta.y())
            self.last_drag_pos = pos
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False
            self.last_cell = None
        elif event.button() == Qt.MiddleButton:
            self.dragging = False
            self.setCursor(Qt.ArrowCursor)

    def wheelEvent(self, event):
        if self.main_window:
            if event.angleDelta().y() > 0:
                self.main_window.zoom_by(1)
            else:
                self.main_window.zoom_by(-1)
        event.accept()

    def _paint_cell(self, x, y):
        if self.draw_mode == 1:
            self.automaton.set_cell(x, y, True)
        else:
            self.automaton.set_cell(x, y, False)
        self.invalidate()

    def _paint_line(self, start, end):
        x0, y0 = start
        x1, y1 = end
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            self._paint_cell(x0, y0)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy


# ==================== 主窗口 ====================
class MainWindow(LabWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("生命游戏 Conway's Game of Life")
        self.resize(1000, 720)
        self.setMinimumSize(1000, 720)

        self.grid_width = 400
        self.grid_height = 400
        self.cell_size = 2
        self.fps = 30
        self.automaton = LifeAutomaton(self.grid_width, self.grid_height)

        self.fps_counter = FPSCounter()

        self.init_ui()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_automaton)

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats)
        self.stats_timer.start(500)

        # 默认放高斯帕滑翔机枪，打开就能看到东西
        self.automaton.place_pattern(PRESETS[DEFAULT_PRESET].rows,
                                     self.grid_width // 2, self.grid_height // 2)
        self.canvas.invalidate()
        self.update_stats()

    # ---------- UI ----------
    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        panel = QWidget()
        panel.setFixedWidth(330)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setSpacing(6)
        panel_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = LifeCanvas(self.automaton, self.cell_size, self)

        self._build_preset_group(panel_layout)
        self._build_sim_group(panel_layout)
        self._build_display_group(panel_layout)
        self._build_grid_group(panel_layout)
        panel_layout.addStretch()

        root.addWidget(panel)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setFixedSize(640, 640)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet(
            "QScrollArea { border: none; background-color: #ffffff; }"
            "QScrollArea > QWidget > QWidget { background-color: #ffffff; }"
        )
        self.scroll_area.setWidget(self.canvas)
        root.addWidget(self.scroll_area)

        # 统计放到状态栏，面板留给操作
        self.lbl_status = QLabel("就绪")
        self.statusBar().addWidget(self.lbl_status, 1)
        self.lbl_generation = QLabel("代数 0")
        self.lbl_population = QLabel("存活 0")
        self.lbl_states = QLabel("稳定 0 · 活跃 0 · 衰亡 0")
        self.lbl_states.setVisible(False)
        self.lbl_fps = QLabel("帧率 –")
        for lbl in (self.lbl_generation, self.lbl_population, self.lbl_states,
                    self.lbl_fps):
            self.statusBar().addPermanentWidget(lbl)
        QTimer.singleShot(0, self._center_canvas)

    def _center_canvas(self):
        viewport = self.scroll_area.viewport()
        self.scroll_area.horizontalScrollBar().setValue(
            max(0, (self.canvas.width() - viewport.width()) // 2)
        )
        self.scroll_area.verticalScrollBar().setValue(
            max(0, (self.canvas.height() - viewport.height()) // 2)
        )

    def _build_preset_group(self, layout):
        group = QGroupBox("预设图案")
        vbox = QVBoxLayout(group)
        vbox.setSpacing(4)

        category_row = QHBoxLayout()
        category_row.setSpacing(4)
        category_row.addWidget(QLabel("类别"))
        self.preset_category_combo = QComboBox()
        self.preset_category_combo.addItem("全部", None)
        for category in CATEGORY_ORDER:
            label = CATEGORY_LABELS.get(category, category)
            self.preset_category_combo.addItem(label, category)
        category_row.addWidget(self.preset_category_combo, 1)
        vbox.addLayout(category_row)

        self.preset_combo = QComboBox()
        vbox.addWidget(self.preset_combo)

        self.preset_category_combo.currentIndexChanged.connect(self._refresh_preset_list)
        self.preset_combo.currentIndexChanged.connect(self._update_preset_tooltip)
        self._refresh_preset_list(select=DEFAULT_PRESET)

        row = QHBoxLayout()
        row.setSpacing(4)
        place_btn = QPushButton("放置到中心")
        place_btn.clicked.connect(self.place_preset)
        row.addWidget(place_btn, 1)
        vbox.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        rand_btn = QPushButton("随机")
        rand_btn.clicked.connect(self.random_fill)
        row2.addWidget(rand_btn)
        clear_btn = QPushButton("清空")
        clear_btn.clicked.connect(self.clear_grid)
        row2.addWidget(clear_btn)
        vbox.addLayout(row2)

        layout.addWidget(group)

    def _refresh_preset_list(self, *args, select=None):
        category = self.preset_category_combo.currentData()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for preset in presets_for(category):
            self.preset_combo.addItem(preset.label, preset.key)
        self.preset_combo.blockSignals(False)
        if self.preset_combo.count() == 0:
            self.preset_combo.setToolTip("")
            return
        index = self.preset_combo.findData(select) if select else 0
        self.preset_combo.setCurrentIndex(max(0, index))
        self._update_preset_tooltip()

    def _update_preset_tooltip(self, *args):
        preset = PRESETS.get(self.preset_combo.currentData())
        if preset is None:
            self.preset_combo.setToolTip("")
            return
        self.preset_combo.setToolTip(
            f"{preset.name}\n{preset.category} · {preset.period}\n"
            f"{preset.description}\n{preset.source}"
        )

    def _build_sim_group(self, layout):
        group = QGroupBox("模拟")
        vbox = QVBoxLayout(group)
        vbox.setSpacing(4)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.run_btn = QPushButton("开始")
        self.run_btn.clicked.connect(self.toggle_simulation)
        row.addWidget(self.run_btn, 1)
        step_btn = QPushButton("单步")
        step_btn.clicked.connect(self.single_step)
        row.addWidget(step_btn, 1)
        vbox.addLayout(row)

        form = QFormLayout()
        form.setSpacing(4)
        form.setContentsMargins(0, 0, 0, 0)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.speed_slider = LabeledSlider("", 1, 120, self.fps, value_width=34)
        self.speed_slider.valueChanged.connect(self.set_fps)
        form.addRow("速度", self.speed_slider)

        self.zoom_slider = LabeledSlider("", 1, 20, self.cell_size,
                                         formatter=lambda v: f"{v}px", value_width=34)
        self.zoom_slider.valueChanged.connect(self.set_zoom)
        form.addRow("缩放", self.zoom_slider)

        vbox.addLayout(form)
        layout.addWidget(group)

    def _build_display_group(self, layout):
        group = QGroupBox("显示")
        vbox = QVBoxLayout(group)
        vbox.setSpacing(4)

        self.grid_check = QCheckBox("网格线（缩放 ≥ 6px 时显示）")
        self.grid_check.setChecked(True)
        self.grid_check.toggled.connect(self.toggle_grid)
        vbox.addWidget(self.grid_check)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(QLabel("着色"))
        self.paint_combo = QComboBox()
        self.paint_combo.addItems(["单色", "残影轨迹", "状态：稳定/活跃/衰亡"])
        self.paint_combo.currentIndexChanged.connect(self.on_paint_mode)
        mode_row.addWidget(self.paint_combo, 1)
        vbox.addLayout(mode_row)

        self.legend_label = QLabel()
        self.legend_label.setTextFormat(Qt.RichText)
        self.legend_label.setStyleSheet("font-size: 11px; color: #6b6b66;")
        self.legend_label.setVisible(False)
        vbox.addWidget(self.legend_label)
        self._update_legend()

        color_row = QHBoxLayout()
        color_row.setSpacing(6)
        color_row.addWidget(QLabel("颜色"))
        self.alive_btn = ColorButton(self.canvas.alive_color)
        # 与 Lindenmayer 的色块标准一致：18×18
        self.alive_btn.setFixedSize(18, 18)
        self.alive_btn.colorChanged.connect(self.on_alive_color)
        color_row.addWidget(self.alive_btn)
        self.dead_btn = ColorButton(self.canvas.dead_color)
        self.dead_btn.setFixedSize(18, 18)
        self.dead_btn.colorChanged.connect(self.on_dead_color)
        color_row.addWidget(self.dead_btn)
        color_row.addStretch()
        vbox.addLayout(color_row)

        layout.addWidget(group)

    def _build_grid_group(self, layout):
        group = QGroupBox("网格")
        form = QFormLayout(group)
        form.setSpacing(4)
        form.setContentsMargins(6, 6, 6, 6)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.size_spin = QSpinBox()
        self.size_spin.setRange(50, 1000)
        self.size_spin.setSingleStep(50)
        self.size_spin.setValue(self.grid_width)
        self.size_spin.editingFinished.connect(self.apply_grid_size)
        form.addRow("边长", self.size_spin)

        tip_label = QLabel("滚轮缩放，中键拖动")
        tip_label.setStyleSheet("color: #888;")
        form.addRow("操作", tip_label)

        layout.addWidget(group)

    # ---------- 操作 ----------
    def place_preset(self):
        preset = PRESETS.get(self.preset_combo.currentData())
        if preset is None:
            return
        self.automaton.place_pattern(preset.rows,
                                     self.grid_width // 2, self.grid_height // 2)
        self.canvas.invalidate()
        self.update_stats()
        self.lbl_status.setText(f"已放置：{preset.name}")

    def random_fill(self):
        self.automaton.randomize(0.28)
        self.canvas.invalidate()
        self.update_stats()

    def clear_grid(self):
        self.automaton.clear()
        self.canvas.invalidate()
        self.update_stats()
        self.lbl_status.setText("网格已清除")

    def toggle_simulation(self):
        if self.timer.isActive():
            self.timer.stop()
            self.run_btn.setText("开始")
            self.lbl_status.setText("已暂停")
        else:
            self.timer.start(max(1, 1000 // self.fps))
            self.run_btn.setText("暂停")
            self.lbl_status.setText("运行中…")

    def single_step(self):
        self.automaton.step()
        self.canvas.invalidate()
        self.update_stats()

    def update_automaton(self):
        self.automaton.step()
        self.canvas.invalidate()
        fps = self.fps_counter.tick()
        if fps is not None:
            self.lbl_fps.setText(f"{fps:.0f}")

    def set_fps(self, value):
        self.fps = value
        if self.timer.isActive():
            self.timer.start(max(1, 1000 // value))

    def set_zoom(self, value):
        self._set_zoom_size(value)

    def zoom_by(self, delta):
        self._set_zoom_size(self.cell_size + delta)

    def _set_zoom_size(self, value):
        value = max(1, min(20, int(value)))
        if value == self.cell_size:
            self._apply_canvas_size()
            return
        self.cell_size = value
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(value)
        self.zoom_slider.blockSignals(False)
        self._apply_canvas_size()

    def _apply_canvas_size(self):
        # 保持视口中心不动
        viewport = self.scroll_area.viewport()
        hbar = self.scroll_area.horizontalScrollBar()
        vbar = self.scroll_area.verticalScrollBar()
        cx = (hbar.value() + viewport.width() / 2) / max(1, self.canvas.cell_size)
        cy = (vbar.value() + viewport.height() / 2) / max(1, self.canvas.cell_size)
        self.canvas.cell_size = self.cell_size
        self.canvas._update_size()
        self.canvas.invalidate()
        hbar.setValue(int(cx * self.cell_size - viewport.width() / 2))
        vbar.setValue(int(cy * self.cell_size - viewport.height() / 2))

    def toggle_grid(self, checked):
        self.canvas.show_grid = bool(checked)
        self.canvas.invalidate()

    def on_paint_mode(self, index):
        mode = ("mono", "trail", "state")[index]
        if mode != "trail":
            self.automaton.trail[:] = 0.0
        self.canvas.set_paint_mode(mode)
        self.legend_label.setVisible(mode == "state")
        self.lbl_states.setVisible(mode == "state")
        self._update_legend()
        self.update_stats()

    def _update_legend(self):
        alive = self.canvas.alive_color.name()
        active = self.canvas.active_color.name()
        dying = self.canvas.dying_color.name()
        self.legend_label.setText(
            f'<span style="color:{active}">■</span> 活跃（新生）&nbsp;'
            f'<span style="color:{alive}">■</span> 稳定（≥'
            f'{self.automaton.STABLE_AGE} 代）&nbsp;'
            f'<span style="color:{dying}">■</span> 衰亡（刚死亡）')

    def on_alive_color(self, color):
        self.canvas.set_colors(color, self.canvas.dead_color)
        self._update_legend()

    def on_dead_color(self, color):
        self.canvas.set_colors(self.canvas.alive_color, color)

    def apply_grid_size(self):
        size = self.size_spin.value()
        if size == self.grid_width:
            return
        self.grid_width = self.grid_height = size
        self.automaton.resize(size, size)
        self.canvas._update_size()
        self.canvas.invalidate()
        self.update_stats()
        self.lbl_status.setText(f"网格已重置为 {size}×{size}")

    def pan_view(self, dx, dy):
        hbar = self.scroll_area.horizontalScrollBar()
        vbar = self.scroll_area.verticalScrollBar()
        hbar.setValue(hbar.value() - dx)
        vbar.setValue(vbar.value() - dy)

    def update_stats(self):
        self.lbl_generation.setText(f"代数 {self.automaton.generation:,}")
        self.lbl_population.setText(f"存活 {self.automaton.population:,}")
        if self.canvas.color_mode == "state":
            stable, active, dying = self.automaton.count_states()
            self.lbl_states.setText(
                f"稳定 {stable:,} · 活跃 {active:,} · 衰亡 {dying:,}")

    def closeEvent(self, event):
        self.timer.stop()
        self.stats_timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    raise SystemExit(run_app(MainWindow))
