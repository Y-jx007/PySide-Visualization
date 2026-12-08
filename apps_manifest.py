"""Single source of truth for the launcher gallery.

Each entry describes one standalone app.  The launcher runs every app in its own
process (see app_runner.py), so this module must stay import-safe: it only uses
the standard library.
"""

from __future__ import annotations

import json
from pathlib import Path

# Category display order.  Unknown categories are appended alphabetically.
CATEGORY_ORDER = ["Math", "Physics", "Fractals", "Cellular Automata", "Unpolished"]

# Internal keys stay English (paths/tests depend on them); only the launcher
# shows localized labels.  Chinese is much shorter in the vertical film tab.
CATEGORY_DISPLAY = {
    "Math": "数学",
    "Physics": "物理",
    "Fractals": "分形",
    "Cellular Automata": "元胞自动机",
    "Unpolished": "实验",
}


def category_display(name):
    return CATEGORY_DISPLAY.get(name, name)

# Categories that are not held to the same bar carry a note; the launcher tag,
# docs/APP_MATRIX.md and the README all repeat this same wording.
CATEGORY_NOTES = {
    "Unpolished": (
        "可能依赖额外数据或设备，接口与界面仍会变动，不承诺与其他分类同等的完善度"
    ),
}


def category_label(name):
    """Display name for a category, carrying its marker when it has one."""
    return f"{name} · 实验" if name in CATEGORY_NOTES else name


def category_note(name):
    """Explanation shown in tooltips and docs; empty for regular categories."""
    return CATEGORY_NOTES.get(name, "")

# Optional runtime dependencies: module -> install hint.
INSTALL_HINTS = {
    "torch": "pip install -r requirements-distill.txt",
    "cplot": "pip install cplot",
    "sounddevice": "pip install sounddevice",
}

APPS = [
    # ---------------- Math ----------------
    {
        "title": "Fourier",
        "description": "绘制图形并查看其傅里叶变换",
        "path": "Math/Fourier.py",
        "friendly": "二维傅里叶变换",
        "category": "Math",
    },
    {
        "title": "Arnold",
        "description": "可视化图像猫变换",
        "path": "Math/Arnold.py",
        "friendly": "猫变换",
        "category": "Math",
    },
    {
        "title": "Lloyd",
        "description": "用 Voronoi 图的 Lloyd 松弛过程模拟蜂巢结构的形成",
        "path": "Math/Lloyd.py",
        "friendly": "Lloyd松弛",
        "category": "Math",
    },
    {
        "title": "幅角图",
        "description": "在复平面上可视化复变函数",
        "path": "Math/Cplot.py",
        "friendly": "辐角图",
        "category": "Math",
        "requires": ["cplot"],
    },
    {
        "title": "旅商问题",
        "description": "使用遗传算法解决旅行商问题",
        "path": "Math/Traveler.py",
        "friendly": "旅行商问题遗传算法",
        "category": "Math",
    },
    {
        "title": "Lorenz",
        "description": "三维奇异吸引子可视化",
        "path": "Math/Lorenz.py",
        "friendly": "洛伦兹吸引子",
        "category": "Math",
    },
    {
        "title": "Christoffel",
        "description": "在曲面上实时拖动测地点，观察协变导数、场长起伏与 holonomy",
        "path": "Math/Connection.py",
        "friendly": "Christoffel 联络",
        "category": "Math",
    },
    {
        "title": "Grassé",
        "description": "黏菌/蚁群的信息素寻路：个体留下痕迹，痕迹反过来引导个体",
        "path": "Cellular Automata/Stigmergy.py",
        "friendly": "Grassé 黏菌网络",
        "category": "Cellular Automata",
    },
    {
        "title": "Jones",
        "description": "扭结不变量：Kauffman bracket、Jones 多项式、镜像手性",
        "path": "Math/Jones.py",
        "friendly": "Jones 扭结不变量",
        "category": "Math",
    },
    # ---------------- Physics ----------------
    {
        "title": "Nonlinear",
        "description": "非线性光学三合一：空间自聚焦 / 时间孤子 / 倍频与相位匹配",
        "path": "Physics/Nonlinear.py",
        "friendly": "非线性光学",
        "category": "Physics",
    },
    {
        "title": "Schrödinger",
        "description": "二维量子波包演化：SSFM 谱方法 / RK4 有限差分，可选 Dirichlet、Neumann 硬墙",
        "path": "Physics/Schrödinger.py",
        "friendly": "薛定谔方程",
        "category": "Physics",
    },
    {
        "title": "Turing",
        "description": "反应扩散系统模拟",
        "path": "Physics/Turing.py",
        "friendly": "反应扩散模型",
        "category": "Physics",
    },
    {
        "title": "Noise",
        "description": "环境噪声实时频谱、A 计权统计、1/f 斜率与长期规律",
        "path": "Physics/Noise.py",
        "friendly": "环境噪声分析",
        "category": "Unpolished",
        "requires": ["sounddevice", "matplotlib"],
    },
    {
        "title": "Reiter",
        "description": "Reiter 雪花生长模型，六重对称枝晶",
        "path": "Fractals/Snowflake.py",
        "friendly": "Reiter 雪花",
        "category": "Fractals",
    },
    {
        "title": "Euler–Bernoulli",
        "description": "横梁承重：有限元算弯曲应力，超强度即断裂",
        "path": "Physics/Beam.py",
        "friendly": "Euler–Bernoulli 梁",
        "category": "Physics",
    },
    {
        "title": "Liénard–Wiechert",
        "description": "推迟 Liénard-Wiechert 场：轫致分量（红）与同步分量（蓝）",
        "path": "Physics/Bremsstrahlung.py",
        "friendly": "Liénard–Wiechert 辐射",
        "category": "Physics",
    },
    {
        "title": "Kerr–Newman",
        "description": "Kerr–Newman 黑洞：电荷、自旋与吸积盘",
        "path": "Unpolished/Lensing.py",
        "friendly": "Kerr–Newman黑洞",
        "category": "Unpolished",
    },
    {
        "title": "Ising",
        "description": "模拟二维伊辛模型",
        "path": "Physics/Ising.py",
        "friendly": "二维伊辛模型",
        "category": "Physics",
    },
    {
        "title": "Maxwell",
        "description": "模拟气体分子速率分布",
        "path": "Physics/Maxwell.py",
        "friendly": "麦克斯韦分布律",
        "category": "Physics",
    },
    {
        "title": "Navier-Stokes",
        "description": "2D Q9 格子 Boltzmann 模拟卡门涡街",
        "path": "Physics/Navier-Stokes.py",
        "friendly": "Navier-Stokes方程",
        "category": "Physics",
    },
    # ---------------- Fractals ----------------
    {
        "title": "Quaternion Julia",
        "description": "三维 Julia 集可视化",
        "path": "Fractals/Quaternion Julia.py",
        "friendly": "三维Julia集",
        "category": "Fractals",
    },
    {
        "title": "Mandelbrot-Julia",
        "description": "复动力系统生成分形",
        "path": "Fractals/Mandelbrot.py",
        "friendly": "复动力系统",
        "category": "Fractals",
    },
    {
        "title": "Newton",
        "description": "牛顿迭代法生成分形",
        "path": "Fractals/Newton.py",
        "friendly": "牛顿迭代法分形",
        "category": "Fractals",
    },
    {
        "title": "Lindenmayer",
        "description": "林氏系统分形",
        "path": "Fractals/Lindenmayer.py",
        "friendly": "林氏系统",
        "category": "Fractals",
    },
    {
        "title": "Barnsley",
        "description": "迭代函数系统生成分形图案",
        "path": "Fractals/IFS.py",
        "friendly": "Barnsley 分形",
        "category": "Fractals",
    },
    {
        "title": "May",
        "description": "逻辑映射生成分形图案",
        "path": "Fractals/Logistic.py",
        "friendly": "May 逻辑映射",
        "category": "Fractals",
    },
    {
        "title": "DLA",
        "description": "扩散限制凝聚：随机游走粒子屏蔽生长，统计质量–半径维数",
        "path": "Fractals/DLA.py",
        "friendly": "DLA 扩散限制凝聚",
        "category": "Fractals",
    },
    # ---------------- Cellular Automata ----------------
    {
        "title": "Lenia",
        "description": "连续化元胞自动机",
        "path": "Cellular Automata/Lenia.py",
        "friendly": "连续生命游戏",
        "category": "Cellular Automata",
    },
    {
        "title": "Conway",
        "description": "生命游戏，含 32 个 LifeWiki 标准预设、分类筛选与残影轨迹",
        "path": "Cellular Automata/Conway.py",
        "friendly": "元胞自动机",
        "category": "Cellular Automata",
    },
    {
        "title": "Mordvintsev",
        "description": "神经网络元胞自动机",
        "path": "Cellular Automata/Distill.py",
        "friendly": "Mordvintsev 神经 CA",
        "category": "Cellular Automata",
        "requires": ["torch"],
    },
    {
        "title": "NaSch",
        "description": "Nagel–Schreckenberg 交通流：减速、随机刹车与空间–时间堵车波",
        "path": "Cellular Automata/NaSch.py",
        "friendly": "NaSch 交通流",
        "category": "Cellular Automata",
    },
    {
        "title": "BTW",
        "description": "Bak–Tang–Wiesenfeld 沙堆：自组织临界性与雪崩",
        "path": "Cellular Automata/Sandpile.py",
        "friendly": "BTW 沙堆",
        "category": "Cellular Automata",
    },
    # ---------------- Unpolished ----------------
    {
        "title": "Circulation",
        "description": "全球环流：解析气压 + 地形；真实模式看 2015–2024 月均风",
        "path": "Unpolished/Circulation.py",
        "friendly": "全球环流",
        "category": "Unpolished",
    },
    {
        "title": "Erosion",
        "description": "降雨侵蚀 + 两层土壤水/蒸散 + K_I/K_IC 龟裂",
        "path": "Unpolished/Erosion.py",
        "friendly": "水力侵蚀",
        "category": "Unpolished",
    },
    {
        "title": "Caustic",
        "description": "焦散/光线折射模拟",
        "path": "Unpolished/Caustic.py",
        "friendly": "焦散模拟",
        "category": "Unpolished",
    },
    {
        "title": "MPM2D",
        "description": "2D MLS-MPM 材料：固体 / 雪 / 液体 / 沙子，白底实验室界面",
        "path": "Unpolished/MPM2D.py",
        "friendly": "MPM 材料",
        "category": "Unpolished",
    },
    {
        "title": "Quasicrystal",
        "description": "二维准晶：平面波实空间 + 傅里叶衍射",
        "path": "Math/Quasicrystal.py",
        "friendly": "二维准晶",
        "category": "Math",
    },
    {
        "title": "Hooke",
        "description": "质点-弹簧网络：重力、阻尼与交互",
        "path": "Physics/Mass-Spring.py",
        "friendly": "Hooke 弹簧网络",
        "category": "Physics",
    },
    {
        "title": "Particle Lenia",
        "description": "粒子化 Lenia：两级环核 + 短程排斥",
        "path": "Cellular Automata/Particle Lenia.py",
        "friendly": "粒子化Lenia",
        "category": "Cellular Automata",
    },
    {
        "title": "KAM",
        "description": "Taichi 实时标准映射 + 行星轨道 + 太阳–木星 CRTBP Poincaré 截面",
        "path": "Physics/KAM.py",
        "friendly": "KAM环面",
        "category": "Unpolished",
    },
    {
        "title": "Diffusion",
        "description": "二维扩散模型：时间条件 MLP、DDPM/DDIM、生成轨迹与损失",
        "path": "Unpolished/Diffusion.py",
        "friendly": "二维扩散模型",
        "category": "Unpolished",
        "requires": ["torch"],
    },
]


def thumbnail_name(module_path):
    """Canonical launcher cover name for an app path."""
    return Path(str(module_path)).stem + ".png"


def thumbnail_path(module_path, root=None):
    base = Path(root) if root else Path(__file__).resolve().parent
    return base / "assets" / "thumbnails" / thumbnail_name(module_path)


def build_launcher_layout():
    """Fallback layout for a fresh install.

    Once runtime/launcher_layout.json exists it is user-owned; dragging cards
    is authoritative and sync tools must not rewrite their order.
    """
    categories = []
    seen = set()
    for category in CATEGORY_ORDER:
        paths = [app["path"] for app in APPS if app["category"] == category]
        if paths:
            categories.append({"name": category, "apps": paths})
            seen.add(category)
    for category in sorted({app["category"] for app in APPS} - seen):
        paths = [app["path"] for app in APPS if app["category"] == category]
        categories.append({"name": category, "apps": paths})
    return {"version": 1, "categories": categories}


def app_matrix_markdown():
    """Generate docs/APP_MATRIX.md from the same registry."""
    lines = [
        "# 应用矩阵",
        "",
        "> 此文件由 python tools/sync_registry.py 从 apps_manifest.py 自动生成，请勿手改。",
        "",
    ]
    for name in CATEGORY_ORDER:
        note = category_note(name)
        if note:
            lines.append(f"> **{category_label(name)}**：{note}")
            lines.append("")
    lines.extend([
        "| 应用 | 分类 | 路径 | 说明 |",
        "| --- | --- | --- | --- |",
    ])
    for app in APPS:
        title = str(app["title"]).replace("|", "\\|")
        description = str(app["description"]).replace("|", "\\|")
        category = category_label(app["category"]).replace("|", "\\|")
        lines.append(
            f"| **{title}** | {category} | {app['path']} | {description} |"
        )
    lines.append("")
    return "\n".join(lines)


def generated_payloads(root=None):
    base = Path(root) if root else Path(__file__).resolve().parent
    matrix_path = base / "docs" / "APP_MATRIX.md"
    return {matrix_path: app_matrix_markdown()}


def write_generated(root=None):
    """Regenerate the docs matrix; the user-owned layout is never rewritten."""
    changed = []
    for path, content in generated_payloads(root).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if old != content:
            path.write_text(content, encoding="utf-8")
            changed.append(path)
    return changed

