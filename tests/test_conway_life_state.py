# -*- coding: utf-8 -*-
"""生命游戏的年龄追踪（稳定 / 活跃 / 衰亡 着色的数据基础）。"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


def load_module():
    path = ROOT / "apps" / "Cellular Automata" / "Conway.py"
    spec = importlib.util.spec_from_file_location("conway_state", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


conway = load_module()
LifeAutomaton = conway.LifeAutomaton


def block_automaton(size=16):
    auto = LifeAutomaton(size, size)
    auto.place_pattern(["OO", "OO"], size // 2, size // 2)
    return auto


def test_block_turns_stable():
    auto = block_automaton()
    for _ in range(20):
        auto.step()
    assert auto.population == 4
    stable, active, dying = auto.count_states()
    assert (stable, active, dying) == (4, 0, 0)
    assert int(auto.age[auto.grid].min()) >= 20


def test_blinker_stays_active():
    auto = LifeAutomaton(16, 16)
    auto.place_pattern(["OOO"], 8, 8)
    auto.step()                                 # 横闪 → 竖闪
    stable, active, dying = auto.count_states()
    assert (stable, active) == (0, 3)          # 每一代都是新细胞
    assert dying == 2                           # 只有两端刚死，中间那个继续存活
    assert int(auto.age[auto.grid].max()) == 1


def test_dying_cells_fade_out():
    auto = LifeAutomaton(16, 16)
    auto.set_cell(8, 8, True)
    auto.step()                                 # 孤独死亡
    assert not auto.grid[8, 8]
    assert int(auto.dead_age[8, 8]) == 1
    _, _, dying = auto.count_states()
    assert dying == 1
    for _ in range(LifeAutomaton.DIE_FADE + 1):
        auto.step()
    _, _, dying = auto.count_states()
    assert dying == 0
    assert int(auto.dead_age[8, 8]) > LifeAutomaton.DIE_FADE


def test_manual_edits_reset_state():
    auto = LifeAutomaton(16, 16)
    auto.set_cell(4, 4, True)
    assert int(auto.age[4, 4]) == 0
    assert int(auto.dead_age[4, 4]) == 0
    auto.toggle_cell(4, 4)
    assert not auto.grid[4, 4]
    assert int(auto.dead_age[4, 4]) == 255      # 手动擦除不算衰亡
    auto.clear()
    assert int(auto.dead_age.max()) == 255
    assert int(auto.age.max()) == 0


def test_randomize_marks_cells_newborn():
    np.random.seed(0)
    auto = LifeAutomaton(32, 32)
    auto.randomize(0.3)
    assert auto.grid.any()
    assert int(auto.age.max()) == 0
    assert int(auto.dead_age[auto.grid].max()) == 0
    assert int(auto.dead_age[~auto.grid].max()) == 255
