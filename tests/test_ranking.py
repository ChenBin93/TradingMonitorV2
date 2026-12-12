#!/usr/bin/env python3
"""推送评级选择测试 — _select_pushes (A 全推 / B 仅区内 / 多空限额)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402


def item(grade, score, bias="short", state="inside", universe=None):
    return {
        "score": {"grade": grade, "score": score},
        "background": {"bias": bias},
        "setup": {"main": {"state": state}},
        "universe": universe,
    }


def test_only_a_and_inside_b():
    w = {
        "A/USDT": item("A", 90, "short", "approaching"),
        "B1/USDT": item("B", 70, "short", "inside"),
        "B2/USDT": item("B", 68, "short", "approaching"),
        "C/USDT": item("C", 50, "short", "inside"),
        "D/USDT": item("D", 0, "short", "inside"),
    }
    got = {r["sym"] for r in main._select_pushes(w)}
    assert got == {"A/USDT", "B1/USDT"}


def test_per_side_cap():
    w = {f"S{i}": item("A", 90 - i, "short", "inside") for i in range(7)}
    w.update({f"L{i}": item("A", 80 - i, "long", "inside") for i in range(3)})
    got = main._select_pushes(w, max_per_side=2)
    assert sum(1 for r in got if r["bias"] == "short") == 2
    assert sum(1 for r in got if r["bias"] == "long") == 2
    # 分数最高的优先
    assert got[0]["sym"] == "S0"


def test_sort_by_grade_then_score():
    w = {"A1": item("A", 76), "B1": item("B", 74), "A2": item("A", 99)}
    got = [r["sym"] for r in main._select_pushes(w)]
    assert got == ["A2", "A1", "B1"]


def test_require_universe():
    w = {
        "IN/USDT": item("A", 90, "short", "inside", "short"),
        "OUT/USDT": item("A", 95, "short", "inside", None),
        "WRONG/USDT": item("A", 99, "long", "inside", "short"),
    }
    got = [r["sym"] for r in main._select_pushes(w, 5, require_universe=True)]
    assert got == ["IN/USDT"]


def test_filter_repeats_and_reason():
    row = {"sym": "A", "grade": "A", "score": 90, "bias": "short", "pa": {},
           "main": {"tf": "15M", "bottom": 100.0, "top": 101.0,
                    "state": "inside", "atr": 1.0},
           "item": {"warns": [{"level": "L2", "type": "触碰",
                               "price": 100.5}]}}
    st = {}
    out = main._filter_repeats([row], st, 1000, 0)
    assert len(out) == 1 and out[0]["reason"] == "首推"
    # 同样内容 → 不推
    assert main._filter_repeats([row], st, 2000, 0) == []
    # 状态变化 → 立即推并说明
    row2 = {**row, "main": {**row["main"], "state": "approaching"}}
    out = main._filter_repeats([row2], st, 2100, 0)
    assert len(out) == 1 and "状态" in out[0]["reason"]
    # 新 PA → 即使内容相同也推
    row3 = {**row, "pa": {"name": "看跌pin", "dir": "short",
                          "bar_ts": "t1"}}
    out = main._filter_repeats([row3], st, 2200, 0)
    assert len(out) == 1 and out[0]["reason"] == "PA 看跌pin"
    # 同一根 PA 不重复
    assert main._filter_repeats([row3], st, 2300, 0) == []
    # 反向 PA 不触发
    row4 = {**row, "pa": {"name": "看涨吞没", "dir": "long",
                          "bar_ts": "t2"}}
    assert main._filter_repeats([row4], st, 2400, 0) == []


def test_pa_cooldown():
    row = {"sym": "A", "grade": "A", "score": 90, "bias": "short", "pa": {},
           "main": {"tf": "15M", "bottom": 100.0, "top": 101.0,
                    "state": "inside", "atr": 1.0},
           "item": {"warns": [{"level": "L2", "type": "触碰",
                               "price": 100.5}]}}
    st = {}
    pa1 = {**row, "pa": {"name": "看跌pin", "dir": "short", "bar_ts": "t1"}}
    assert len(main._filter_repeats([pa1], st, 1000, 0, 900)) == 1
    # 下一根 PA, 但未到 15 分钟冷却 → 不推
    pa2 = {**row, "pa": {"name": "看跌pin", "dir": "short", "bar_ts": "t2"}}
    assert main._filter_repeats([pa2], st, 1300, 0, 900) == []
    # 冷却结束后再推
    assert len(main._filter_repeats([pa2], st, 2000, 0, 900)) == 1
