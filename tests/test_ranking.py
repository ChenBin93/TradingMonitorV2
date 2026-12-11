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
