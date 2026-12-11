#!/usr/bin/env python3
"""setup_model.py 单元测试 — 区域合并 / 主备选 / 纯反应位规则"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import setup_model as sm  # noqa: E402


def z(side, bottom, top, sources, atr=1.0, touch=2, age=5):
    return {"tf": "1H", "top": top, "bottom": bottom, "side": side,
            "sources": sources, "touch": touch, "age": age,
            "atr": atr, "price": (top + bottom) / 2, "label": "x"}


def test_merge_overlapping_zones():
    a = z("resistance", 100, 102, ["OB"])
    b = z("resistance", 101, 103, ["swing"])
    out = sm.merge([a, b])
    assert len(out) == 1
    assert out[0]["bottom"] == 100 and out[0]["top"] == 103
    assert set(out[0]["sources"]) == {"OB", "swing"}


def test_pure_reaction_not_main_when_structure_exists():
    react = z("resistance", 100.5, 101.5, ["reaction"], touch=2)
    strong = z("resistance", 102, 103, ["swing", "OB"])
    out = sm.select([react, strong], [], "short", 100.0)
    assert out["main"] is not None
    assert out["main"]["sources"] == ["swing", "OB"]
    # 纯反应位仍可在候选里, 但不做主区域
    assert any(c["sources"] == ["reaction"] for c in out["candidates"])


def test_pure_reaction_can_be_main_if_no_structure():
    react = z("resistance", 100.5, 101.5, ["reaction"], touch=2)
    out = sm.select([react], [], "short", 100.0)
    assert out["main"] is not None
    assert out["main"]["sources"] == ["reaction"]


def test_distance_first_then_quality():
    near = z("resistance", 100.5, 101.0, ["swing", "reaction"])
    far = z("resistance", 102.0, 102.5, ["swing", "OB"])
    out = sm.select([near, far], [], "short", 100.0)
    assert out["main"]["bottom"] == 100.5
    assert out["alternate"]["bottom"] == 102.0
