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


def w(side, price, level="L2"):
    return {"side": side, "price": price, "level": level, "tf": "1h",
            "type": "接近", "desc": "x"}


def _setup(state_main="approaching"):
    main = {"tf": "1H", "bottom": 100.0, "top": 101.0, "side": "resistance",
            "state": state_main, "dist_atr": 0.4}
    return {"main": main, "alternate": None, "candidates": []}


def test_filter_warns_matches_bias_side():
    kept, dropped = sm.filter_warns(
        [w("resistance", 100.5), w("support", 99.0)],
        "short", _setup(), 1.0, {})
    assert len(kept) == 1 and kept[0]["price"] == 100.5
    assert dropped == 1


def test_filter_warns_requires_zone_proximity():
    kept, dropped = sm.filter_warns(
        [w("resistance", 110.0), w("resistance", 100.5)],
        "short", _setup(), 1.0, {"max_dist_atr": 0.6})
    assert [x["price"] for x in kept] == [100.5]
    assert dropped == 1


def test_filter_warns_drops_when_zone_armed():
    kept, dropped = sm.filter_warns(
        [w("resistance", 100.5)], "short", _setup("armed"), 1.0, {})
    assert kept == [] and dropped == 1


def test_filter_warns_keeps_l3():
    kept, _ = sm.filter_warns(
        [w("support", 90.0, "L3")], "short", _setup(), 1.0, {"keep_l3": True})
    assert len(kept) == 1


def test_filter_warns_no_bias_drops_all():
    kept, dropped = sm.filter_warns(
        [w("resistance", 100.5)], None, _setup(), 1.0, {})
    assert kept == [] and dropped == 1


def test_filter_warns_neutral_keeps_only_break():
    kept, dropped = sm.filter_warns(
        [w("resistance", 100.5), w("support", 90.0, "L3")],
        "neutral", _setup(), 1.0, {})
    assert [x["level"] for x in kept] == ["L3"]
    assert dropped == 1


def test_filter_warns_drops_stateless_events():
    ww = {"side": None, "price": None, "level": "L1", "type": "布林",
          "tf": "4h", "desc": "接近布林下轨"}
    kept, dropped = sm.filter_warns([ww], "short", _setup(), 1.0, {})
    assert kept == [] and dropped == 1


def _bg(bias="short", src="1D", dec="HTF_aligned", trends=("down",)*3):
    return {"bias": bias, "bias_source": src, "decision": dec,
            "1h_trend": {"direction": trends[0]},
            "4h_trend": {"direction": trends[1]},
            "1d_trend": {"direction": trends[2]}}


def _mstate(state="inside", dist=0.0, rr=3.0, quality=4.0, age=5):
    z = dict(_setup("approaching")["main"])
    z.update({"state": state, "dist_atr": dist, "rr": rr,
              "quality": quality, "age": age, "label": "结构+OB"})
    return {"main": z, "alternate": None, "candidates": []}


def test_score_grade_a():
    out = sm.score(_bg(), _mstate())
    assert out["grade"] == "A" and out["score"] >= 75
    assert "三周期同向" in out["reasons"] and "区内" in out["reasons"]


def test_score_armed_is_low_loc():
    out = sm.score(_bg(), _mstate(state="armed", dist=3.0))
    assert out["parts"]["loc"] == 0.0
    assert out["grade"] == "C"


def test_score_no_setup_is_d():
    assert sm.score({}, {})["grade"] == "D"
    assert sm.score(_bg(bias="neutral"), _mstate())["grade"] == "D"


def test_rr_ratio():
    assert sm.rr_ratio(100, 102, 94) == 3.0
    assert sm.rr_ratio(100, 100, 94) is None


def test_score_bad_rr_capped_b():
    out = sm.score(_bg(), _mstate(rr=0.8))
    assert out["grade"] == "B"
    out2 = sm.score(_bg(), _mstate(rr=0.3))
    assert out2["grade"] == "C"


def test_from_smc_fib_overlap_tag():
    zones = [{"kind": "OB", "side": "bullish", "top": 110.0,
              "bottom": 108.0, "status": "fresh", "touch_count": 1,
              "age": 2, "label": "OB",
              "meta": {"fib_overlap": True}}]
    out = sm.from_smc(zones, "1H", 1.0, 109.0)
    assert len(out) == 1
    assert out[0]["fib_overlap"] is True
    assert out[0]["label"].endswith("+FIB")


def test_merge_keeps_fib_overlap():
    a = z("resistance", 100, 102, ["OB"])
    b = z("resistance", 101, 103, ["swing"])
    a["fib_overlap"] = True
    b["fib_overlap"] = False
    merged = sm.merge([a, b])
    assert merged[0]["fib_overlap"] is True
