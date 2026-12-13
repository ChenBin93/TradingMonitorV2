#!/usr/bin/env python3
"""RR 计算测试 — 止损统一用 15M ATR, 目标取最近反向位"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402


def test_rr_uses_atr_buf_for_stop():
    zone = {"tf": "1H", "side": "resistance", "price": 100.5,
            "top": 101.0, "bottom": 100.0, "atr": 2.0}
    setup = {"main": dict(zone), "alternate": None}
    tfs = {"1h": {"levels": [SimpleNamespace(price=98.5)]},
           "4h": {}, "日线": {}}
    main._attach_rr(setup, tfs, atr=2.0, atr_buf=0.5,
                    atr_by_tf={"1H": 2.0})
    m = setup["main"]
    # 1H 区域: 缓冲 0.5×ATR1H = 1.0 → 止损 102.0; 风险 1.5
    assert abs(m["stop"] - 102.0) < 1e-9
    assert abs(m["target"] - 98.5) < 1e-9
    assert abs(m["rr"] - round(2.0 / 1.5, 2)) < 1e-9


def test_rr_fallback_target():
    zone = {"tf": "15M", "side": "support", "price": 99.5,
            "top": 100.0, "bottom": 99.0, "atr": 0.5}
    setup = {"main": dict(zone), "alternate": None}
    main._attach_rr(setup, {"1h": {"levels": []}, "4h": {}, "日线": {}},
                    atr=0.5, atr_buf=0.2, atr_by_tf={"15M": 0.2})
    m = setup["main"]
    # 无目标 → 1.5*atr(zone)=0.75 → 100.25
    assert abs(m["target"] - 100.25) < 1e-9
    assert abs(m["stop"] - 98.9) < 1e-9


def _pool(prices):
    return {"levels": [SimpleNamespace(price=p) for p in prices],
            "zones": []}


def test_target_matches_zone_timeframe():
    zone = {"tf": "1H", "side": "resistance", "price": 100.5,
            "top": 101.0, "bottom": 100.0, "atr": 2.0}
    setup = {"main": dict(zone), "alternate": None}
    pools = {"1H": _pool([98.5]), "4H": _pool([95.0]),
             "日线": _pool([90.0])}
    main._attach_rr(setup, {}, atr=2.0, atr_buf=0.5, pools=pools)
    m = setup["main"]
    assert m["target"] == 98.5 and m["target_tf"] == "1H"
    assert m["ext_target"] == 95.0 and m["ext_tf"] == "4H"


def test_15m_zone_uses_15m_target():
    zone = {"tf": "15M", "side": "resistance", "price": 100.5,
            "top": 101.0, "bottom": 100.0, "atr": 0.4}
    setup = {"main": dict(zone), "alternate": None}
    pools = {"15M": _pool([99.2]), "1H": _pool([98.5]),
             "4H": _pool([95.0])}
    main._attach_rr(setup, {}, atr=0.4, atr_buf=0.2, pools=pools)
    m = setup["main"]
    assert m["target"] == 99.2 and m["target_tf"] == "15M"
    assert m["ext_target"] == 98.5 and m["ext_tf"] == "1H"


def test_fallback_to_larger_timeframe():
    zone = {"tf": "1H", "side": "support", "price": 99.5,
            "top": 100.0, "bottom": 99.0, "atr": 1.0}
    setup = {"main": dict(zone), "alternate": None}
    pools = {"1H": _pool([]), "4H": _pool([102.0])}
    main._attach_rr(setup, {}, atr=1.0, atr_buf=0.5, pools=pools)
    m = setup["main"]
    assert m["target"] == 102.0 and m["target_tf"] == "4H"
    assert m["ext_target"] is None


def test_eta_bars():
    mz = {"price": 100.0, "target": 103.0, "atr": 1.0}
    assert main._eta_bars(mz) == 9          # 0.9×3²+1
    assert main._eta_bars({"price": 1, "target": 1, "atr": 1}) == 1
    assert main._eta_bars({}) is None


def test_eta_hours_and_downgrade():
    mz = {"price": 100.0, "target": 102.0, "atr": 1.0,
          "eta_tf": "1H", "target_tf": "1H"}
    # d=2 → 0.9*4+1=4.6→5 根 → 5 小时
    assert main._eta_bars(mz) == 5
    assert main._eta_hours(mz) == 5.0
    mz15 = {**mz, "eta_tf": "15M", "target_tf": "15M"}
    assert main._eta_hours(mz15) == 1.25



def test_swings():
    mz = {"price": 100.0, "target": 105.0, "atr": 1.0}
    assert main._swings(mz) == 2.0      # 5 ATR / 2.5
    assert main._swings({"price": 100, "target": 100, "atr": 1}) == 0.0
