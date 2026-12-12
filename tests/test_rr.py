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
    main._attach_rr(setup, tfs, atr=2.0, atr_buf=0.5)
    m = setup["main"]
    # 止损 = 101 + 0.3*0.5 = 101.15; 风险 0.65; 空间 2.0
    assert abs(m["stop"] - 101.15) < 1e-9
    assert abs(m["target"] - 98.5) < 1e-9
    assert abs(m["rr"] - round(2.0 / 0.65, 2)) < 1e-9


def test_rr_fallback_target():
    zone = {"tf": "15M", "side": "support", "price": 99.5,
            "top": 100.0, "bottom": 99.0, "atr": 0.5}
    setup = {"main": dict(zone), "alternate": None}
    main._attach_rr(setup, {"1h": {"levels": []}, "4h": {}, "日线": {}},
                    atr=0.5, atr_buf=0.2)
    m = setup["main"]
    # 无目标 → 1.5*atr(zone)=0.75 → 100.25
    assert abs(m["target"] - 100.25) < 1e-9
    assert abs(m["stop"] - 98.94) < 1e-9
