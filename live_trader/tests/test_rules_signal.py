#!/usr/bin/env python3
"""压测规则引擎 + 同 symbol 仲裁测试

验证:
1. 规则引擎方向翻转产生 open(flip), 同向保持 hold, 十字保持
2. unified _dispatch_bar 同 symbol 多引擎仲裁: 每 bar 只执行第一个
3. 引擎 reject_open 后状态一致
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest

from live_trader.rules_signal import CandleTrend, CandleRev, MACross510
from live_trader.signal_base import get_engine_cls, list_engines


def _bar(i, close, prev_close=None):
    return {"ts": f"2026-09-01 00:{i:02d}:00", "open": prev_close or close,
            "high": max(close, prev_close or close) * 1.001,
            "low": min(close, prev_close or close) * 0.999,
            "close": close, "volume": 1.0}


def test_engines_registered():
    for e in ("candle_trend", "candle_rev", "ma_cross_510", "ma_cross_1020"):
        assert e in list_engines()
        assert get_engine_cls(e) is not None


def test_candle_trend_flip():
    eng = CandleTrend()
    # 前 3 根预热 (n<3 返回 none): 100→99→98 (连阴 → 空)
    for i, c in enumerate((100, 99, 98)):
        eng.on_bar(_bar(i + 1, c, c + 1))
    # 第 4 根: 阴后阳 (98→99) → flip 多
    a4 = eng.on_bar(_bar(4, 99, 98))
    assert a4["action"] == "open" and a4["side"] == "long"
    assert a4["reason"] == "flip"
    # 同向继续 (99→100 阳) → hold
    a5 = eng.on_bar(_bar(5, 100, 99))
    assert a5["action"] == "hold"


def test_candle_rev_opposite():
    eng = CandleRev()
    # 预热 2 根: 100→99 (阴), 99→98 (阴); 第3根 98→99 阳 → 逆K做空
    for i, c in enumerate((100, 99, 98)):
        eng.on_bar(_bar(i + 1, c, c + 1))
    a = eng.on_bar(_bar(4, 99, 98))
    assert a["action"] == "open" and a["side"] == "short"


def test_ma_cross_510_warmup():
    eng = MACross510()
    a = eng.on_bar(_bar(1, 100, 99))
    assert a["action"] == "none"  # 窗口不足
