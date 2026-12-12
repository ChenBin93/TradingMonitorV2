#!/usr/bin/env python3
"""5M PA 检测测试"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pa import detect  # noqa: E402


def mk(rows):
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(rows), freq="5min"),
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows],
        "volume": [1.0] * len(rows),
    })


def atr(n, v=1.0):
    return np.full(n, v)


def test_bullish_engulfing():
    rows = [[100, 100.2, 98.9, 99.0]] * 7 + [
        [100.0, 100.1, 99.8, 99.0],   # 前一根阴线
        [98.8, 100.6, 98.7, 100.4],   # 吞没
    ]
    ev = detect(mk(rows), atr(len(rows)))
    assert ev["name"] == "看涨吞没" and ev["dir"] == "long"


def test_bearish_pin():
    rows = [[100, 100.1, 99.9, 100]] * 7 + [
        [100.0, 100.05, 99.95, 100.0],
        [100.0, 101.4, 99.9, 100.1],  # 长上影
    ]
    ev = detect(mk(rows), atr(len(rows)))
    assert ev["name"] == "看跌pin" and ev["dir"] == "short"


def test_micro_break():
    rows = [[100, 100.3, 99.8, 100]] * 8 + [
        [100.0, 100.9, 99.9, 100.8],  # 收在前高之上
    ]
    ev = detect(mk(rows), atr(len(rows)))
    assert ev["dir"] == "long" and ev["name"] in ("上破", "强收盘多")


def test_no_event():
    rows = [[100, 100.02, 99.98, 100.0]] * 9
    assert detect(mk(rows), atr(len(rows))) is None
