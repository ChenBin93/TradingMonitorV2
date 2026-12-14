#!/usr/bin/env python3
"""斐波那契回调检测测试"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fib  # noqa: E402


def _frame(anchors, n=45):
    x = np.arange(n)
    px = np.interp(x, [a[0] for a in anchors], [a[1] for a in anchors])
    return pd.DataFrame({
        "open": px, "high": px + 0.4, "low": px - 0.4,
        "close": px, "volume": np.ones(n),
    })


def _atr(n=45):
    return np.ones(n)


def test_up_leg_band():
    df = _frame([(0, 105), (20, 100), (40, 120), (44, 109.5)])
    leg = fib.active_leg(df, _atr())
    assert leg is not None
    assert leg["dir"] == "up"
    assert abs(leg["start"] - 99.6) < 1e-6
    assert abs(leg["end"] - 120.4) < 1e-6
    assert abs(leg["retrace"] - 0.524) < 0.01
    assert leg["in_band"] is True
    assert abs(leg["levels"]["0.5"] - 110.0) < 1e-6
    assert abs(leg["levels"]["0.7"] - 105.84) < 1e-6
    assert leg["band"][0] < leg["band"][1]


def test_down_leg_band():
    df = _frame([(0, 115), (20, 120), (40, 100), (44, 111)])
    leg = fib.active_leg(df, _atr())
    assert leg is not None
    assert leg["dir"] == "down"
    assert leg["in_band"] is True
    assert abs(leg["levels"]["0.5"] - 110.0) < 1e-6


def test_broken_leg_returns_none():
    df = _frame([(0, 105), (20, 100), (40, 120), (44, 95)])
    assert fib.active_leg(df, _atr()) is None


def test_short_leg_ignored():
    df = _frame([(0, 100), (20, 100.2), (40, 101.5), (44, 101.0)])
    assert fib.active_leg(df, _atr()) is None


def test_tag_zones():
    df = _frame([(0, 105), (20, 100), (40, 120), (44, 109.5)])
    leg = fib.active_leg(df, _atr())
    zones = [
        {"bottom": 108.5, "top": 109.5},
        {"bottom": 118.0, "top": 119.0},
    ]
    fib.tag_zones(zones, leg, _atr())
    assert zones[0]["meta"]["fib_overlap"] is True
    assert zones[1]["meta"]["fib_overlap"] is False
