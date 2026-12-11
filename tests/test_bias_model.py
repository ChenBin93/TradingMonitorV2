#!/usr/bin/env python3
"""bias_model.py 单元测试 — 结构趋势 / 区域状态 / 背景决策"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bias_model as bm  # noqa: E402


def mk(rows, freq="1h"):
    a = np.asarray(rows, float)
    idx = pd.date_range("2026-01-01", periods=len(a), freq=freq)
    return pd.DataFrame({
        "timestamp": idx,
        "open": a[:, 0], "high": a[:, 1], "low": a[:, 2],
        "close": a[:, 3], "volume": a[:, 4] if a.shape[1] > 4 else np.ones(len(a)),
    })


def _trend_rows(up=True):
    # 构造 HH/HL 或 LH/LL 的 zigzag, k=2 可确认
    rows = [[100, 100.5, 99.5, 100] for _ in range(10)]
    if up:
        rows += [
            [100, 101.0, 99.5, 100.5],   # 10
            [100.5, 102.0, 100.0, 101.5],  # 11
            [101.5, 101.8, 99.0, 100.0],   # 12 low
            [100.0, 101.5, 99.8, 101.0],   # 13
            [101.0, 103.0, 100.8, 102.5],  # 14 high
            [102.5, 102.8, 100.5, 101.0],  # 15
            [101.0, 101.5, 99.8, 100.5],   # 16 low
            [100.5, 102.0, 100.2, 101.8],  # 17
            [101.8, 105.0, 101.5, 104.0],  # 18 high
            [104.0, 104.5, 102.5, 103.0],  # 19
            [103.0, 103.5, 101.0, 102.0],  # 20 low
            [102.0, 103.0, 101.8, 102.8],  # 21
            [102.8, 104.0, 102.5, 103.5],  # 22
        ]
    else:
        rows += [
            [100, 100.5, 99.0, 99.5],
            [99.5, 100.0, 98.0, 98.5],
            [98.5, 100.0, 98.2, 99.0],
            [99.0, 100.2, 98.8, 99.8],
            [99.8, 100.0, 97.0, 97.5],
            [97.5, 98.0, 96.5, 97.0],
            [97.0, 98.5, 96.8, 97.8],
            [97.8, 99.0, 97.5, 98.5],
            [98.5, 99.0, 95.0, 95.5],
            [95.5, 96.0, 94.5, 95.0],
            [95.0, 96.5, 94.8, 95.8],
            [95.8, 97.0, 95.5, 96.5],
            [96.5, 97.0, 95.0, 95.5],
        ]
    return rows


def test_structure_trend_up_down():
    up = bm.structure_trend(mk(_trend_rows(True)))
    assert up["direction"] == "up"
    down = bm.structure_trend(mk(_trend_rows(False)))
    assert down["direction"] == "down"


def test_zone_state():
    zones = [{"top": 100.0, "bottom": 98.0, "side": "support",
              "kind": "swing"}]
    assert bm.zone_state(99.0, zones, 1.0, "4H")["state"] == "inside"
    assert bm.zone_state(100.5, zones, 1.0, "4H")["state"] == "approaching"
    assert bm.zone_state(97.0, zones, 1.0, "4H")["state"] == "broken"
    assert bm.zone_state(110.0, zones, 1.0, "4H")["state"] == "outside"


def test_background_outside_follows_1h():
    df1 = mk(_trend_rows(True))
    df4 = mk(_trend_rows(False), freq="4h")
    daily = mk(_trend_rows(False), freq="D")
    bg = bm.background(df1, df4, daily, [], [], 1.0, 1.0, 1.0)
    assert bg["1h_trend"]["direction"] == "up"
    assert bg["bias"] == "long"
    assert bg["bias_source"] == "1H"
    assert bg["decision"] == "1H_continuation"


def test_background_inside_htf_watch():
    df1 = mk(_trend_rows(True))
    df4 = mk(_trend_rows(False), freq="4h")
    daily = mk(_trend_rows(False), freq="D")
    px = float(df1["close"].iloc[-1])
    zones4 = [{"top": px + 1.0, "bottom": px - 1.0,
               "side": "support", "kind": "swing+OB"}]
    bg = bm.background(df1, df4, daily, zones4, [], 1.0, 1.0, 1.0)
    assert bg["zone"]["state"] == "inside"
    # 4H 有方向: 战略方向顺 4H; 1H 逆 4H, 未反转 -> watch
    assert bg["bias"] == "short"
    assert bg["bias_source"] == "4H"
    assert bg["decision"] == "HTF_watch"


def test_background_4h_range_uses_1d():
    df1 = mk(_trend_rows(False))
    df4 = mk([[100, 100.5, 99.5, 100] for _ in range(25)], freq="4h")
    daily = mk(_trend_rows(False), freq="D")
    px = float(df1["close"].iloc[-1])
    zones4 = [{"top": px + 1.0, "bottom": px - 1.0,
               "side": "support", "kind": "swing"}]
    bg = bm.background(df1, df4, daily, zones4, [], 1.0, 1.0, 1.0)
    assert bg["4h_trend"]["direction"] == "range"
    assert bg["1d_trend"]["direction"] == "down"
    # 4H 中性 -> 顺 1D; 1H 已同向 -> aligned
    assert bg["bias"] == "short"
    assert bg["bias_source"] == "1D"
    assert bg["decision"] == "HTF_aligned"
