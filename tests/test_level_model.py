#!/usr/bin/env python3
"""level_model.py 单元测试 — 分类型关键位 / 时间位 / 结构+OB 合并"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import level_model as lm  # noqa: E402


def mk(rows, freq="4h", end=None):
    a = np.asarray(rows, float)
    end = end or pd.Timestamp.utcnow().normalize()
    idx = pd.date_range(end=end, periods=len(a), freq=freq)
    return pd.DataFrame({
        "timestamp": idx,
        "open": a[:, 0], "high": a[:, 1], "low": a[:, 2],
        "close": a[:, 3], "volume": a[:, 4] if a.shape[1] > 4 else np.ones(len(a)),
    })


def test_swing_levels_detects_pivot():
    rows = [[100, 100.5, 99.5, 100, 1] for _ in range(40)]
    rows[20] = [100, 110, 99.5, 101, 1]
    df = mk(rows)
    atr = np.full(len(df), 1.5)
    out = lm.swing_levels(df, atr)
    assert any(abs(x.price - 110) < 1e-6 and x.side == "resistance"
               for x in out)


def test_time_levels_day_and_week():
    rows = [[100 + i, 101 + i, 99 + i, 100 + i, 1] for i in range(20)]
    df = mk(rows, freq="D")
    atr = np.full(len(df), 1.0)
    out = lm.time_levels(df, float(df["close"].iloc[-1]), atr)
    labels = {x.meta.get("label") for x in out}
    assert {"前日高", "前日低", "前周高", "前周低"} <= labels
    assert "前日收" not in labels


def test_merge_swing_ob():
    sw = lm.Level(kind="swing", side="support", price=100.0,
                  top=100.5, bottom=99.5, touch=2, age=5,
                  sources=["swing"])
    ob = {"side": "bullish", "top": 101.0, "bottom": 99.0,
          "label": "OB多", "status": "touched"}
    standalone, merged = lm.merge_swing_ob([sw], [ob],
                                           np.array([1.0, 1.0]), tol_atr=0.2)
    assert not standalone and len(merged) == 1
    m = merged[0]
    assert m.kind == "swing+OB"
    assert m.sources == ["swing", "OB"]
    assert m.top == 101.0 and m.bottom == 99.0
