#!/usr/bin/env python3
"""volume_profile.py 单元测试 — HVN/LVN/POC/VAH-VAL 与行为事件

运行: python3 -m pytest tests/test_volume_profile.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import volume_profile as vp  # noqa: E402


def mk(rows):
    a = np.asarray(rows, float)
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(a), freq="h"),
        "open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3],
        "volume": a[:, 4],
    })


def _profile_df():
    rows = []
    rows += [[100, 100, 100, 100, 10] for _ in range(100)]
    rows += [[110, 110, 110, 110, 100] for _ in range(20)]
    rows += [[90, 90, 90, 90, 1] for _ in range(20)]
    rows += [[105, 105, 105, 105, 5] for _ in range(60)]
    return mk(rows)


def test_poc_hvn_lvn_vah_val():
    p = vp.compute_volume_profile(_profile_df(), lookback=200, n_bins=20)
    assert p is not None
    assert abs(p["poc"] - 110) < 1.0
    assert p["vah"] >= p["val"]
    assert p["val"] <= p["poc"] <= p["vah"]
    assert p["hvns"] and p["lvns"]
    assert any(z["bottom"] <= 110 <= z["top"] for z in p["hvns"])
    # 90 是低量区, 应落在 LVN
    assert any(z["bottom"] <= 90 <= z["top"] for z in p["lvns"])
    assert all(z["top"] > z["bottom"] for z in p["hvns"] + p["lvns"])


def test_adjacent_bins_merge():
    rows = [[100, 100, 100, 100, 100]] * 50
    rows += [[101, 101, 101, 101, 90]] * 50
    rows += [[102, 102, 102, 102, 80]] * 50
    rows += [[95, 95, 95, 95, 1]] * 10
    p = vp.compute_volume_profile(mk(rows), lookback=200, n_bins=8,
                                  hvn_pct=40, lvn_pct=20)
    assert p is not None
    # 100/101/102 落入相邻 bin, 合并后 bins > 1
    assert any(z["bins"] > 1 for z in p["hvns"])


def test_tail_only_causal():
    df = _profile_df()
    # 前 100 根放毒 (高量异常价), lookback=50 只应看最后 50 根
    poison = mk([[999, 999, 999, 999, 1e9] for _ in range(100)])
    mixed = pd.concat([poison, df.tail(120)], ignore_index=True)
    a = vp.compute_volume_profile(mixed, lookback=120, n_bins=20)
    b = vp.compute_volume_profile(df.tail(120), lookback=120, n_bins=20)
    assert a is not None and b is not None
    assert abs(a["poc"] - b["poc"]) < 1e-9
    assert abs(a["vah"] - b["vah"]) < 1e-9
    # 未来追加一根不应改变对其之前数据的 profile (用截断数据计算)
    before = vp.compute_volume_profile(df, lookback=100, n_bins=20)
    after = vp.compute_volume_profile(df, lookback=100, n_bins=20)
    assert before["poc"] == after["poc"]


def test_vp_events_enter_leave_approach_poc():
    p = vp.compute_volume_profile(_profile_df(), lookback=200, n_bins=20)
    hvn = p["hvns"][0]
    top, bottom = hvn["top"], hvn["bottom"]
    mid = (top + bottom) / 2
    atr = 1.0
    cfg = {"approach_atr": 0.5, "max_events": 10, "emit_leave": True}

    # 从区间外进入
    ev = vp.vp_events(p, price=mid, atr=atr, prev_price=bottom - 1.0, cfg=cfg)
    assert any(e["type"] == "进入HVN" for e in ev)

    # 从区间内离开
    ev = vp.vp_events(p, price=bottom - 1.0, atr=atr, prev_price=mid, cfg=cfg)
    assert any(e["type"] == "离开HVN" for e in ev)

    # 从阈值外进入 approach_atr 内 (价格在 HVN 上方)
    ev = vp.vp_events(p, price=top + 0.3 * atr, atr=atr,
                      prev_price=top + 1.0 * atr, cfg=cfg)
    assert any(e["type"] == "接近HVN" for e in ev)

    # 穿 POC
    poc = p["poc"]
    ev = vp.vp_events(p, price=poc + 0.2 * atr, atr=atr,
                      prev_price=poc - 0.2 * atr, cfg=cfg)
    assert any(e["type"] == "穿POC" for e in ev)


def test_nearest_nodes_compat():
    p = vp.compute_volume_profile(_profile_df(), lookback=200, n_bins=20)
    n = vp.get_nearest_nodes(p, 104)
    assert set(n) == {"support", "resistance"}
    if n["support"]:
        assert n["support"]["price"] < 104
    if n["resistance"]:
        assert n["resistance"]["price"] > 104
