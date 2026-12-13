#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C73 目标时间是否与入场设置/方向无关 (2026-12-13)

问题:
  1. 同一时点、同一价位, 做多与做空的镜像, 到目标的时间分布是否相同?
  2. 不用任何 setup (每 N 根按收盘入场), 时间规律是否仍然成立?

设计:
  - 1H, 20 币
  - 两种采样: (a) swing 回踩入场 (同 c69); (b) 每 24 根按收盘入场
  - 每个入场同时模拟多/空, 目标 1/2/3 ATR, 止损 0.75 ATR, 最长 48 根
  - 比较: 多 vs 空; setup vs 时间网格

因果性: pivot 在 i+k 确认; 结果从 t+1 检查。

运行: python3 research/studies/c73_mirror_time.py [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402

P = {"k": 2, "warmup": 500, "max_hold": 48, "stop_atr": 0.75,
     "grid": 24, "dev_symbols": 6}


def pivots(h, l, k):
    hs, ls = pd.Series(h), pd.Series(l)
    is_h = hs == hs.rolling(2 * k + 1, center=True).max()
    is_l = ls == ls.rolling(2 * k + 1, center=True).min()
    is_h &= (hs > hs.shift(k)) | (hs > hs.shift(-k))
    is_l &= (ls < ls.shift(k)) | (ls < ls.shift(-k))
    hi = np.flatnonzero(is_h.fillna(False).to_numpy())
    lo = np.flatnonzero(is_l.fillna(False).to_numpy())
    return ([(int(i) + k, float(h[i])) for i in hi if int(i) + k < len(h)],
            [(int(i) + k, float(l[i])) for i in lo if int(i) + k < len(l)])


def sim(entry, t, side, k, h, l, atr, n):
    a = atr[t]
    stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
    target = entry + k * a if side == 1 else entry - k * a
    end = min(t + P["max_hold"], n - 1)
    for j in range(t + 1, end + 1):
        hit_stop = (l[j] <= stop) if side == 1 else (h[j] >= stop)
        hit_tp = (h[j] >= target) if side == 1 else (l[j] <= target)
        if hit_stop and hit_tp:
            return "loss", j - t
        if hit_stop:
            return "loss", j - t
        if hit_tp:
            return "win", j - t
    return "timeout", P["max_hold"]


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    idx = df.index
    n = len(c)
    ph, pl = pivots(h, l, P["k"])

    last_h = np.full(n, np.nan)
    prev_h = np.full(n, np.nan)
    last_l = np.full(n, np.nan)
    prev_l = np.full(n, np.nan)
    for arr, prev, src in ((last_h, prev_h, ph), (last_l, prev_l, pl)):
        cur = cur_prev = np.nan
        pos = 0
        for conf, price in src:
            if conf >= n:
                break
            arr[pos:conf] = cur
            prev[pos:conf] = cur_prev
            cur_prev, cur = cur, price
            pos = conf
        arr[pos:] = cur
        prev[pos:] = cur_prev
    up_trend = (last_h > prev_h) & (last_l > prev_l)
    dn_trend = (last_h < prev_h) & (last_l < prev_l)

    rows = []
    # (a) swing 回踩入场
    hold_until = -1
    for t in range(P["warmup"], n - 1):
        if t <= hold_until:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up_trend[t]:
            lv = last_l[t]
            ok = c[t - 1] > lv
        elif dn_trend[t]:
            lv = last_h[t]
            ok = c[t - 1] < lv
        else:
            continue
        if not np.isfinite(lv) or not ok or not (l[t] <= lv <= h[t]):
            continue
        for side in (1, -1):
            for k in (1.0, 2.0, 3.0):
                out, bars = sim(float(lv), t, side, k, h, l, atr, n)
                rows.append({"src": "setup", "sym": sym, "side": side,
                             "k": k, "outcome": out, "bars": bars,
                             "year": idx[t].year})
        hold_until = min(t + P["max_hold"], n - 1)

    # (b) 无 setup: 每 grid 根按收盘入场
    for t in range(P["warmup"], n - 1, P["grid"]):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        for side in (1, -1):
            for k in (1.0, 2.0, 3.0):
                out, bars = sim(float(c[t]), t, side, k, h, l, atr, n)
                rows.append({"src": "grid", "sym": sym, "side": side,
                             "k": k, "outcome": out, "bars": bars,
                             "year": idx[t].year})
    return rows


def stat(g):
    r = g[g.outcome == "win"]
    res = g[g.outcome != "timeout"]
    return (len(g), (g.outcome == "win").mean() if len(res) else np.nan,
            r.bars.median() if len(r) else np.nan)


def main():
    dev = "--dev" in sys.argv
    data = load_candles(timeframes=("1h",))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    rows = []
    for sym in syms:
        df = data[sym].get("1h")
        if df is None or len(df) < P["warmup"] + 100:
            continue
        rows.extend(collect(df, sym))
    rs = pd.DataFrame(rows)
    print(f"# C73 镜像/入口无关性 {'DEV' if dev else 'FULL'} | n={len(rs)}")
    for src in ("setup", "grid"):
        print(f"\n[{src}] 多 vs 空 (赢单中位耗时)")
        for k in (1.0, 2.0, 3.0):
            line = []
            for side, name in ((1, "多"), (-1, "空")):
                g = rs[(rs.src == src) & (rs.side == side) & (rs.k == k)]
                n_, wr, bars = stat(g)
                line.append(f"{name}: WR={wr:.3f} bars={bars:.1f} n={n_}")
            print(f"  {k:.0f}ATR  " + " | ".join(line))
    print("\n[setup vs grid] 同向同距离 (赢单中位耗时)")
    for side, name in ((1, "多"), (-1, "空")):
        for k in (1.0, 2.0):
            a = rs[(rs.src == "setup") & (rs.side == side) & (rs.k == k)]
            b = rs[(rs.src == "grid") & (rs.side == side) & (rs.k == k)]
            print(f"  {name} {k:.0f}ATR: setup {stat(a)[2]:.1f}根 "
                  f"vs grid {stat(b)[2]:.1f}根")


if __name__ == "__main__":
    main()
