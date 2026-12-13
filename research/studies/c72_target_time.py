#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C72 目标时间可预测性 (2026-12-13, 无未来函数)

问题: 从一个入场点到目标点, 需要多少根 K 线? 能否用距离/波动预测?

设计:
  - setup: 1H 确认 swing 趋势 + 顺势回踩最近 swing (同 c69)
  - 目标: 入场方向上下一个已确认 swing (同周期, 距离可变)
  - 止损: 0.75 ATR; 最长 48 根
  - 对赢单统计 bars vs dist_atr, 拟合线性关系, 检查分桶单调性

因果性: pivot 在 i+k 才确认; 入场只用 confirm<=t 的 swing; 结果从 t+1 检查。

运行: python3 research/studies/c72_target_time.py [--dev]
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
     "min_dist_atr": 0.75, "dev_symbols": 6}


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


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    idx = df.index
    n = len(c)
    ph, pl = pivots(h, l, P["k"])

    # 每根 bar 的最近确认 swing (最近 = 最近确认, 用于趋势)
    last_h = np.full(n, np.nan)
    prev_h = np.full(n, np.nan)
    last_l = np.full(n, np.nan)
    prev_l = np.full(n, np.nan)
    for arr, src in ((last_h, ph), (last_l, pl)):
        cur = cur_prev = np.nan
        pos = 0
        for conf, price in src:
            if conf >= n:
                break
            arr[pos:conf] = cur
            if arr is last_h:
                prev_h[pos:conf] = cur_prev
            else:
                prev_l[pos:conf] = cur_prev
            cur_prev, cur = cur, price
            pos = conf
        arr[pos:] = cur
        if arr is last_h:
            prev_h[pos:] = cur_prev
        else:
            prev_l[pos:] = cur_prev

    up_trend = (last_h > prev_h) & (last_l > prev_l)
    dn_trend = (last_h < prev_h) & (last_l < prev_l)

    rows = []
    hold_until = -1
    for t in range(P["warmup"], n - 1):
        if t <= hold_until:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up_trend[t]:
            side, lv = 1, last_l[t]
            ok = c[t - 1] > lv
        elif dn_trend[t]:
            side, lv = -1, last_h[t]
            ok = c[t - 1] < lv
        else:
            continue
        if not np.isfinite(lv) or not ok or not (l[t] <= lv <= h[t]):
            continue
        entry = float(lv)
        stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
        for k in (1.0, 2.0, 3.0):
            target = entry + k * a if side == 1 else entry - k * a
            outcome, bars = "timeout", P["max_hold"]
            end = min(t + P["max_hold"], n - 1)
            for j in range(t + 1, end + 1):
                hit_stop = (l[j] <= stop) if side == 1 else (h[j] >= stop)
                hit_tp = (h[j] >= target) if side == 1 else (l[j] <= target)
                if hit_stop and hit_tp:
                    outcome, bars = "loss", j - t
                    break
                if hit_stop:
                    outcome, bars = "loss", j - t
                    break
                if hit_tp:
                    outcome, bars = "win", j - t
                    break
            rows.append({
                "sym": sym, "side": "long" if side == 1 else "short",
                "year": idx[t].year, "outcome": outcome, "bars": bars,
                "k": k, "dist_atr": k,
            })
        hold_until = end
    return rows


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 20:
        return np.nan
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    dev = "--dev" in sys.argv
    tf = "1h"
    if "--tf" in sys.argv:
        tf = sys.argv[sys.argv.index("--tf") + 1]
    if "--hold" in sys.argv:
        P["max_hold"] = int(sys.argv[sys.argv.index("--hold") + 1])
    data = load_candles(timeframes=(tf,))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    rows = []
    for sym in syms:
        df = data[sym].get(tf)
        if df is None or len(df) < P["warmup"] + 100:
            continue
        rows.extend(collect(df, sym))
    rs = pd.DataFrame(rows)
    print(f"# C72 目标时间 {'DEV' if dev else 'FULL'} tf={tf} "
          f"hold={P['max_hold']} | {len(rs)} 笔")
    print(f"  win={(rs.outcome=='win').mean():.3f} "
          f"loss={(rs.outcome=='loss').mean():.3f} "
          f"timeout={(rs.outcome=='timeout').mean():.3f}")
    w = rs[rs.outcome == "win"]
    print(f"\n赢单 n={len(w)}  dist_atr 中位={w.dist_atr.median():.2f} "
          f"bars 中位={w.bars.median():.1f}")
    print(f"  Spearman(dist_atr, bars)={spearman(w.dist_atr, w.bars):+.3f}")
    print("  按目标距离:")
    for k in (1.0, 2.0, 3.0):
        g = rs[(rs.k == k)]
        gw = g[g.outcome == "win"]
        gl = g[g.outcome == "loss"]
        print(f"    {k:.0f}ATR: n={len(g)} WR={len(gw)/max(len(g),1):.3f} "
              f"赢单中位={gw.bars.median():.1f}根 "
              f"亏单中位={gl.bars.median():.1f}根")
    # 速度: ATR/根
    speed = (w.dist_atr / w.bars).median()
    print(f"\n  中位速度={speed:.3f} ATR/根 → 预计 bars ≈ dist_atr/{speed:.3f}")
    pred = w.dist_atr / speed
    mae = (pred - w.bars).abs().median()
    print(f"  MAE(中位)={mae:.1f} 根 | 实际中位={w.bars.median():.1f}")


if __name__ == "__main__":
    main()
