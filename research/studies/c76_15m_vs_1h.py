#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C76 15M 突破: 到 15M 波段 还是 1H 波段? (2026-12-13)

问题:
  15M 突破后, 先到 15M 目标 (2.5 ATR15), 之后能否继续到 1H 波段点?
  条件: 1H 趋势同向/反向、T2/T1 距离比。

设计:
  - 15M 由 5M 重采样
  - 入场: 15M 收盘突破最近确认 swing 高/低 (双向都采样)
  - T1 = 入场 ± 2.5 ATR15 (一个 15M 波段)
  - T2 = 入场方向最近的 1H 确认 swing (同 c72 口径)
  - 止损 = 入场 ∓ 0.75 ATR15; 命中 T1 后止损移到保本
  - 视界 96 根 15M (24h); 冷却 16 根
  - 统计: P(T1), P(T2|T1), 按 1H 同向/反向、T2/T1 距离比分桶

因果性: 15M/1H pivot 均在确认后才使用; 1H 趋势 shift 后映射。

运行: python3 research/studies/c76_15m_vs_1h.py [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402

P = {"k": 2, "warmup": 300, "hold": 96, "cooldown": 16,
     "stop_atr": 0.75, "t1_atr": 2.5, "dev_symbols": 6}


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


def last_arrays(n, piv):
    last = np.full(n, np.nan)
    prev = np.full(n, np.nan)
    cur = cur_prev = np.nan
    pos = 0
    for conf, price in piv:
        if conf >= n:
            break
        last[pos:conf] = cur
        prev[pos:conf] = cur_prev
        cur_prev, cur = cur, price
        pos = conf
    last[pos:] = cur
    prev[pos:] = cur_prev
    return last, prev


def collect(df15, df1, sym):
    h = df15["high"].to_numpy(float)
    l = df15["low"].to_numpy(float)
    c = df15["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df15), float)
    idx = df15.index
    n = len(c)
    ph15, pl15 = pivots(h, l, P["k"])
    lh15, ph15a = last_arrays(n, ph15)
    ll15, pl15a = last_arrays(n, pl15)
    up15 = (lh15 > ph15a) & (ll15 > pl15a)
    dn15 = (lh15 < ph15a) & (ll15 < pl15a)

    # 1H 趋势 + 1H pivot 列表
    h1 = df1["high"].to_numpy(float)
    l1 = df1["low"].to_numpy(float)
    ph1, pl1 = pivots(h1, l1, P["k"])
    lh1, ph1a = last_arrays(len(h1), ph1)
    ll1, pl1a = last_arrays(len(h1), pl1)
    up1 = (lh1 > ph1a) & (ll1 > pl1a)
    dn1 = (lh1 < ph1a) & (ll1 < pl1a)
    tr1 = np.where(up1, "up", np.where(dn1, "down", "range"))
    tr1 = pd.Series(tr1, index=df1.index).shift(1)
    mapped = tr1.reindex(idx, method="ffill").to_numpy()

    rows = []
    cool = -10 ** 9
    for t in range(P["warmup"], n - 1):
        if t < cool:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        # 15M 突破 (双向)
        if c[t] > lh15[t] and np.isfinite(lh15[t]):
            side = 1
        elif c[t] < ll15[t] and np.isfinite(ll15[t]):
            side = -1
        else:
            continue
        entry = float(c[t])
        t1 = entry + P["t1_atr"] * a if side == 1 else entry - P["t1_atr"] * a
        stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
        # 1H 目标: 确认时间 <= t 的最近反向 swing
        if side == 1:
            cand = [p for conf, p in ph1 if conf <= t and p > t1]
            if not cand:
                continue
            t2 = min(cand)
        else:
            cand = [p for conf, p in pl1 if conf <= t and p < t1]
            if not cand:
                continue
            t2 = max(cand)
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        # 第一段: 到 T1 或止损
        end = min(t + P["hold"], n - 1)
        hit1 = False
        j1 = None
        for j in range(t + 1, end + 1):
            hs_ = (l[j] <= stop) if side == 1 else (h[j] >= stop)
            ht = (h[j] >= t1) if side == 1 else (l[j] <= t1)
            if hs_ and ht:
                break
            if hs_:
                break
            if ht:
                hit1, j1 = True, j
                break
        if not hit1:
            rows.append({"sym": sym, "side": side, "hit1": False,
                         "hit2": False, "ratio": abs(t2 - entry) / abs(t1 - entry),
                         "trend1h": mapped[t], "rr1": abs(t1 - entry) / risk,
                         "rr2": abs(t2 - entry) / risk})
            cool = t + P["cooldown"]
            continue
        # 第二段: T1 后止损保本, 看 T2
        hit2 = False
        for j in range(j1 + 1, end + 1):
            hs_ = (l[j] <= entry) if side == 1 else (h[j] >= entry)
            ht = (h[j] >= t2) if side == 1 else (l[j] <= t2)
            if hs_ and ht:
                break
            if hs_:
                break
            if ht:
                hit2 = True
                break
        rows.append({"sym": sym, "side": side, "hit1": True,
                     "hit2": hit2,
                     "ratio": abs(t2 - entry) / abs(t1 - entry),
                     "trend1h": mapped[t],
                     "rr1": abs(t1 - entry) / risk,
                     "rr2": abs(t2 - entry) / risk})
        cool = t + P["cooldown"]
    return rows


def main():
    dev = "--dev" in sys.argv
    d5 = load_candles(timeframes=("5m",))
    d1 = load_candles(timeframes=("1h",))
    syms = sorted([s for s in d5 if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    rows = []
    for sym in syms:
        df5 = d5[sym].get("5m")
        df1 = d1.get(sym, {}).get("1h")
        if df5 is None or df1 is None or len(df5) < 5000:
            continue
        df15 = df5.resample("15min").agg(
            {"open": "first", "high": "max", "low": "min",
             "close": "last", "volume": "sum"}).dropna()
        rows.extend(collect(df15, df1, sym))
    rs = pd.DataFrame(rows)
    print(f"# C76 15M突破 → 15M/1H 目标 {'DEV' if dev else 'FULL'} "
          f"| n={len(rs)}")
    p1 = rs.hit1.mean()
    p2 = rs[rs.hit1].hit2.mean()
    print(f"  P(到T1)={p1:.3f} | P(到T2|到T1)={p2:.3f}")
    for tag, g in (("1H同向", rs[((rs.side == 1) & (rs.trend1h == "up")) |
                                 ((rs.side == -1) & (rs.trend1h == "down"))]),
                   ("1H反向", rs[((rs.side == 1) & (rs.trend1h == "down")) |
                                 ((rs.side == -1) & (rs.trend1h == "up"))]),
                   ("1H range", rs[rs.trend1h == "range"])):
        if len(g) < 30:
            continue
        g1 = g[g.hit1]
        print(f"  {tag}: n={len(g)} P(T1)={g.hit1.mean():.3f} "
              f"P(T2|T1)={g1.hit2.mean():.3f}")
    print("  按 T2/T1 距离比:")
    for lo, hi in ((1.0, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 99)):
        g = rs[(rs.ratio >= lo) & (rs.ratio < hi)]
        g1 = g[g.hit1]
        if len(g) < 30:
            continue
        print(f"    {lo:.1f}-{hi:.1f}: n={len(g)} P(T1)={g.hit1.mean():.3f} "
              f"P(T2|T1)={g1.hit2.mean():.3f}")


if __name__ == "__main__":
    main()
