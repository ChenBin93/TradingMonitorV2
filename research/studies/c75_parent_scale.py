#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C75 父周期影响随倍率衰减 (2026-12-13, 无未来函数)

问题: 对 1H setup, 父周期趋势的同向增量随倍率 (2/4/8/16/32×) 如何变化?
      是否存在"超过 16× 几乎无影响"的边界?

设计:
  - 1H setup: 确认 swing 趋势 + 顺势回踩 (同 c69)
  - 固定出场: 目标 2 ATR / 止损 0.75 ATR / 最长 48 根
  - 父周期: 1H 重采样到 2/4/8/16/32 小时, 各自算确认 swing 趋势
  - 因果: 父周期 trend 先 shift(1) 再 ffill 到 1H (只用已收盘父 bar)
  - 比较: 父周期同向 vs 反向的胜率差 (lift)

运行: python3 research/studies/c75_parent_scale.py [--dev]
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
     "target_atr": 2.0, "ratios": (2, 4, 8, 16, 32), "dev_symbols": 6}


def pivot_arrays(h, l, k):
    n = len(h)
    hs, ls = pd.Series(h), pd.Series(l)
    is_h = hs == hs.rolling(2 * k + 1, center=True).max()
    is_l = ls == ls.rolling(2 * k + 1, center=True).min()
    is_h &= (hs > hs.shift(k)) | (hs > hs.shift(-k))
    is_l &= (ls < ls.shift(k)) | (ls < ls.shift(-k))
    hi = np.flatnonzero(is_h.fillna(False).to_numpy())
    lo = np.flatnonzero(is_l.fillna(False).to_numpy())

    def _fill(idx, arr):
        last = np.full(n, np.nan)
        prev = np.full(n, np.nan)
        cur = cur_prev = np.nan
        pos = 0
        for i in idx:
            c = int(i) + k
            if c >= n:
                break
            last[pos:c] = cur
            prev[pos:c] = cur_prev
            cur_prev, cur = cur, float(arr[i])
            pos = c
        last[pos:] = cur
        prev[pos:] = cur_prev
        return last, prev

    lh, ph = _fill(hi, h)
    ll, pl = _fill(lo, l)
    return lh, ph, ll, pl


def trend_series(df):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    lh, ph, ll, pl = pivot_arrays(h, l, P["k"])
    up = (lh > ph) & (ll > pl)
    dn = (lh < ph) & (ll < pl)
    return np.where(up, "up", np.where(dn, "down", "range"))


def resample(df, hours):
    return df.resample(f"{hours}h").agg(
        {"open": "first", "high": "max", "low": "min",
         "close": "last", "volume": "sum"}).dropna()


def entries(df):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    n = len(c)
    lh, ph, ll, pl = pivot_arrays(h, l, P["k"])
    up = (lh > ph) & (ll > pl)
    dn = (lh < ph) & (ll < pl)
    rows = []
    hold_until = -1
    for t in range(P["warmup"], n - 1):
        if t <= hold_until:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up[t]:
            side, lv = 1, ll[t]
            ok = c[t - 1] > lv
        elif dn[t]:
            side, lv = -1, lh[t]
            ok = c[t - 1] < lv
        else:
            continue
        if not np.isfinite(lv) or not ok or not (l[t] <= lv <= h[t]):
            continue
        entry = float(lv)
        stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
        target = entry + P["target_atr"] * a if side == 1 else entry - P["target_atr"] * a
        outcome, bars = "timeout", P["max_hold"]
        end = min(t + P["max_hold"], n - 1)
        for j in range(t + 1, end + 1):
            hs_ = (l[j] <= stop) if side == 1 else (h[j] >= stop)
            ht = (h[j] >= target) if side == 1 else (l[j] <= target)
            if hs_ and ht:
                outcome, bars = "loss", j - t
                break
            if hs_:
                outcome, bars = "loss", j - t
                break
            if ht:
                outcome, bars = "win", j - t
                break
        rows.append({"t": t, "side": side, "outcome": outcome,
                     "bars": bars})
        hold_until = end
    return rows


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
        ent = entries(df)
        if not ent:
            continue
        idx = df.index
        # 各倍率父周期趋势 → 映射到 1H
        mapped = {}
        for r in P["ratios"]:
            pdf = resample(df, r)
            tr = pd.Series(trend_series(pdf), index=pdf.index).shift(1)
            mapped[r] = tr.reindex(idx, method="ffill").to_numpy()
        for e in ent:
            t = e["t"]
            row = {"sym": sym, "side": e["side"], "outcome": e["outcome"]}
            for r in P["ratios"]:
                row[f"p{r}"] = mapped[r][t]
            rows.append(row)
    rs = pd.DataFrame(rows)
    print(f"# C75 父周期影响衰减 {'DEV' if dev else 'FULL'} "
          f"| n={len(rs)}")
    for r in P["ratios"]:
        col = f"p{r}"
        want = np.where(rs.side == 1, "up", "down")
        a = rs[rs[col] == want]
        b = rs[rs[col] != want]
        b = b[b[col] != "range"]
        rng = rs[rs[col] == "range"]
        def wr(g):
            g2 = g[g.outcome != "timeout"]
            return (g2.outcome == "win").mean() if len(g2) else np.nan
        print(f"  {r:>2}H: 同向 n={len(a):5d} WR={wr(a):.3f} | "
              f"反向 n={len(b):5d} WR={wr(b):.3f} | "
              f"range n={len(rng):5d} WR={wr(rng):.3f} | "
              f"lift={wr(a)-wr(b):+.3f}")


if __name__ == "__main__":
    main()
