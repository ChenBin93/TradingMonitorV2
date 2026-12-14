#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C83 波段点 + 后 1-2 根确认形态 (2026-12-14, 无未来函数)

实时可见性: pivot 在 i+k (k=2) 才确认, 所以"pivot + 后两根"在 i+2 收盘已知。
问题:
  1. 这个 3 根组合与波段大小 (leg 振幅) 有关吗?
  2. 在 i+2 收盘之后, 它能否预测后续 +2 ATR / -1 ATR?

运行: python3 research/studies/c83_pivot_confirmation.py [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from key_levels import bollinger_bands              # noqa: E402
from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402

P = {"k": 2, "warmup": 300, "hold": 24, "cooldown": 12,
     "target_atr": 2.0, "stop_atr": 1.0,
     "big_atr": 2.5, "dev_symbols": 6}


def zigzag(pivots):
    seq = []
    for idx, price, typ in sorted(pivots):
        if seq and seq[-1][2] == typ:
            if (typ > 0 and price > seq[-1][1]) or (
                    typ < 0 and price < seq[-1][1]):
                seq[-1] = (idx, price, typ)
        else:
            seq.append((idx, price, typ))
    return seq


def outcome(entry_bar, side, entry, a, h, l, n):
    stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
    target = entry + P["target_atr"] * a if side == 1 else entry - P["target_atr"] * a
    end = min(entry_bar + P["hold"], n - 1)
    for j in range(entry_bar + 1, end + 1):
        hs = (l[j] <= stop) if side == 1 else (h[j] >= stop)
        ht = (h[j] >= target) if side == 1 else (l[j] <= target)
        if hs and ht:
            return 0
        if hs:
            return 0
        if ht:
            return 1
    return 0


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    ma, up, lo = bollinger_bands(df)
    bbw = (up - lo) / np.where(ma > 0, ma, np.nan)
    bbw_pct = (pd.Series(bbw).rolling(120, min_periods=120)
               .rank(pct=True) * 100).to_numpy()
    n = len(c)
    k = P["k"]
    hs, ls = pd.Series(h), pd.Series(l)
    is_h = hs == hs.rolling(2 * k + 1, center=True).max()
    is_l = ls == ls.rolling(2 * k + 1, center=True).min()
    is_h &= (hs > hs.shift(k)) | (hs > hs.shift(-k))
    is_l &= (ls < ls.shift(k)) | (ls < ls.shift(-k))
    piv = [(int(i) + k, float(h[i]), 1)
           for i in np.flatnonzero(is_h.fillna(False).to_numpy())
           if int(i) + k < n]
    piv += [(int(i) + k, float(l[i]), -1)
            for i in np.flatnonzero(is_l.fillna(False).to_numpy())
            if int(i) + k < n]
    seq = zigzag(piv)

    rows = []
    cool = -10 ** 9
    for m in range(1, len(seq) - 1):
        i, p1, typ = seq[m]
        if i < P["warmup"] + 3 or i + 2 >= n or i < cool:
            continue
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        side = 1 if typ < 0 else -1
        i2 = i + 2
        rng3 = max(h[i:i2 + 1].max() - l[i:i2 + 1].min(), 1e-12)
        net3 = (c[i2] - p1) / a * side
        body3 = sum((c[x] - o[x]) * side for x in range(i, i2 + 1)) / a
        nd = sum(1 for x in range(i, i2 + 1)
                 if (c[x] - o[x]) * side > 0)
        cpos3 = ((c[i2] - l[i:i2 + 1].min()) / rng3 if side == 1
                 else (h[i:i2 + 1].max() - c[i2]) / rng3)
        vma = v[max(0, i - 20):i].mean()
        volr3 = v[i:i2 + 1].mean() / vma if vma > 0 else np.nan
        if side == 1:
            confirm = c[i2] > h[i]
        else:
            confirm = c[i2] < l[i]
        engulf = False
        if i > 0:
            if side == 1:
                engulf = any(c[x] > o[x] and c[x - 1] < o[x - 1]
                             and c[x] >= o[x - 1] and o[x] <= c[x - 1]
                             for x in (i + 1, i2))
            else:
                engulf = any(c[x] < o[x] and c[x - 1] > o[x - 1]
                             and c[x] <= o[x - 1] and o[x] >= c[x - 1]
                             for x in (i + 1, i2))
        leg = abs(seq[m + 1][1] - p1) / a
        a2 = atr[i2] if np.isfinite(atr[i2]) and atr[i2] > 0 else a
        win = outcome(i2, side, c[i2], a2, h, l, n)
        rows.append({
            "sym": sym, "side": side, "leg": leg,
            "big": leg >= P["big_atr"],
            "net3": net3, "body3": body3, "nd": nd,
            "cpos3": cpos3, "volr3": volr3, "confirm": confirm,
            "engulf": engulf, "bbw_pct": bbw_pct[i],
            "win": win,
        })
        cool = i2 + P["cooldown"]
    return rows


def show(tag, g, col):
    if len(g) < 50:
        return
    print(f"  {tag:20s} n={len(g):5d} P(win)={g[col].mean():.3f}")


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
    rs = pd.DataFrame(rows).dropna()
    print(f"# C83 pivot+确认根 {'DEV' if dev else 'FULL'} | n={len(rs)}")
    print(f"  P(后续win)={rs.win.mean():.3f} | "
          f"P(leg>=2.5ATR)={rs.big.mean():.3f} | "
          f"leg中位={rs.leg.median():.2f}ATR")
    for name, mask in (
            ("net3>=1ATR", rs.net3 >= 1.0),
            ("net3<0.3ATR", rs.net3 < 0.3),
            ("body3>=1.5ATR", rs.body3 >= 1.5),
            ("body3<0.5", rs.body3 < 0.5),
            ("3根全顺势", rs.nd == 3),
            ("<=1根顺势", rs.nd <= 1),
            ("收盘确认(破pivot)", rs.confirm),
            ("未确认", ~rs.confirm),
            ("确认+net3>=1", rs.confirm & (rs.net3 >= 1.0)),
            ("量比>=1.5", rs.volr3 >= 1.5),
            ("量比<1.0", rs.volr3 < 1.0),
            ("吞没", rs.engulf),
            ("BBW<=30", rs.bbw_pct <= 30),
            ("BBW>70", rs.bbw_pct > 70)):
        show(name, rs[mask], "win")
    print("\n与波段大小 (leg>=2.5ATR):")
    for name, mask in (
            ("net3>=1ATR", rs.net3 >= 1.0),
            ("body3>=1.5ATR", rs.body3 >= 1.5),
            ("3根全顺势", rs.nd == 3),
            ("收盘确认", rs.confirm),
            ("BBW<=30", rs.bbw_pct <= 30)):
        show(name, rs[mask], "big")


if __name__ == "__main__":
    main()
