#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C74 波段振幅分布 (2026-12-13)

问题: 不同周期下, 一个波段 (相邻 swing 高→低 / 低→高) 的振幅大概多少 ATR?

方法:
  - 确认 pivot (k=2), 按时间排序后做 zigzag (同类型保留更极端)
  - 每段 legs = 相邻反向 pivot; 振幅 = |p2-p1| / ATR(起点)
  - 输出中位/p25/p75/p90 与分桶分布, 以及波段持续根数

运行: python3 research/studies/c74_swing_amplitude.py --tf 1h [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402

P = {"k": 2, "warmup": 500, "dev_symbols": 6, "min_bars": 3}


def zigzag(pivots):
    """pivots: [(idx, price, +1/-1)] → 交替序列 [(idx, price, typ)]"""
    seq = []
    for idx, price, typ in sorted(pivots):
        if seq and seq[-1][2] == typ:
            if (typ > 0 and price > seq[-1][1]) or (
                    typ < 0 and price < seq[-1][1]):
                seq[-1] = (idx, price, typ)
        else:
            seq.append((idx, price, typ))
    return seq


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    idx = df.index
    n = len(h)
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
    for (i1, p1, t1), (i2, p2, t2) in zip(seq, seq[1:]):
        if i1 < P["warmup"] or i2 <= i1:
            continue
        if i2 - i1 < P["min_bars"]:
            continue
        a = atr[i1]
        if not np.isfinite(a) or a <= 0:
            continue
        rows.append({
            "sym": sym, "year": idx[i1].year,
            "dir": "up" if t2 > 0 else "down",
            "amp_atr": abs(p2 - p1) / a,
            "bars": i2 - i1,
        })
    return rows


def main():
    tf = "1h"
    if "--tf" in sys.argv:
        tf = sys.argv[sys.argv.index("--tf") + 1]
    dev = "--dev" in sys.argv
    if tf == "15m":
        data = load_candles(timeframes=("5m",))
        for sym in list(data):
            df = data[sym].get("5m")
            if df is None:
                continue
            data[sym]["15m"] = df.resample("15min").agg(
                {"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum"}).dropna()
        tf = "15m"
    else:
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
    print(f"# C74 波段振幅 {'DEV' if dev else 'FULL'} tf={tf} "
          f"| legs={len(rs)} | {rs.sym.nunique()} 标的")
    print(f"  中位={rs.amp_atr.median():.2f}ATR "
          f"p25={rs.amp_atr.quantile(.25):.2f} "
          f"p75={rs.amp_atr.quantile(.75):.2f} "
          f"p90={rs.amp_atr.quantile(.90):.2f} "
          f"| 中位持续={rs.bars.median():.0f}根")
    bins = [0, 1, 2, 3, 5, 8, 100]
    lab = ["<1", "1-2", "2-3", "3-5", "5-8", ">8"]
    dist = pd.cut(rs.amp_atr, bins=bins, labels=lab, right=False)
    print("  分布:", " | ".join(
        f"{k} {v:.0%}" for k, v in dist.value_counts(normalize=True)
        .reindex(lab).items()))
    print("  分方向:")
    for d, g in rs.groupby("dir"):
        print(f"    {d}: 中位={g.amp_atr.median():.2f}ATR "
              f"持续={g.bars.median():.0f}根 n={len(g)}")
    print("  分年:")
    for y, g in rs.groupby("year"):
        print(f"    {y}: 中位={g.amp_atr.median():.2f}ATR "
              f"n={len(g)}")


if __name__ == "__main__":
    main()
