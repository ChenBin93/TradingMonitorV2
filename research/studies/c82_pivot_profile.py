#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C82 正常波段点的 K 线特征 (2026-12-14, 描述性)

样本: 所有确认 swing 低/高 (zigzag, k=2), 不按波段大小筛选。
特征: pivot 当根 + 前 1-2 根; 与普通 K 线基线对比。
输出: 中位数/占比, 回答"正常波段点长什么样"。

运行: python3 research/studies/c82_pivot_profile.py [--dev]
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

P = {"k": 2, "warmup": 300, "dev_symbols": 6}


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


def bar_feats(o, h, l, c, v, atr, bbw_pct, atr_pct, t, side):
    """side=1 低点(看下影线), -1 高点(看上影线)"""
    rng = max(h[t] - l[t], 1e-12)
    body = abs(c[t] - o[t])
    if side == 1:
        wick = min(o[t], c[t]) - l[t]
        cpos = (c[t] - l[t]) / rng
        run2 = ((o[t - 1] - c[t - 1]) + (o[t - 2] - c[t - 2])) / atr[t]
        is_ext = l[t] <= min(l[t - 1], l[t - 2])
        engulf = (c[t] > o[t] and c[t - 1] < o[t - 1]
                  and c[t] >= o[t - 1] and o[t] <= c[t - 1])
    else:
        wick = h[t] - max(o[t], c[t])
        cpos = (h[t] - c[t]) / rng
        run2 = ((c[t - 1] - o[t - 1]) + (c[t - 2] - o[t - 2])) / atr[t]
        is_ext = h[t] >= max(h[t - 1], h[t - 2])
        engulf = (c[t] < o[t] and c[t - 1] > o[t - 1]
                  and c[t] <= o[t - 1] and o[t] >= c[t - 1])
    vma = v[max(0, t - 20):t].mean()
    return {
        "body": body / atr[t], "wick": wick / atr[t],
        "cpos": cpos, "run2": run2, "is_ext": is_ext,
        "engulf": engulf, "volr": v[t] / vma if vma > 0 else np.nan,
        "bbw_pct": bbw_pct[t], "atr_pct": atr_pct[t],
    }


def main():
    dev = "--dev" in sys.argv
    data = load_candles(timeframes=("1h",))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    lows, highs, base = [], [], []
    for sym in syms:
        df = data[sym].get("1h")
        if df is None or len(df) < P["warmup"] + 100:
            continue
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
        v = df["volume"].to_numpy(float)
        atr = np.asarray(_atr_series(df), float)
        ma, up, lo = bollinger_bands(df)
        bbw = (up - lo) / np.where(ma > 0, ma, np.nan)
        bbw_pct = (pd.Series(bbw).rolling(120, min_periods=120)
                   .rank(pct=True) * 100).to_numpy()
        atr_pct = (pd.Series(atr).rolling(120, min_periods=120)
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
        for m, (i, price, typ) in enumerate(seq):
            if i < P["warmup"] + 3 or i >= n - 3:
                continue
            f = bar_feats(o, h, l, c, v, atr, bbw_pct, atr_pct, i, typ)
            leg = np.nan
            if m + 1 < len(seq):
                leg = abs(seq[m + 1][1] - price) / atr[i]
            f["leg"] = leg
            (lows if typ == 1 else highs).append(f)
        # 基线: 每 5 根取一根普通 K 线
        for t in range(P["warmup"], n - 3, 5):
            if not np.isfinite(atr[t]) or atr[t] <= 0:
                continue
            f = bar_feats(o, h, l, c, v, atr, bbw_pct, atr_pct, t, 1)
            base.append(f)
    dl, dh, db = pd.DataFrame(lows), pd.DataFrame(highs), pd.DataFrame(base)

    def show(name, df, side):
        print(f"\n[{name}] n={len(df)}  leg中位={df.leg.median():.2f}ATR")
        print(f"  当根: 实体={df.body.median():.2f}ATR "
              f"影线={df.wick.median():.2f}ATR "
              f"收盘位置={df.cpos.median():.2f} "
              f"量比={df.volr.median():.2f}")
        print(f"  前2根: 反向推进={df.run2.median():.2f}ATR "
              f"当根为3根极值={df.is_ext.mean():.0%}")
        print(f"  占比: 影线>=1ATR { (df.wick>=1).mean():.0%} | "
              f"收盘位置>=0.6 { (df.cpos>=0.6).mean():.0%} | "
              f"量比>=1.5 { (df.volr>=1.5).mean():.0%} | "
              f"吞没 { df.engulf.mean():.0%} | "
              f"前2根反向>=1ATR { (df.run2>=1).mean():.0%}")
        print(f"  波动: BBW分位={df.bbw_pct.median():.0f} "
              f"ATR分位={df.atr_pct.median():.0f}")

    show("波段低点", dl, 1)
    show("波段高点", dh, -1)
    print(f"\n[普通K线基线] n={len(db)}")
    print(f"  当根: 实体={db.body.median():.2f}ATR "
          f"影线={db.wick.median():.2f}ATR "
          f"收盘位置={db.cpos.median():.2f} "
          f"量比={db.volr.median():.2f}")
    print(f"  占比: 影线>=1ATR {(db.wick>=1).mean():.0%} | "
          f"收盘位置>=0.6 {(db.cpos>=0.6).mean():.0%} | "
          f"量比>=1.5 {(db.volr>=1.5).mean():.0%} | "
          f"吞没 {db.engulf.mean():.0%}")
    print(f"  波动: BBW分位={db.bbw_pct.median():.0f} "
          f"ATR分位={db.atr_pct.median():.0f}")


if __name__ == "__main__":
    main()
