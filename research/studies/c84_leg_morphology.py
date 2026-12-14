#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C84 波段形态画像 (2026-12-14, 描述性)

不做后续预测。给定 zigzag 的一段 leg (A→B), 描述:
  - 起点 1/2/3/5 根完成了整段的多少 (progress)
  - 起点 3 根的形态: 实体和/顺势根数/收盘位置/量比/确认/吞没
  - 整段形态: 持续根数、最大逆向回撤 (MAE)、逆向收盘占比、最大回吐

运行: python3 research/studies/c84_leg_morphology.py [--dev]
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


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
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
    for m in range(1, len(seq) - 1):
        i1, p1, t1 = seq[m]
        i2, p2, t2 = seq[m + 1]
        if i1 < P["warmup"] or i2 <= i1 or i2 - i1 < 3:
            continue
        a = atr[i1]
        if not np.isfinite(a) or a <= 0:
            continue
        side = 1 if p2 > p1 else -1
        amp = abs(p2 - p1)
        if amp <= 0:
            continue
        seg_h = h[i1:i2 + 1]
        seg_l = l[i1:i2 + 1]
        seg_c = c[i1:i2 + 1]
        seg_o = o[i1:i2 + 1]
        # 起点 progress
        prog = {}
        for kk in (1, 2, 3, 5):
            if i1 + kk <= i2:
                prog[f"p{kk}"] = (seg_c[kk] - p1) * side / amp
            else:
                prog[f"p{kk}"] = np.nan
        # 3 根形态
        j = min(i1 + 2, i2)
        body3 = sum((seg_c[x] - seg_o[x]) * side
                    for x in range(0, min(3, i2 - i1 + 1))) / a
        nd = sum(1 for x in range(0, min(3, i2 - i1 + 1))
                 if (seg_c[x] - seg_o[x]) * side > 0)
        rng3 = max(seg_h[:3].max() - seg_l[:3].min(), 1e-12)
        cpos3 = ((seg_c[j - i1] - seg_l[:3].min()) / rng3 if side == 1
                 else (seg_h[:3].max() - seg_c[j - i1]) / rng3)
        vma = v[max(0, i1 - 20):i1].mean()
        volr3 = v[i1:i1 + 3].mean() / vma if vma > 0 else np.nan
        if side == 1:
            confirm = seg_c[min(2, i2 - i1)] > h[i1]
        else:
            confirm = seg_c[min(2, i2 - i1)] < l[i1]
        # 整段形态
        dur = i2 - i1
        mae = ((p1 - seg_l.min()) / a if side == 1
               else (seg_h.max() - p1) / a)
        opp = sum(1 for x in range(1, len(seg_c))
                  if (seg_c[x] - seg_c[x - 1]) * side < 0)
        # 最大回吐: 从运行极值的最大逆向
        run = seg_c[0]
        max_give = 0.0
        for x in range(1, len(seg_c)):
            if side == 1:
                run = max(run, seg_c[x])
                max_give = max(max_give, (run - seg_c[x]) / a)
            else:
                run = min(run, seg_c[x])
                max_give = max(max_give, (seg_c[x] - run) / a)
        rows.append({
            "sym": sym, "side": side, "amp": amp / a, "dur": dur,
            "mae": mae, "opp_ratio": opp / max(len(seg_c) - 1, 1),
            "give": max_give, "body3": body3, "nd": nd,
            "cpos3": cpos3, "volr3": volr3,
            "confirm": confirm, **prog,
        })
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
        rows.extend(collect(df, sym))
    rs = pd.DataFrame(rows)
    print(f"# C84 波段形态画像 {'DEV' if dev else 'FULL'} | legs={len(rs)}")
    print(f"  振幅中位={rs.amp.median():.2f}ATR 持续中位={rs.dur.median():.0f}根")
    print("\n起点完成度 (占整段振幅):")
    for kk in ("p1", "p2", "p3", "p5"):
        g = rs[kk].dropna()
        print(f"  {kk}: 中位={g.median():.0%} p25={g.quantile(.25):.0%} "
              f"p75={g.quantile(.75):.0%} n={len(g)}")
    for thr in (0.5, 0.8):
        print(f"  第3根完成 >={thr:.0%}: {(rs.p3 >= thr).mean():.0%}")
    print("\n起点3根形态 (中位/占比):")
    print(f"  实体和={rs.body3.median():.2f}ATR "
          f"顺势根数中位={rs.nd.median():.0f} "
          f"收盘位置={rs.cpos3.median():.2f} "
          f"量比={rs.volr3.median():.2f}")
    print(f"  3根全顺势={(rs.nd == 3).mean():.0%} | "
          f"收盘确认={(rs.confirm.mean()):.0%}")
    print("\n整段形态:")
    print(f"  最大逆向回撤 MAE 中位={rs.mae.median():.2f}ATR "
          f"p75={rs.mae.quantile(.75):.2f}")
    print(f"  逆向收盘占比 中位={rs.opp_ratio.median():.0%}")
    print(f"  最大回吐 中位={rs.give.median():.2f}ATR "
          f"p75={rs.give.quantile(.75):.2f}")


if __name__ == "__main__":
    main()
