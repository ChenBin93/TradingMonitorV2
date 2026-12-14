#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C79 波段启动 K 线特征 (2026-12-14, 描述性)

问题: 能引发一个波段 (>=2.5 ATR) 的起点 K 线 / 2-3 根组合, 有什么特征?

方法:
  - 1H, 20 币; zigzag (k=2) 得到每段 leg
  - 起点 pivot 后第一根顺势 K 线 j (最多等 3 根)
  - 特征: 实体/振幅/收盘位置/影线、量比、BBW 分位、ATR 分位、
          3 根组合 (顺势根数/实体和/振幅扩张)、吞没、前一段方向
  - 标签: leg 振幅 >=2.5 ATR 为"大波段", 比较特征与命中率

运行: python3 research/studies/c79_swing_start_bars.py [--dev]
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

P = {"k": 2, "warmup": 300, "big_atr": 2.5, "dev_symbols": 6}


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

    rows = []
    for m in range(1, len(seq) - 1):
        i1, p1, t1 = seq[m]
        i2, p2, t2 = seq[m + 1]
        if i1 < P["warmup"] or i2 <= i1:
            continue
        a = atr[i1]
        if not np.isfinite(a) or a <= 0:
            continue
        amp = abs(p2 - p1) / a
        direction = 1 if t2 > 0 else -1
        # 起点后第一根顺势 K 线
        j = None
        for x in range(i1, min(i1 + 4, n - 3)):
            if (direction == 1 and c[x] > o[x]) or (
                    direction == -1 and c[x] < o[x]):
                j = x
                break
        if j is None:
            continue
        rng = max(h[j] - l[j], 1e-12)
        body = abs(c[j] - o[j])
        upper = h[j] - max(o[j], c[j])
        lower = min(o[j], c[j]) - l[j]
        close_pos = (c[j] - l[j]) / rng
        if direction == -1:
            close_pos = 1 - close_pos
        vol_ma = v[max(0, j - 20):j].mean()
        vol_ratio = v[j] / vol_ma if vol_ma > 0 else np.nan
        # 3 根组合
        j3 = min(j + 3, n)
        signed = 0.0
        n_dir = 0
        for x in range(j, j3):
            d = (c[x] - o[x]) if direction == 1 else (o[x] - c[x])
            signed += d
            if (direction == 1 and c[x] > o[x]) or (
                    direction == -1 and c[x] < o[x]):
                n_dir += 1
        body3 = signed / a
        rng3 = max(h[j:j3].max() - l[j:j3].min(), 1e-12)
        prior_rng = max(h[max(0, j - 3):j].max() - l[max(0, j - 3):j].min(),
                        1e-12)
        rng_exp = rng3 / prior_rng
        # 吞没
        engulf = False
        if j > 0:
            if direction == 1:
                engulf = (c[j] > o[j] and c[j - 1] < o[j - 1]
                          and c[j] >= o[j - 1] and o[j] <= c[j - 1])
            else:
                engulf = (c[j] < o[j] and c[j - 1] > o[j - 1]
                          and c[j] <= o[j - 1] and o[j] >= c[j - 1])
        rows.append({
            "sym": sym, "dir": direction, "amp": amp,
            "big": amp >= P["big_atr"],
            "body_atr": body / a, "close_pos": close_pos,
            "upper_atr": upper / a, "lower_atr": lower / a,
            "vol_ratio": vol_ratio, "bbw_pct": bbw_pct[j],
            "atr_pct": atr_pct[j], "body3_atr": body3,
            "n_dir": n_dir, "rng_exp": rng_exp, "engulf": engulf,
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
    rs = pd.DataFrame(rows).dropna()
    print(f"# C79 波段启动 K 线 {'DEV' if dev else 'FULL'} | legs={len(rs)} "
          f"| P(big)={rs.big.mean():.3f}")
    big, small = rs[rs.big], rs[~rs.big]
    print("\n特征中位 (大波段 vs 小波段):")
    for col in ("body_atr", "close_pos", "vol_ratio", "bbw_pct",
                "atr_pct", "body3_atr", "n_dir", "rng_exp"):
        print(f"  {col:10s}: {big[col].median():6.2f} vs "
              f"{small[col].median():6.2f}")
    print(f"  engulf    : {big.engulf.mean():.3f} vs "
          f"{small.engulf.mean():.3f}")

    def hit(name, mask):
        g = rs[mask]
        print(f"  {name:24s} n={len(g):5d} P(big)={g.big.mean():.3f}")

    print("\n条件命中率:")
    hit("实体 >=1.0 ATR", rs.body_atr >= 1.0)
    hit("实体 <0.4 ATR", rs.body_atr < 0.4)
    hit("收盘位置 >=0.75", rs.close_pos >= 0.75)
    hit("收盘位置 <0.4", rs.close_pos < 0.4)
    hit("量比 >=1.5", rs.vol_ratio >= 1.5)
    hit("量比 <1.0", rs.vol_ratio < 1.0)
    hit("BBW <=30 分位", rs.bbw_pct <= 30)
    hit("BBW >70 分位", rs.bbw_pct > 70)
    hit("ATR <=30 分位", rs.atr_pct <= 30)
    hit("ATR >70 分位", rs.atr_pct > 70)
    hit("3根实体和 >=2 ATR", rs.body3_atr >= 2.0)
    hit("3根实体和 <1 ATR", rs.body3_atr < 1.0)
    hit("3根全顺势", rs.n_dir == 3)
    hit("<=1根顺势", rs.n_dir <= 1)
    hit("振幅扩张 >=1.5", rs.rng_exp >= 1.5)
    hit("振幅扩张 <1.0", rs.rng_exp < 1.0)
    hit("吞没", rs.engulf)
    hit("非吞没", ~rs.engulf)


if __name__ == "__main__":
    main()
