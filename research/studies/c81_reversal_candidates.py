#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C81 候选反转 K 线能否预测后续波段 (2026-12-14, 无未来函数)

修正 c79/c80 的样本选择问题:
  - 不拿“事后确认的 swing”当样本 (那已经用了未来信息)
  - 改为实时候选: 接近前 20 根低/高 + 当根反向
  - 特征: 当根及前 1-2 根 (影线/实体/收盘位置/量比/吞没/前期涨跌)
  - 标签: 从当根收盘起, 先到 +2.5 ATR 还是 -1.0 ATR (24 根)

运行: python3 research/studies/c81_reversal_candidates.py [--dev]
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

P = {"warmup": 100, "hold": 24, "cooldown": 12,
     "target_atr": 2.5, "stop_atr": 1.0,
     "near_atr": 0.5, "dev_symbols": 6}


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
    prior_low = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    prior_high = pd.Series(h).rolling(20).max().shift(1).to_numpy()
    vma = pd.Series(v).rolling(20).mean().shift(1).to_numpy()

    rows = []
    cool = -10 ** 9
    for t in range(P["warmup"], n - 1):
        if t < cool:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        for side in (1, -1):
            if side == 1:
                near = (l[t] <= prior_low[t] + P["near_atr"] * a
                        and c[t] > o[t])
            else:
                near = (h[t] >= prior_high[t] - P["near_atr"] * a
                        and c[t] < o[t])
            if not near:
                continue
            rng = max(h[t] - l[t], 1e-12)
            body = abs(c[t] - o[t])
            lower = min(o[t], c[t]) - l[t]
            upper = h[t] - max(o[t], c[t])
            close_pos = (c[t] - l[t]) / rng
            if side == -1:
                close_pos = 1 - close_pos
            # 前 1-2 根: 反向推进幅度
            run2 = 0.0
            for x in (t - 1, t - 2):
                if x < 0:
                    continue
                run2 += (o[x] - c[x]) if side == 1 else (c[x] - o[x])
            run2 /= a
            volr = v[t] / vma[t] if vma[t] and vma[t] > 0 else np.nan
            # 吞没
            engulf = False
            if t > 0:
                if side == 1:
                    engulf = (c[t] > o[t] and c[t - 1] < o[t - 1]
                              and c[t] >= o[t - 1] and o[t] <= c[t - 1])
                else:
                    engulf = (c[t] < o[t] and c[t - 1] > o[t - 1]
                              and c[t] <= o[t - 1] and o[t] >= c[t - 1])
            win = outcome(t, side, c[t], a, h, l, n)
            rows.append({
                "sym": sym, "side": side,
                "body": body / a, "close_pos": close_pos,
                "lower": lower / a, "upper": upper / a,
                "run2": run2, "volr": volr,
                "bbw_pct": bbw_pct[t], "engulf": engulf, "win": win,
            })
        cool = t + P["cooldown"]
    return rows


def show(tag, g):
    if len(g) < 50:
        return
    print(f"  {tag:22s} n={len(g):5d} P={g.win.mean():.3f}")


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
    for side, name in ((1, "多"), (-1, "空")):
        g = rs[rs.side == side]
        print(f"\n[{name}] n={len(g)} 基准 P(目标2.5ATR)={g.win.mean():.3f}")
        show("影线 >=1 ATR", g[(g.lower if side == 1 else g.upper) >= 1.0])
        show("影线 <0.3 ATR", g[(g.lower if side == 1 else g.upper) < 0.3])
        show("收盘位置 >=0.7", g[g.close_pos >= 0.7])
        show("收盘位置 <0.4", g[g.close_pos < 0.4])
        show("实体 >=0.8 ATR", g[g.body >= 0.8])
        show("实体 <0.3 ATR", g[g.body < 0.3])
        show("量比 >=1.5", g[g.volr >= 1.5])
        show("量比 <1.0", g[g.volr < 1.0])
        show("前2根反向 >=1 ATR", g[g.run2 >= 1.0])
        show("前2根反向 <0.5", g[g.run2 < 0.5])
        show("吞没", g[g.engulf])
        show("非吞没", g[~g.engulf])
        show("BBW<=30", g[g.bbw_pct <= 30])
        show("BBW>70", g[g.bbw_pct > 70])
        show("组合: 影线+收盘+量",
             g[((g.lower if side == 1 else g.upper) >= 0.8)
               & (g.close_pos >= 0.65) & (g.volr >= 1.3)])


if __name__ == "__main__":
    main()
