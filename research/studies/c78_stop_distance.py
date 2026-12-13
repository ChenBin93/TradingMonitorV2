#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C78 止损距离扫描 (2026-12-13, 无未来函数)

问题: 入场固定在 swing 价位, 止损放在 swing 外多远最好?
      严格(0.05) / 0.1 / 0.2 / 0.3 / 0.5 / 0.75 / 1.0 ATR。

设计:
  - 1H 确认 swing 趋势 + 回踩最近 swing; 入场 = swing 价位 (限价)
  - 目标 = 同周期下一个反向 swing, 距离 >=1 ATR (对所有止损相同)
  - 止损 = swing 价位 ± s×ATR
  - 最长 48 根; 冷却 24 根; 同 bar 只判止损 (目标顺序不可知)
  - 成本: 0.05 ATR/笔 (用于净期望参考)

运行: python3 research/studies/c78_stop_distance.py [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402

P = {"k": 2, "warmup": 500, "hold": 48, "cooldown": 24,
     "min_target_atr": 1.0, "target_atr": 2.0,
     "stops": (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0),
     "cost_atr": 0.05, "dev_symbols": 6}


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


def collect(df, sym):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    n = len(c)
    ph, pl = pivots(h, l, P["k"])
    lh, ph_ = last_arrays(n, ph)
    ll, pl_ = last_arrays(n, pl)
    up = (lh > ph_) & (ll > pl_)
    dn = (lh < ph_) & (ll < pl_)

    rows = []
    cool = -10 ** 9
    for t in range(P["warmup"], n - 1):
        if t < cool:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up[t]:
            side, L = 1, ll[t]
            ok = c[t - 1] > L
        elif dn[t]:
            side, L = -1, lh[t]
            ok = c[t - 1] < L
        else:
            continue
        if not np.isfinite(L) or not ok or not (l[t] <= L <= h[t]):
            continue
        target = L + P["target_atr"] * a if side == 1 else L - P["target_atr"] * a
        reward = P["target_atr"]
        for s in P["stops"]:
            stop = L - s * a if side == 1 else L + s * a
            # 同 bar 只判止损
            if (side == 1 and l[t] <= stop) or (side == -1 and h[t] >= stop):
                out, bars = "loss", 0
            else:
                out, bars = "timeout", P["hold"]
                end = min(t + P["hold"], n - 1)
                for j in range(t + 1, end + 1):
                    hs_ = (l[j] <= stop) if side == 1 else (h[j] >= stop)
                    ht = (h[j] >= target) if side == 1 else (l[j] <= target)
                    if hs_ and ht:
                        out, bars = "loss", j - t
                        break
                    if hs_:
                        out, bars = "loss", j - t
                        break
                    if ht:
                        out, bars = "win", j - t
                        break
            rows.append({"sym": sym, "s": s, "outcome": out,
                         "bars": bars, "risk": s, "reward": reward})
        cool = t + P["cooldown"]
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
    print(f"# C78 止损距离扫描 {'DEV' if dev else 'FULL'} "
          f"| signals={len(rs)//len(P['stops'])}")
    print("  止损  胜率    RR     E(R)   绝对E(ATR)  净E(R,成本0.05)")
    for s in P["stops"]:
        g = rs[rs.s == s]
        res = g[g.outcome != "timeout"]
        wr = (res.outcome == "win").mean() if len(res) else np.nan
        rr = (g.reward / g.risk).median()
        e = wr * rr - (1 - wr)
        e_atr = wr * g.reward.median() - (1 - wr) * s
        e_net = e - P["cost_atr"] / s
        print(f"  {s:4.2f}  {wr:.3f}  {rr:5.2f}  {e:+.3f}  "
              f"{e_atr:+.3f}      {e_net:+.3f}")


if __name__ == "__main__":
    main()
