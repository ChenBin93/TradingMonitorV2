#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C77 入场精度 × 止损缓冲 (2026-12-13, 无未来函数)

问题:
  1. 1H 区域入场: 中心 vs 止损侧边缘 vs 边缘+确认, 成交率/胜率/RR/E 如何?
  2. 止损: 严格(边缘+0.05ATR) vs 缓冲(+0.5ATR), 哪个期望更好?

设计:
  - 1H 确认 swing 趋势 + 回踩最近 swing (同 c69)
  - 区域 = swing 价位 ±0.1 ATR
  - 入场模式:
      center  = swing 价位 (触及即成交)
      edge    = 止损侧边缘 (空: L+0.1A; 多: L-0.1A), 3 根内触及才成交
      confirm = 触及后 3 根内收盘回到 swing 另一侧, 按该收盘入场
  - 止损: 区域远端 + buffer (0.05 严格 / 0.5 缓冲)
  - 目标: 同周期下一个反向 swing (距离 ≥1 ATR)
  - 最长 48 根; 冷却 24 根

运行: python3 research/studies/c77_entry_stop.py [--dev]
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
     "zone_atr": 0.1, "min_target_atr": 1.0,
     "buffers": (0.05, 0.5), "dev_symbols": 6}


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


def same_bar(entry_bar, side, stop, target, h, l):
    """入场 bar 内只判止损 (目标同 bar 顺序不可知, 不计赢)"""
    if side == -1:
        return "loss" if h[entry_bar] >= stop else None
    return "loss" if l[entry_bar] <= stop else None


def simulate(entry_bar, entry, side, stop, target, h, l, n):
    end = min(entry_bar + P["hold"], n - 1)
    for j in range(entry_bar + 1, end + 1):
        hs_ = (l[j] <= stop) if side == 1 else (h[j] >= stop)
        ht = (h[j] >= target) if side == 1 else (l[j] <= target)
        if hs_ and ht:
            return "loss", j - entry_bar
        if hs_:
            return "loss", j - entry_bar
        if ht:
            return "win", j - entry_bar
    return "timeout", P["hold"]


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
    for t in range(P["warmup"], n - 2):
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
        if not np.isfinite(L) or not ok:
            continue
        z = P["zone_atr"] * a
        lo_z, hi_z = L - z, L + z
        # 触及区域
        if not (l[t] <= hi_z and h[t] >= lo_z):
            continue
        # 目标: 同周期下一个反向 swing, 距离 >= min
        if side == 1:
            cand = [p for conf, p in ph if conf <= t
                    and p > L + P["min_target_atr"] * a]
            if not cand:
                continue
            target = min(cand)
            far_edge = lo_z
        else:
            cand = [p for conf, p in pl if conf <= t
                    and p < L - P["min_target_atr"] * a]
            if not cand:
                continue
            target = max(cand)
            far_edge = hi_z
        for buf in P["buffers"]:
            stop = far_edge - buf * a if side == 1 else far_edge + buf * a
            # center: 触及即按 L 成交
            entry_bar, entry = t, L
            sb = same_bar(entry_bar, side, stop, target, h, l)
            if sb is not None:
                out, bars = sb, 0
            else:
                out, bars = simulate(entry_bar, entry, side, stop, target,
                                     h, l, n)
            rows.append({"sym": sym, "mode": "center", "buf": buf,
                         "side": side, "filled": True, "outcome": out,
                         "bars": bars, "risk": abs(entry - stop) / a,
                         "reward": abs(target - entry) / a})
            # edge: 止损侧边缘, 3 根内触及
            edge = hi_z if side == -1 else lo_z
            eb = None
            for j in range(t, min(t + 3, n)):
                if (h[j] >= edge) if side == -1 else (l[j] <= edge):
                    eb = j
                    break
            if eb is not None:
                sb2 = same_bar(eb, side, stop, target, h, l)
                if sb2 is not None:
                    out2, bars2 = sb2, 0
                else:
                    out2, bars2 = simulate(eb, edge, side, stop, target,
                                           h, l, n)
                rows.append({"sym": sym, "mode": "edge", "buf": buf,
                             "side": side, "filled": True, "outcome": out2,
                             "bars": bars2, "risk": abs(edge - stop) / a,
                             "reward": abs(target - edge) / a})
            else:
                rows.append({"sym": sym, "mode": "edge", "buf": buf,
                             "side": side, "filled": False,
                             "outcome": None, "bars": 0,
                             "risk": np.nan, "reward": np.nan})
            # confirm: 3 根内收盘回到 swing 另一侧
            cb = None
            for j in range(t + 1, min(t + 4, n)):
                if (side == -1 and c[j] < L) or (side == 1 and c[j] > L):
                    cb = j
                    break
            if cb is not None:
                entry_c = c[cb]
                if (side == -1 and entry_c > stop) or (side == 1 and entry_c < stop):
                    out3, bars3 = "loss", 0
                else:
                    out3, bars3 = simulate(cb, entry_c, side, stop, target, h, l, n)
                rows.append({"sym": sym, "mode": "confirm", "buf": buf,
                             "side": side, "filled": True, "outcome": out3,
                             "bars": bars3, "risk": abs(entry_c - stop) / a,
                             "reward": abs(target - entry_c) / a})
            else:
                rows.append({"sym": sym, "mode": "confirm", "buf": buf,
                             "side": side, "filled": False,
                             "outcome": None, "bars": 0,
                             "risk": np.nan, "reward": np.nan})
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
    print(f"# C77 入场精度 × 止损缓冲 {'DEV' if dev else 'FULL'} "
          f"| signals={len(rs)//(len(P['buffers'])*3)}")
    for buf in P["buffers"]:
        print(f"\n止损缓冲 {buf:.2f} ATR:")
        for mode in ("center", "edge", "confirm"):
            g = rs[(rs["buf"] == buf) & (rs["mode"] == mode)]
            filled = g[g["filled"]]
            res = filled[filled.outcome != "timeout"]
            wr = (res.outcome == "win").mean() if len(res) else np.nan
            rr = (filled.reward / filled.risk).median() if len(filled) else np.nan
            e = wr * rr - (1 - wr) if len(res) and np.isfinite(rr) else np.nan
            print(f"  {mode:8s}: fill={filled.shape[0]/max(len(g),1):.2f} "
                  f"n={len(filled)} WR={wr:.3f} RR中位={rr:.2f} "
                  f"E={e:+.3f} 风险中位={filled.risk.median():.2f}ATR")


if __name__ == "__main__":
    main()
