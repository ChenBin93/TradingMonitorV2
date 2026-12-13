#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C71 波动压缩/扩张分层验证 (2026-12-13, 无未来函数)

问题:
  1. 入场时处于波动压缩, 是否更容易在随后几根出现扩张?
  2. 压缩入场的 target-before-stop 胜率/期望是否更好?
  3. 两套定义: A=布林带宽度分位, B=ATR 分位; 扩张: A=20根区间突破,
     B=ATR 跳升 1.5x

setup(与 c69 相同, 简化): 1H 确认 swing 趋势 + 顺势回踩最近 swing;
出场 1.5 ATR / 0.75 ATR, 最长 48 根。

因果性:
  - 压缩/扩张分位只用 t 及之前的已收盘 bar (rolling.rank)
  - 入场后 3 根内的扩张只作为诊断标签, 不参与入场
  - 结果从 t+1 开始检查

运行:
  python3 research/studies/c71_vol_compression.py --dev
  python3 research/studies/c71_vol_compression.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from key_levels import bollinger_bands              # noqa: E402
from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles      # noqa: E402

P = {
    "k": 2,
    "warmup": 500,
    "max_hold": 48,
    "stop_atr": 0.75,
    "target_atr": 1.5,
    "pct_window": 120,
    "comp_pct": 30.0,
    "range_n": 20,
    "expand_k": 3,
    "atr_jump": 1.5,
    "n_perm": 500,
    "dev_symbols": 6,
}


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


def pct_rank(x, window):
    return (pd.Series(x).rolling(window, min_periods=window)
            .rank(pct=True) * 100.0).to_numpy()


def expand_within(t, side, close, prior_high, prior_low, atr, k, jump):
    """入场后 k 根内: 收盘越界 或 ATR 跳升"""
    n = len(close)
    brk = False
    for j in range(t + 1, min(t + k, n - 1) + 1):
        if side == 1 and close[j] > prior_high[t]:
            brk = True
            break
        if side == -1 and close[j] < prior_low[t]:
            brk = True
            break
    jmp = False
    for j in range(t + 1, min(t + k, n - 1) + 1):
        lo_i = max(0, j - 6)
        if j - 12 < 0:
            continue
        recent = atr[j - 5:j + 1].mean()
        prior = atr[j - 11:j - 5].mean()
        if prior > 0 and recent >= jump * prior:
            jmp = True
            break
    return brk, jmp


def collect(df, sym):
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    ma, up, lo = bollinger_bands(df)
    bbw = (up - lo) / np.where(ma > 0, ma, np.nan)
    atr_pct = pct_rank(atr, P["pct_window"])
    bbw_pct = pct_rank(bbw, P["pct_window"])
    prior_high = pd.Series(h).rolling(P["range_n"]).max().shift(1).to_numpy()
    prior_low = pd.Series(l).rolling(P["range_n"]).min().shift(1).to_numpy()
    lh, ph, ll, pl = pivot_arrays(h, l, P["k"])
    idx = df.index
    n = len(c)
    up_trend = (lh > ph) & (ll > pl)
    dn_trend = (lh < ph) & (ll < pl)

    rows = []
    hold_until = -1
    for t in range(P["warmup"], n - 1):
        if t <= hold_until:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up_trend[t]:
            side, lv = 1, ll[t]
            ok = c[t - 1] > lv
        elif dn_trend[t]:
            side, lv = -1, lh[t]
            ok = c[t - 1] < lv
        else:
            continue
        if not np.isfinite(lv) or not ok:
            continue
        if not (l[t] <= lv <= h[t]):
            continue
        if not (np.isfinite(bbw_pct[t]) and np.isfinite(atr_pct[t])):
            continue
        entry = float(lv)
        stop = entry - P["stop_atr"] * a if side == 1 else entry + P["stop_atr"] * a
        target = entry + P["target_atr"] * a if side == 1 else entry - P["target_atr"] * a
        outcome = "timeout"
        bars = P["max_hold"]
        end = min(t + P["max_hold"], n - 1)
        for j in range(t + 1, end + 1):
            hit_stop = (l[j] <= stop) if side == 1 else (h[j] >= stop)
            hit_tp = (h[j] >= target) if side == 1 else (l[j] <= target)
            if hit_stop and hit_tp:
                outcome, bars = "loss", j - t
                break
            if hit_stop:
                outcome, bars = "loss", j - t
                break
            if hit_tp:
                outcome, bars = "win", j - t
                break
        end2 = min(t + bars, n - 1)
        if side == 1:
            mfe = (h[t + 1:end2 + 1].max() - entry) / a if end2 > t else 0
            mae = (entry - l[t + 1:end2 + 1].min()) / a if end2 > t else 0
        else:
            mfe = (entry - l[t + 1:end2 + 1].min()) / a if end2 > t else 0
            mae = (h[t + 1:end2 + 1].max() - entry) / a if end2 > t else 0
        brk, jmp = expand_within(t, side, c, prior_high, prior_low,
                                 atr, P["expand_k"], P["atr_jump"])
        rows.append({
            "sym": sym, "side": "long" if side == 1 else "short",
            "year": idx[t].year, "outcome": outcome, "bars": bars,
            "mfe": float(mfe), "mae": float(mae),
            "compA": bool(bbw_pct[t] <= P["comp_pct"]),
            "compB": bool(atr_pct[t] <= P["comp_pct"]),
            "expA": brk, "expB": jmp,
            "bbw_pct": float(bbw_pct[t]), "atr_pct": float(atr_pct[t]),
        })
        hold_until = end
    return rows


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 20:
        return np.nan
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def stat(g):
    if len(g) == 0:
        return None
    res = g[g["outcome"] != "timeout"]
    wr = (res["outcome"] == "win").mean() if len(res) else np.nan
    return {
        "n": len(g), "wr": wr,
        "timeout": (g["outcome"] == "timeout").mean(),
        "E": wr * 2 - (1 - wr) if len(res) else np.nan,
        "bars": res["bars"].mean() if len(res) else np.nan,
        "mfe": g["mfe"].mean(), "mae": g["mae"].mean(),
    }


def show(tag, g):
    s = stat(g)
    if s is None:
        print(f"  {tag}: n=0")
        return
    print(f"  {tag}: n={s['n']} WR={s['wr']:.3f} "
          f"timeout={s['timeout']:.3f} E={s['E']:+.3f} "
          f"bars={s['bars']:.1f} MFE={s['mfe']:.2f} MAE={s['mae']:.2f}")


def perm_diff(df, mask_col, n_perm, seed=0):
    """组间胜率差的置换 p (方向内重排标签)"""
    rng = np.random.default_rng(seed)
    obs = _diff(df, mask_col)
    if obs is None:
        return None, None
    nulls = []
    for _ in range(n_perm):
        sh = df.copy()
        sh[mask_col] = sh.groupby("side")[mask_col].transform(
            lambda s: rng.permutation(s.to_numpy()))
        d = _diff(sh, mask_col)
        if d is not None:
            nulls.append(d)
    return obs, float((np.array(nulls) >= obs).mean()) if nulls else np.nan


def _diff(df, col):
    a = df[df[col]]
    b = df[~df[col]]
    if len(a) < 20 or len(b) < 20:
        return None
    ra = a[a.outcome != "timeout"]
    rb = b[b.outcome != "timeout"]
    if len(ra) < 10 or len(rb) < 10:
        return None
    return float((ra.outcome == "win").mean()
                 - (rb.outcome == "win").mean())


def main():
    dev = "--dev" in sys.argv
    if "--k12" in sys.argv:
        P["expand_k"] = 12
    if "--strict" in sys.argv:
        P["comp_pct"] = 20.0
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
    if rs.empty:
        raise SystemExit("无样本")
    print(f"# C71 波动压缩/扩张 {'DEV' if dev else 'FULL'} "
          f"{rs['year'].min()}-{rs['year'].max()} | {rs['sym'].nunique()} 标的 "
          f"| n={len(rs)}")
    show("baseline", rs)

    print("\n[1] 压缩 → 3 根内扩张概率")
    for comp, exp in (("compA", "expA"), ("compB", "expB")):
        c1 = rs[rs[comp]]
        c0 = rs[~rs[comp]]
        print(f"  {comp}: P({exp}|压缩)={c1[exp].mean():.3f} "
              f"(n={len(c1)}) vs P({exp}|非压缩)={c0[exp].mean():.3f} "
              f"(n={len(c0)})")

    print("\n[2] 按压缩分层")
    for comp in ("compA", "compB"):
        show(f"{comp}=是", rs[rs[comp]])
        show(f"{comp}=否", rs[~rs[comp]])

    print("\n[3] 压缩 × 扩张 (A)")
    for comp in (True, False):
        for exp in (True, False):
            show(f"compA={comp} expA={exp}",
                 rs[(rs.compA == comp) & (rs.expA == exp)])
    print("\n[4] 压缩 × 扩张 (B)")
    for comp in (True, False):
        for exp in (True, False):
            show(f"compB={comp} expB={exp}",
                 rs[(rs.compB == comp) & (rs.expB == exp)])

    print("\n[5] 分年")
    for y in sorted(rs["year"].unique()):
        g = rs[rs.year == y]
        if len(g) < 50:
            continue
        print(f"  {y}:")
        show("    all", g)
        show("    compA", g[g.compA])
        show("    compB", g[g.compB])

    print("\n[7] 目标时间 (仅赢单; 目标距离固定 1.5 ATR)")
    w = rs[rs.outcome == "win"]
    print(f"  winners n={len(w)}  median bars={w.bars.median():.1f} "
          f"mean={w.bars.mean():.1f}")
    print(f"  IC(bars, ATR分位)={spearman(w.bars, w.atr_pct):+.3f} | "
          f"IC(bars, BBW分位)={spearman(w.bars, w.bbw_pct):+.3f}")
    for col in ("atr_pct", "bbw_pct"):
        q = pd.qcut(w[col], 5, labels=False, duplicates="drop")
        med = w.groupby(q)["bars"].median()
        line = " | ".join(f"Q{int(k)+1} {v:.1f}根" for k, v in med.items())
        print(f"  {col}: {line}")
    print(f"  压缩A赢单 bars={w[w.compA].bars.median():.1f} "
          f"vs 非压缩 {w[~w.compA].bars.median():.1f}")
    print(f"  压缩B赢单 bars={w[w.compB].bars.median():.1f} "
          f"vs 非压缩 {w[~w.compB].bars.median():.1f}")

    print("\n[6] 置换检验 (压缩 vs 非压缩 胜率差)")
    for comp in ("compA", "compB"):
        obs, p = perm_diff(rs, comp, P["n_perm"])
        print(f"  {comp}: diff={obs:+.3f} p={p:.3f}")


if __name__ == "__main__":
    main()
