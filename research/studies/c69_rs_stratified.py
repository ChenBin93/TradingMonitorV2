#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C69 标的相对强弱分层验证 (2026-12-11, 无未来函数)

目的: 验证 relative_strength 的方向对齐分 (mom/asym) 在**同一个 1H 结构位
触碰 setup** 下, 是否能分层出不同的 target-before-stop 胜率。

这是探索性分层检验, 不是研究级 edge 主张:
  - 不含 GBM null / 成本 / 发布门槛; 只有置换检验 (score 随机重排)
  - 结论仅用于决定 RS 是否值得进入排序, 不得作交易依据

简化 setup (与生产 setup_model 的差异, 预先声明):
  - 只用 1H 确认 swing (k=2) 做趋势与区域, 不含 4H/1D 区域与 OB/FVG
  - 入场: 顺势回踩最近确认 swing (上升趋势踩 swing low, 下降趋势踩 swing high)
  - 出场: 固定 1.5 ATR 目标 / 0.75 ATR 止损 (RR=2), 最长 48 根 1H
  - 同一标的非重叠交易; 同价位 0.5 ATR 内 48 根内不重复入场

因果性:
  - pivot 在 i+k 才确认, 只使用 confirm_idx <= t 的 pivot
  - RS 只用 t 及之前的收盘; 横截面 rank 只在同一时刻截面上做
  - 入场后从 t+1 开始检查目标/止损 (避免同 bar 顺序不可知)

运行:
  python3 research/studies/c69_rs_stratified.py --dev
  python3 research/studies/c69_rs_stratified.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from market_phase import _atr_series            # noqa: E402
from research.data_loader import load_candles  # noqa: E402

PARAMS = {
    "k": 2,                 # swing pivot 半径
    "warmup": 500,
    "max_hold": 48,         # 1H bars
    "stop_atr": 0.75,
    "target_atr": 1.5,
    "rs_horizons": (24, 72, 168, 336),
    "rs_weights": (0.4, 0.2, 0.2, 0.2),
    "asym_window": 168,
    "n_perm": 1000,
    "dev_symbols": 6,
}


def pivot_arrays(h, l, k):
    """确认 pivot 序列 → 每根 bar 的 最近/次近 已确认 pivot"""
    n = len(h)
    hs = pd.Series(h)
    ls = pd.Series(l)
    win = 2 * k + 1
    is_h = (hs == hs.rolling(win, center=True).max())
    is_l = (ls == ls.rolling(win, center=True).min())
    is_h &= (hs > hs.shift(k)) | (hs > hs.shift(-k))
    is_l &= (ls < ls.shift(k)) | (ls < ls.shift(-k))
    hi = np.flatnonzero(is_h.fillna(False).to_numpy())
    lo = np.flatnonzero(is_l.fillna(False).to_numpy())

    def _fill(idx_arr):
        last = np.full(n, np.nan)
        prev = np.full(n, np.nan)
        cur = cur_prev = np.nan
        pos = 0
        for i in idx_arr:
            c = int(i) + k
            if c >= n:
                break
            last[pos:c] = cur
            prev[pos:c] = cur_prev
            cur_prev, cur = cur, float((h if idx_arr is hi else l)[i])
            pos = c
        last[pos:] = cur
        prev[pos:] = cur_prev
        return last, prev

    # 注意: hi 用 high 数组, lo 用 low 数组
    last_h = np.full(n, np.nan)
    prev_h = np.full(n, np.nan)
    cur = cur_prev = np.nan
    pos = 0
    for i in hi:
        c = int(i) + k
        if c >= n:
            break
        last_h[pos:c] = cur
        prev_h[pos:c] = cur_prev
        cur_prev, cur = cur, float(h[i])
        pos = c
    last_h[pos:] = cur
    prev_h[pos:] = cur_prev

    last_l = np.full(n, np.nan)
    prev_l = np.full(n, np.nan)
    cur = cur_prev = np.nan
    pos = 0
    for i in lo:
        c = int(i) + k
        if c >= n:
            break
        last_l[pos:c] = cur
        prev_l[pos:c] = cur_prev
        cur_prev, cur = cur, float(l[i])
        pos = c
    last_l[pos:] = cur
    prev_l[pos:] = cur_prev
    return last_h, prev_h, last_l, prev_l


def rr_matrices(closes, bench, P):
    """因果 RS 矩阵: 超额动量百分位 + 上下捕获不对称百分位"""
    mat = pd.DataFrame(closes).sort_index().ffill(limit=2)
    mat = mat.dropna()
    if bench not in mat.columns or len(mat) < 800:
        return None, None
    rets = mat.pct_change()
    btc = mat[bench]
    # 波动归一 (与生产一致)
    vol = rets.rolling(168, min_periods=60).std().replace(0, np.nan)
    bvol = vol[bench]
    excess = None
    for h, w in zip(P["rs_horizons"], P["rs_weights"]):
        rz = (mat / mat.shift(h) - 1.0).div(vol * np.sqrt(h))
        bz = (btc / btc.shift(h) - 1.0) / (bvol * np.sqrt(h))
        e = rz.sub(bz, axis=0) * w
        excess = e if excess is None else excess + e
    mom_pct = excess.rank(axis=1, pct=True) * 100.0

    z = rets.div(vol)
    zb = z[bench]
    up = rets[bench] > 0
    dn = rets[bench] < 0
    rs_up = z.where(up, 0.0).rolling(P["asym_window"]).sum()
    rb_up = zb.where(up, 0.0).rolling(P["asym_window"]).sum()
    rs_dn = z.where(dn, 0.0).rolling(P["asym_window"]).sum()
    rb_dn = zb.where(dn, 0.0).rolling(P["asym_window"]).sum()
    up_cap = rs_up.div(rb_up, axis=0)
    dn_cap = rs_dn.div(rb_dn, axis=0)
    asym = up_cap - dn_cap
    asym_pct = asym.rank(axis=1, pct=True) * 100.0
    return mom_pct, asym_pct


def collect_entries(df, sym, mom_pct, asym_pct, P):
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    idx = df.index
    n = len(c)
    k = P["k"]
    last_h, prev_h, last_l, prev_l = pivot_arrays(h, l, k)
    up_trend = (last_h > prev_h) & (last_l > prev_l)
    dn_trend = (last_h < prev_h) & (last_l < prev_l)

    mp = (mom_pct[sym].reindex(idx, method="ffill").to_numpy(float)
          if sym in mom_pct.columns else None)
    ap = (asym_pct[sym].reindex(idx, method="ffill").to_numpy(float)
          if sym in asym_pct.columns else None)
    if mp is None or ap is None:
        return []

    rows = []
    hold_until = -1
    last_lv = None
    last_t = -10 ** 9
    for t in range(P["warmup"], n - 1):
        if t <= hold_until:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if up_trend[t]:
            side, lv = 1, last_l[t]
            prev_close_ok = c[t - 1] > lv
        elif dn_trend[t]:
            side, lv = -1, last_h[t]
            prev_close_ok = c[t - 1] < lv
        else:
            continue
        if not np.isfinite(lv) or not prev_close_ok:
            continue
        if not (l[t] <= lv <= h[t]):
            continue
        if (last_lv is not None and abs(lv - last_lv) < 0.5 * a
                and t - last_t < P["max_hold"]):
            continue
        if not (np.isfinite(mp[t]) and np.isfinite(ap[t])):
            continue
        entry = float(lv)
        if side == 1:
            stop = entry - P["stop_atr"] * a
            target = entry + P["target_atr"] * a
        else:
            stop = entry + P["stop_atr"] * a
            target = entry - P["target_atr"] * a
        outcome = "timeout"
        end = min(t + P["max_hold"], n - 1)
        for j in range(t + 1, end + 1):
            hit_stop = (l[j] <= stop) if side == 1 else (h[j] >= stop)
            hit_tp = (h[j] >= target) if side == 1 else (l[j] <= target)
            if hit_stop and hit_tp:
                outcome = "loss"      # 同 bar 顺序不可知 → 保守
                break
            if hit_stop:
                outcome = "loss"
                break
            if hit_tp:
                outcome = "win"
                break
        dscore = (0.5 * mp[t] + 0.5 * ap[t] if side == 1
                  else 0.35 * (100.0 - mp[t]) + 0.65 * (100.0 - ap[t]))
        rows.append({
            "sym": sym, "side": "long" if side == 1 else "short",
            "ts": idx[t], "year": idx[t].year,
            "mom_pct": float(mp[t]), "asym_pct": float(ap[t]),
            "dir_score": float(dscore), "outcome": outcome,
            "entry": entry, "stop": stop, "target": target,
        })
        hold_until = end
        last_lv, last_t = lv, t
    return rows


def stats(rows):
    rs = pd.DataFrame(rows)
    if rs.empty:
        return rs, {}
    rs = rs[rs["outcome"].isin(("win", "loss", "timeout"))].copy()
    rs["win"] = (rs["outcome"] == "win").astype(int)
    rs["resolved"] = (rs["outcome"] != "timeout").astype(int)
    out = {}
    for name, g in (("all", rs),
                    ("long", rs[rs["side"] == "long"]),
                    ("short", rs[rs["side"] == "short"])):
        if g.empty:
            continue
        out[name] = {
            "n": int(len(g)),
            "resolved": int(g["resolved"].sum()),
            "win_rate": float(g["win"].sum() / max(g["resolved"].sum(), 1)),
            "timeout": float(1 - g["resolved"].mean()),
        }
    return rs, out


def bucket_table(rs, n_buckets=3):
    qs = np.linspace(0, 100, n_buckets + 1)
    cuts = np.percentile(rs["dir_score"], qs[1:-1])
    rs = rs.copy()
    rs["bucket"] = np.digitize(rs["dir_score"], cuts)
    table = []
    for b in range(n_buckets):
        g = rs[rs["bucket"] == b]
        if g.empty:
            continue
        resolved = g["resolved"].sum()
        wr = g["win"].sum() / max(resolved, 1)
        table.append({"bucket": b, "n": int(len(g)),
                      "resolved": int(resolved), "win_rate": float(wr),
                      "timeout": float(1 - g["resolved"].mean()),
                      "expectancy": float(wr * 2 - (1 - wr))})
    return rs, table, cuts


def perm_test(rs, n_perm, seed=0):
    """方向内重排 dir_score → top-bottom 胜率差的 null"""
    rng = np.random.default_rng(seed)
    obs = _gap(rs)
    if obs is None:
        return None, None
    nulls = []
    for _ in range(n_perm):
        sh = rs.copy()
        sh["dir_score"] = sh.groupby("side")["dir_score"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        g = _gap(sh)
        if g is not None:
            nulls.append(g)
    nulls = np.array(nulls)
    p = float((nulls >= obs).mean()) if len(nulls) else np.nan
    return obs, p


def _gap(rs):
    if len(rs) < 30:
        return None
    cuts = np.percentile(rs["dir_score"], [33.333, 66.667])
    lo = rs[rs["dir_score"] <= cuts[0]]
    hi = rs[rs["dir_score"] >= cuts[1]]
    if len(lo) < 10 or len(hi) < 10:
        return None

    def wr(g):
        return g["win"].sum() / max(g["resolved"].sum(), 1)

    return float(wr(hi) - wr(lo))


def main():
    dev = "--dev" in sys.argv
    P = dict(PARAMS)
    data = load_candles(timeframes=("1h",))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    bench = "BTC/USDT:USDT"
    if bench not in syms:
        syms = [bench] + syms
    daily = "--daily" in sys.argv
    if daily:
        from research.data_loader import daily_resample
        closes = {}
        for s in syms:
            df = data[s].get("1h")
            if df is not None:
                closes[s] = daily_resample(df)["close"]
        P["rs_horizons"] = (1, 3, 7, 14)
        P["asym_window"] = 14
    else:
        closes = {s: data[s]["1h"]["close"] for s in syms
                  if "1h" in data[s]}
    mom_pct, asym_pct = rr_matrices(closes, bench, P)
    if daily and mom_pct is not None:
        # 日线收盘在当日结束时才可用 → 次日才允许使用
        mom_pct = mom_pct.shift(1)
        asym_pct = asym_pct.shift(1)
    if mom_pct is None:
        raise SystemExit("RS 矩阵为空")

    rows = []
    for sym in syms:
        df = data[sym].get("1h")
        if df is None or len(df) < P["warmup"] + 100:
            continue
        rows.extend(collect_entries(df, sym, mom_pct, asym_pct, P))

    rs, summary = stats(rows)
    if rs.empty:
        raise SystemExit("无交易样本")
    rs, table, cuts = bucket_table(rs)
    gap, p = perm_test(rs, P["n_perm"])

    print(f"# C69 RS 分层验证 { 'DEV' if dev else 'FULL' }"
          f" RS={'daily' if daily else '1h'}")
    print(f"样本: {len(rs)} 笔 | 标的 {rs['sym'].nunique()} | "
          f"{rs['ts'].min()} → {rs['ts'].max()}")
    for k, v in summary.items():
        print(f"  {k}: n={v['n']} resolved={v['resolved']} "
              f"win={v['win_rate']:.3f} timeout={v['timeout']:.3f}")
    print("\n按 dir_score 三分位:")
    for row in table:
        print(f"  b{row['bucket']}: n={row['n']} resolved={row['resolved']} "
              f"WR={row['win_rate']:.3f} timeout={row['timeout']:.3f} "
              f"E(RR2)={row['expectancy']:+.3f}")
    print(f"\nTop-Bottom 胜率差 = {gap:+.3f}, 置换 p = {p:.4f} "
          f"({P['n_perm']} 次)")

    print("\n分方向:")
    for side in ("long", "short"):
        g = rs[rs["side"] == side]
        if g.empty:
            continue
        _, t, _ = bucket_table(g)
        print(f"  {side}:")
        for row in t:
            print(f"    b{row['bucket']}: n={row['n']} "
                  f"WR={row['win_rate']:.3f} E={row['expectancy']:+.3f}")

    print("\n分年 (全样本三分位):")
    for y in sorted(rs["year"].unique()):
        g = rs[rs["year"] == y]
        if len(g) < 30:
            continue
        _, t, _ = bucket_table(g)
        line = " | ".join(f"b{r['bucket']} WR={r['win_rate']:.3f} n={r['n']}"
                          for r in t)
        print(f"  {y}: {line}")


if __name__ == "__main__":
    main()
