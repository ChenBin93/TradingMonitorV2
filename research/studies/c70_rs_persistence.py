#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C70 标的 RS 延续性与预测力 (2026-12-11, 无未来函数)

检验 relative_strength 的三段链:
  L1 自延续: IC(RS_t, RS_{t+h})
  L2 预测超额: IC(RS_t, 未来 h 日相对 BTC 超额) + 五分位单调性
  L3 预测捕获: 高 RS 组未来窗口的 up/down capture 是否 涨多跌少

不使用任何 setup — 每个交易日截面都是样本, 避免上一轮"随机 setup 噪声"问题。

因果性:
  - RS 只用 t 及之前的日线收盘 (rolling/rank)
  - 未来收益只用于评估, 不参与特征
  - 日频重采样, 非重叠取样 (步长 = h)

运行:
  python3 research/studies/c70_rs_persistence.py --dev
  python3 research/studies/c70_rs_persistence.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from research.data_loader import load_candles, daily_resample  # noqa: E402

P = {
    "horizons": (1, 3, 7),
    "rs_horizons": (1, 3, 7, 14),
    "rs_weights": (0.4, 0.2, 0.2, 0.2),
    "asym_window": 14,
    "warmup": 60,
    "dev_symbols": 12,
}


def rs_frame(closes, bench):
    mat = pd.DataFrame(closes).sort_index().ffill(limit=2).dropna()
    if bench not in mat.columns:
        return None
    rets = mat.pct_change()
    btc = mat[bench]
    # 波动归一 (与生产 relative_strength 一致): z = 收益 / (σ·√h)
    vol = rets.rolling(30, min_periods=15).std().replace(0, np.nan)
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
    w = P["asym_window"]
    up_cap = (z.where(up, 0.0).rolling(w).sum()
              .div(zb.where(up, 0.0).rolling(w).sum(), axis=0))
    dn_cap = (z.where(dn, 0.0).rolling(w).sum()
              .div(zb.where(dn, 0.0).rolling(w).sum(), axis=0))
    asym_pct = (up_cap - dn_cap).rank(axis=1, pct=True) * 100.0

    # 残差动量: 滚动 beta 剥离后, 残差均值/残差波动
    win = 30
    cov = rets.rolling(win).cov(btc)
    var = btc.rolling(win).var()
    beta = cov.div(var, axis=0)
    resid = rets.sub(beta.mul(btc, axis=0))
    resid_mom = (resid.rolling(10).mean()
                 / resid.rolling(win).std().replace(0, np.nan))
    resid_pct = resid_mom.rank(axis=1, pct=True) * 100.0
    return mat, rets, mom_pct, asym_pct, resid_pct


def rank_ic(x, y):
    """Spearman IC — 手写, 避免 scipy 依赖"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 6:
        return np.nan
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def fwd_excess(mat, bench, h):
    btc = mat[bench]
    fwd = mat.shift(-h) / mat - 1.0
    return fwd.sub(btc.shift(-h) / btc - 1.0, axis=0)


def fwd_capture(returns, bench, t, h):
    """从第 t 天开始的未来 h 日窗口, 每标的的 up/down capture"""
    sl = returns.iloc[t + 1:t + 1 + h]
    if len(sl) < h:
        return None, None
    rb = sl[bench]
    up = rb > 0
    dn = rb < 0
    up_num = sl.where(up, 0.0).sum()
    up_den = rb.where(up, 0.0).sum()
    dn_num = sl.where(dn, 0.0).sum()
    dn_den = rb.where(dn, 0.0).sum()
    up_cap = up_num / up_den if abs(up_den) > 1e-9 else pd.Series(np.nan, index=sl.columns)
    dn_cap = dn_num / dn_den if abs(dn_den) > 1e-9 else pd.Series(np.nan, index=sl.columns)
    return up_cap, dn_cap


def mean_t(xs):
    a = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(a) < 3:
        return np.nan, np.nan, len(a)
    t = a.mean() / (a.std(ddof=1) / np.sqrt(len(a))) if a.std() > 0 else np.nan
    return float(a.mean()), float(t), len(a)


def main():
    dev = "--dev" in sys.argv
    if "--long" in sys.argv:
        P["rs_horizons"] = (7, 14, 30, 60)
        P["asym_window"] = 30
    data = load_candles(timeframes=("1h",))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    bench = "BTC/USDT:USDT"
    if bench not in syms:
        syms = [bench] + syms
    closes = {s: daily_resample(data[s]["1h"])["close"] for s in syms
              if "1h" in data[s]}
    out = rs_frame(closes, bench)
    if out is None:
        raise SystemExit("RS 为空")
    mat, rets, mom, asym, resid = out
    idx = mat.index
    tag = "LONG" if "--long" in sys.argv else "SHORT"
    print(f"# C70 RS 延续性与预测力 {'DEV' if dev else 'FULL'} {tag} "
          f"{idx[0].date()} → {idx[-1].date()} | {mat.shape[1]} 标的")

    # L1 自延续
    print("\nL1 自延续 IC(RS_t, RS_{t+h})")
    for h in P["horizons"]:
        ics_m, ics_a = [], []
        for t in range(P["warmup"], len(idx) - h, h):
            ics_m.append(rank_ic(mom.iloc[t], mom.iloc[t + h]))
            ics_a.append(rank_ic(asym.iloc[t], asym.iloc[t + h]))
        mm, tm, nm = mean_t(ics_m)
        ma, ta, na = mean_t(ics_a)
        print(f"  h={h}d  mom IC {mm:+.3f} (t={tm:+.1f}, n={nm}) | "
              f"asym IC {ma:+.3f} (t={ta:+.1f}, n={na})")

    # L2 预测超额 + 五分位
    print("\nL2 预测未来超额 (相对 BTC)")
    for h in P["horizons"]:
        fwd = fwd_excess(mat, bench, h)
        ics, rows = [], []
        for t in range(P["warmup"], len(idx) - h, h):
            m = mom.iloc[t]
            f = fwd.iloc[t]
            ics.append(rank_ic(m, f))
            valid = m.notna() & f.notna()
            if valid.sum() < 10:
                continue
            q = pd.qcut(m[valid].rank(method="first"), 5, labels=False)
            for b in range(5):
                sel = q[q == b].index
                rows.append((b, float(f[sel].mean())))
        mm, tm, nm = mean_t(ics)
        print(f"  h={h}d  IC {mm:+.3f} (t={tm:+.1f}, n={nm})")
        df = pd.DataFrame(rows, columns=["q", "fwd"])
        g = df.groupby("q")["fwd"].agg(["mean", "count"])
        line = " | ".join(
            f"Q{int(q)+1} {r['mean']*100:+.2f}%" for q, r in g.iterrows())
        print(f"         {line}")

    # L3 未来捕获 (高/低 RS 组, 池化窗口以降低分母噪声)
    print("\nL3 高/低 RS 组未来捕获 (h=7d, 池化)")
    h = 7
    buckets = {"high": ([], []), "low": ([], [])}
    for t in range(P["warmup"], len(idx) - h, h):
        m = mom.iloc[t].dropna()
        if len(m) < 10:
            continue
        q = pd.qcut(m.rank(method="first"), 5, labels=False)
        sl = rets.iloc[t + 1:t + 1 + h]
        if len(sl) < h:
            continue
        rb = sl[bench].to_numpy(float)
        for tag, b in (("high", 4), ("low", 0)):
            sel = q[q == b].index
            arr = sl[sel].to_numpy(float).ravel()
            rb_rep = np.repeat(rb, len(sel))
            ok = np.isfinite(arr) & np.isfinite(rb_rep)
            buckets[tag][0].extend(arr[ok].tolist())
            buckets[tag][1].extend(rb_rep[ok].tolist())
    for tag in ("high", "low"):
        rs_arr = np.array(buckets[tag][0], float)
        rb_arr = np.array(buckets[tag][1], float)
        up = rb_arr > 0
        dn = rb_arr < 0
        if up.sum() < 30 or dn.sum() < 30:
            continue
        up_cap = rs_arr[up].mean() / rb_arr[up].mean()
        dn_cap = rs_arr[dn].mean() / rb_arr[dn].mean()
        print(f"  {tag}: up_capture {up_cap:.3f} | down_capture {dn_cap:.3f}"
              f" | asym {up_cap - dn_cap:+.3f} (n_days={len(rs_arr)})")

    # L2b 预测绝对收益 (区分 beta 与选股)
    print("\nL2b 预测未来绝对收益 (h=3d)")
    h = 3
    fabs = mat.shift(-h) / mat - 1.0
    ics = []
    for t in range(P["warmup"], len(idx) - h, h):
        ics.append(rank_ic(mom.iloc[t], fabs.iloc[t]))
    mm, tm, nm = mean_t(ics)
    print(f"  IC {mm:+.3f} (t={tm:+.1f}, n={nm})")

    # L5 残差动量 (剥离 beta) 是否预测超额
    print("\nL5 残差动量 IC (h=3d)")
    h = 3
    fwd = fwd_excess(mat, bench, h)
    ics, rows = [], []
    for t in range(P["warmup"], len(idx) - h, h):
        r = resid.iloc[t]
        f = fwd.iloc[t]
        ics.append(rank_ic(r, f))
        valid = r.notna() & f.notna()
        if valid.sum() < 10:
            continue
        q = pd.qcut(r[valid].rank(method="first"), 5, labels=False)
        for b in range(5):
            sel = q[q == b].index
            rows.append((b, float(f[sel].mean())))
    mm, tm, nm = mean_t(ics)
    print(f"  IC {mm:+.3f} (t={tm:+.1f}, n={nm})")
    g = pd.DataFrame(rows, columns=["q", "fwd"]).groupby("q")["fwd"].mean()
    print("  " + " | ".join(f"Q{int(q)+1} {v*100:+.2f}%" for q, v in g.items()))
    print("\nL4 回调条件下 IC (收盘 < MA5, h=3d)")
    h = 3
    ma5 = mat.rolling(5).mean()
    fwd = fwd_excess(mat, bench, h)
    ics = []
    for t in range(P["warmup"], len(idx) - h, h):
        pull = mat.iloc[t] < ma5.iloc[t]
        m = mom.iloc[t].where(pull)
        f = fwd.iloc[t]
        if m.notna().sum() < 10:
            continue
        ics.append(rank_ic(m, f))
    mm, tm, nm = mean_t(ics)
    print(f"  IC {mm:+.3f} (t={tm:+.1f}, n={nm})")

    # 分年 (h=3d, 只看 IC 与 top-bottom 超额)
    print("\n分年 (h=3d)")
    h = 3
    fwd = fwd_excess(mat, bench, h)
    by_year = {}
    for t in range(P["warmup"], len(idx) - h, h):
        y = idx[t].year
        m, f = mom.iloc[t], fwd.iloc[t]
        by_year.setdefault(y, []).append(rank_ic(m, f))
    for y in sorted(by_year):
        mm, tm, nm = mean_t(by_year[y])
        print(f"  {y}: IC {mm:+.3f} (t={tm:+.1f}, n={nm})")


if __name__ == "__main__":
    main()
