#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C86 OB 合力数与 HVN/POC 共振 (2026-12-14)

问题:
  1. 一个 OB 在形成时叠加的技术共振越多 (BB/HTF位/FVG/时间位/HVN),
     首次触碰后的反转是否越强?
  2. OB 与 HVN / POC (成交量积累区) 重合, 是否更有反应?

设计:
  - 1H, 20 币; OB 来自 detect_ob
  - 首次触碰 (从正确一侧) 后: 目标 2 ATR / 区域远端-0.5 ATR, 24 根
  - 合力因子 (均在 OB 创建时判断):
      BB   = 对应布林带落在 OB ±0.2 ATR
      HTF  = 4H 已确认 pivot 落在 OB ±0.2 ATR
      FVG  = 最近 200 根内 FVG 与 OB 重叠
      TIME = 前日高/低落在 OB ±0.2 ATR
      HVN  = 最近 200 根量分布的 HVN 落在 OB ±0.2 ATR
      POC  = POC 落在 OB ±0.2 ATR
  - 报告: 按合力数 (BB/HTF/FVG/TIME/HVN) 与单因子分层

运行: python3 research/studies/c86_ob_confluence.py [--dev]
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from key_levels import bollinger_bands              # noqa: E402
from market_phase import _atr_series               # noqa: E402
from research.data_loader import load_candles       # noqa: E402
from smc import detect_fvg, detect_ob               # noqa: E402
from volume_profile import compute_volume_profile    # noqa: E402

P = {"hold": 24, "target_atr": 2.0, "stop_buf": 0.5,
     "tol_atr": 0.2, "fvg_lookback": 200, "dev_symbols": 6}


def load_cfg():
    with open("config.yaml") as f:
        c = yaml.safe_load(f) or {}
    return c.get("smc", {}), c.get("volume_profile", {})


def pivots_conf(df, k=2):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    hs, ls = pd.Series(h), pd.Series(l)
    is_h = hs == hs.rolling(2 * k + 1, center=True).max()
    is_l = ls == ls.rolling(2 * k + 1, center=True).min()
    is_h &= (hs > hs.shift(k)) | (hs > hs.shift(-k))
    is_l &= (ls < ls.shift(k)) | (ls < ls.shift(-k))
    out = []
    idx = df.index
    for i in np.flatnonzero(is_h.fillna(False).to_numpy()):
        c = int(i) + k
        if c < len(df):
            out.append((idx[c], float(h[i])))
    for i in np.flatnonzero(is_l.fillna(False).to_numpy()):
        c = int(i) + k
        if c < len(df):
            out.append((idx[c], float(l[i])))
    return out


def first_touch(df, z, atr):
    n = len(df)
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    side = 1 if z.side == "bullish" else -1
    for t in range(int(z.created_at) + 1, n - 1):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if side == 1:
            if c[t - 1] > z.top and l[t] <= z.top and h[t] >= z.bottom:
                return t, side, a
        else:
            if c[t - 1] < z.bottom and h[t] >= z.bottom and l[t] <= z.top:
                return t, side, a
    return None, None, None


def simulate(df, t, side, entry, stop, target, hold):
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    n = len(df)
    if (side == 1 and l[t] <= stop) or (side == -1 and h[t] >= stop):
        return 0, 0
    end = min(t + hold, n - 1)
    for j in range(t + 1, end + 1):
        hs = (l[j] <= stop) if side == 1 else (h[j] >= stop)
        ht = (h[j] >= target) if side == 1 else (l[j] <= target)
        if hs and ht:
            return 0, j - t
        if hs:
            return 0, j - t
        if ht:
            return 1, j - t
    return 0, hold


def collect(df1, df4, sym, smc_cfg, vp_cfg):
    o = df1["open"].to_numpy(float)
    h = df1["high"].to_numpy(float)
    l = df1["low"].to_numpy(float)
    c = df1["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df1), float)
    ma, up, lo = bollinger_bands(df1)
    bbw = (up - lo) / np.where(ma > 0, ma, np.nan)
    bbw_pct = (pd.Series(bbw).rolling(120, min_periods=120)
               .rank(pct=True) * 100).to_numpy()
    # 前日高/低
    daily = df1.resample("1D").agg({"high": "max", "low": "min"}).dropna()
    ph = daily["high"].shift(1).reindex(df1.index, method="ffill").to_numpy()
    pl = daily["low"].shift(1).reindex(df1.index, method="ffill").to_numpy()
    # 4H pivots
    piv4 = pivots_conf(df4)
    # 区域
    fvgs = detect_fvg(df1, atr, smc_cfg)
    obs = [z for z in detect_ob(df1, atr, smc_cfg) if z.kind == "OB"]
    n = len(c)
    rows = []
    for z in obs:
        i0 = int(z.created_at)
        if i0 < 50 or i0 >= n - 2:
            continue
        t, side, a = first_touch(df1, z, atr)
        if t is None:
            continue
        tol = P["tol_atr"] * a
        # BB
        band = lo[i0] if z.side == "bullish" else up[i0]
        bb = bool(np.isfinite(band) and z.bottom - tol <= band <= z.top + tol)
        # HTF 4H pivot
        ts = df1.index[i0]
        htf = any(ts0 <= ts and z.bottom - tol <= p <= z.top + tol
                  for ts0, p in piv4)
        # FVG overlap
        fvg = any(abs(f.created_at - i0) <= P["fvg_lookback"]
                  and min(z.top, f.top) >= max(z.bottom, f.bottom) - tol
                  for f in fvgs)
        # time level
        time_lv = any(np.isfinite(x) and z.bottom - tol <= x <= z.top + tol
                      for x in (ph[i0], pl[i0]))
        # HVN / POC
        prof = compute_volume_profile(df1.iloc[:i0 + 1],
                                      lookback=int(vp_cfg.get("lookback", 200)),
                                      n_bins=int(vp_cfg.get("bins", 40)))
        hvn = poc = False
        if prof:
            for nd in prof.get("hvns", []):
                if z.bottom - tol <= nd["price"] <= z.top + tol:
                    hvn = True
                    break
            poc = bool(z.bottom - tol <= prof["poc"] <= z.top + tol)
        count = int(bb) + int(htf) + int(fvg) + int(time_lv) + int(hvn)
        entry = z.top if side == 1 else z.bottom
        stop = (z.bottom - P["stop_buf"] * a if side == 1
                else z.top + P["stop_buf"] * a)
        target = (entry + P["target_atr"] * a if side == 1
                  else entry - P["target_atr"] * a)
        win, bars = simulate(df1, t, side, entry, stop, target, P["hold"])
        end2 = min(t + P["hold"], n - 1)
        if side == 1:
            mfe = (h[t:end2 + 1].max() - entry) / a
            mae = (entry - l[t:end2 + 1].min()) / a
        else:
            mfe = (entry - l[t:end2 + 1].min()) / a
            mae = (h[t:end2 + 1].max() - entry) / a
        rows.append({
            "sym": sym, "side": side, "count": count,
            "bb": bb, "htf": htf, "fvg": fvg, "time": time_lv,
            "hvn": hvn, "poc": poc,
            "win": win, "mfe": mfe, "mae": mae,
        })
    return rows


def show(tag, g):
    if len(g) < 25:
        print(f"  {tag:18s} n<25")
        return
    print(f"  {tag:18s} n={len(g):4d} WR={g.win.mean():.3f} "
          f"MFE={g.mfe.median():.2f} MAE={g.mae.median():.2f} "
          f"差={(g.mfe - g.mae).median():+.2f}")


def main():
    dev = "--dev" in sys.argv
    smc_cfg, vp_cfg = load_cfg()
    data = load_candles(timeframes=("1h", "4h"))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    rows = []
    for sym in syms:
        df1 = data[sym].get("1h")
        df4 = data[sym].get("4h")
        if df1 is None or df4 is None or len(df1) < 500:
            continue
        rows.extend(collect(df1, df4, sym, smc_cfg, vp_cfg))
    rs = pd.DataFrame(rows)
    print(f"# C86 OB 合力 × HVN/POC {'DEV' if dev else 'FULL'} "
          f"| OB首触={len(rs)}")
    print("\n按合力数 (BB+HTF+FVG+TIME+HVN):")
    for k in (0, 1, 2, 3):
        g = rs[rs["count"] == k] if k < 3 else rs[rs["count"] >= 3]
        show(f"合力={k}" + ("+" if k == 3 else ""), g)
    print("\n单因子:")
    for name in ("bb", "htf", "fvg", "time", "hvn", "poc"):
        show(f"{name}=是", rs[rs[name]])
        show(f"{name}=否", rs[~rs[name]])


if __name__ == "__main__":
    main()
