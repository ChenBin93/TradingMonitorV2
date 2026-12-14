#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C85 OB/FVG 与布林带重合的有效性 (2026-12-14)

问题: 区域首次被触碰时, 若与布林带(多:下轨 / 空:上轨)重合,
      后续反转是否更强?

设计:
  - 1H, 20 币; detect_fvg + detect_ob 直接取区域 (因果)
  - 首次触碰: 创建后第一根从正确一侧进入区域的 bar
  - 重合: 对应布林带线落在区域 ±0.2 ATR 内
  - 入场: 区域近端 (多: top / 空: bottom)
  - 止损: 区域远端 ∓0.5 ATR; 目标: 入场 ±2 ATR; 视界 24 根
  - 指标: 胜率、MFE/MAE、MFE-MAE

运行: python3 research/studies/c85_bb_overlap.py [--dev]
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

P = {"hold": 24, "target_atr": 2.0, "stop_buf": 0.5,
     "tol_atr": 0.2, "dev_symbols": 6}


def load_smc_cfg():
    with open("config.yaml") as f:
        return (yaml.safe_load(f) or {}).get("smc", {})


def collect(df, sym, smc_cfg):
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = np.asarray(_atr_series(df), float)
    ma, up, lo = bollinger_bands(df)
    n = len(c)
    zones = detect_fvg(df, atr, smc_cfg) + detect_ob(df, atr, smc_cfg)
    rows = []
    for z in zones:
        i0 = int(z.created_at)
        if i0 < 50 or i0 >= n - 2:
            continue
        side = 1 if z.side == "bullish" else -1
        # 首次从正确一侧进入
        t = None
        for x in range(i0 + 1, n - 1):
            if side == 1:
                if c[x - 1] > z.top and l[x] <= z.top and h[x] >= z.bottom:
                    t = x
                    break
            else:
                if c[x - 1] < z.bottom and h[x] >= z.bottom and l[x] <= z.top:
                    t = x
                    break
        if t is None:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        band = lo[t] if side == 1 else up[t]
        tol = P["tol_atr"] * a
        overlap = (z.bottom - tol <= band <= z.top + tol)
        band0 = lo[i0] if side == 1 else up[i0]
        overlap_create = (z.bottom - tol <= band0 <= z.top + tol)
        entry = z.top if side == 1 else z.bottom
        stop = (z.bottom - P["stop_buf"] * a if side == 1
                else z.top + P["stop_buf"] * a)
        target = (entry + P["target_atr"] * a if side == 1
                  else entry - P["target_atr"] * a)
        # 触碰 bar 已扫止损
        if (side == 1 and l[t] <= stop) or (side == -1 and h[t] >= stop):
            win, bars = 0, 0
        else:
            win, bars = 0, P["hold"]
            end = min(t + P["hold"], n - 1)
            for j in range(t + 1, end + 1):
                hs = (l[j] <= stop) if side == 1 else (h[j] >= stop)
                ht = (h[j] >= target) if side == 1 else (l[j] <= target)
                if hs and ht:
                    win, bars = 0, j - t
                    break
                if hs:
                    win, bars = 0, j - t
                    break
                if ht:
                    win, bars = 1, j - t
                    break
        end2 = min(t + P["hold"], n - 1)
        if side == 1:
            mfe = (h[t:end2 + 1].max() - entry) / a
            mae = (entry - l[t:end2 + 1].min()) / a
        else:
            mfe = (entry - l[t:end2 + 1].min()) / a
            mae = (h[t:end2 + 1].max() - entry) / a
        rows.append({
            "sym": sym, "kind": z.kind, "side": side,
            "overlap": overlap, "overlap_create": overlap_create,
            "win": win, "bars": bars,
            "mfe": mfe, "mae": mae, "width": (z.top - z.bottom) / a,
        })
    return rows


def stat(g):
    if len(g) < 30:
        return None
    return (len(g), g.win.mean(), g.mfe.median(), g.mae.median(),
            (g.mfe - g.mae).median())


def show(tag, g):
    s = stat(g)
    if s is None:
        print(f"  {tag:16s} n<30")
        return
    print(f"  {tag:16s} n={s[0]:5d} WR={s[1]:.3f} "
          f"MFE={s[2]:.2f} MAE={s[3]:.2f} 差={s[4]:+.2f}")


def main():
    dev = "--dev" in sys.argv
    smc_cfg = load_smc_cfg()
    data = load_candles(timeframes=("1h",))
    syms = sorted([s for s in data if s.endswith(":USDT")])
    if dev:
        syms = syms[:P["dev_symbols"]]
    rows = []
    for sym in syms:
        df = data[sym].get("1h")
        if df is None or len(df) < 500:
            continue
        rows.extend(collect(df, sym, smc_cfg))
    rs = pd.DataFrame(rows)
    print(f"# C85 OB/FVG × 布林带重合 {'DEV' if dev else 'FULL'} "
          f"| zones={len(rs)}")
    print("\n多单 (区域=支撑, 看下轨):")
    print("  [触碰时重合]")
    for tag, mask in (("重合", rs.overlap), ("不重合", ~rs.overlap)):
        show(tag, rs[(rs.side == 1) & mask])
    print("  [创建时重合]")
    for tag, mask in (("重合", rs.overlap_create),
                      ("不重合", ~rs.overlap_create)):
        show(tag, rs[(rs.side == 1) & mask])
    print("  按类型 (触碰时):")
    for kind in ("OB", "FVG"):
        for tag, mask in (("重合", rs.overlap), ("不重合", ~rs.overlap)):
            show(f"{kind}-{tag}",
                 rs[(rs.side == 1) & (rs.kind == kind) & mask])
    print("  按类型 (创建时):")
    for kind in ("OB", "FVG"):
        for tag, mask in (("重合", rs.overlap_create),
                          ("不重合", ~rs.overlap_create)):
            show(f"{kind}-{tag}",
                 rs[(rs.side == 1) & (rs.kind == kind) & mask])

    print("\n空单 (区域=阻力, 看上轨):")
    print("  [触碰时重合]")
    for tag, mask in (("重合", rs.overlap), ("不重合", ~rs.overlap)):
        show(tag, rs[(rs.side == -1) & mask])
    print("  [创建时重合]")
    for tag, mask in (("重合", rs.overlap_create),
                      ("不重合", ~rs.overlap_create)):
        show(tag, rs[(rs.side == -1) & mask])
    print("  按类型 (触碰时):")
    for kind in ("OB", "FVG"):
        for tag, mask in (("重合", rs.overlap), ("不重合", ~rs.overlap)):
            show(f"{kind}-{tag}",
                 rs[(rs.side == -1) & (rs.kind == kind) & mask])
    print("  按类型 (创建时):")
    for kind in ("OB", "FVG"):
        for tag, mask in (("重合", rs.overlap_create),
                          ("不重合", ~rs.overlap_create)):
            show(f"{kind}-{tag}",
                 rs[(rs.side == -1) & (rs.kind == kind) & mask])


if __name__ == "__main__":
    main()
