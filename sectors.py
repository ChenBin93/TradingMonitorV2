#!/usr/bin/env python3
"""板块共振 — 基于手工板块表的横截面动量

只用已收盘 1H 收盘价 (与 RS 同口径):
  - z = 3D 收益 / (小时波动 × √h)   (波动归一)
  - sector_mom     = 板块成员 z 均值 (剔除自身? 这里包含自身, 成员≥3)
  - sector_breadth = 板块内 z>0 的占比
  - sector_rel     = 个股 z − 板块均值 (板块内相对强弱)

未收录板块表的币不参与板块因子 (返回空), 不影响原有 RS。
"""
import json

import numpy as np

DEFAULT_PATH = "data/sectors.json"


def load_map(path=DEFAULT_PATH):
    try:
        with open(path) as f:
            d = json.load(f)
        m = d.get("map") if isinstance(d, dict) else {}
        return m or {}
    except Exception:
        return {}


def z_return(series, hours=72, sigma_window=240):
    """3D 波动归一收益; 数据不足返回 None"""
    if series is None or len(series) < hours + 10:
        return None
    s = series.dropna()
    if len(s) < hours + 10:
        return None
    ret = float(s.iloc[-1] / s.iloc[-1 - hours] - 1.0)
    r = np.log(s).diff().dropna()
    sigma = float(r.tail(sigma_window).std())
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    return ret / (sigma * np.sqrt(hours))


def compute(closes, sector_map, min_members=3):
    """{sym: {sector, sector_mom, sector_breadth, sector_n, sector_rel}}"""
    if not closes or not sector_map:
        return {}
    z = {}
    for sym, s in closes.items():
        base = sym.split("/")[0]
        sec = sector_map.get(base)
        if not sec:
            continue
        zz = z_return(s)
        if zz is not None:
            z[sym] = (sec, float(zz))
    if not z:
        return {}
    groups = {}
    for sym, (sec, zz) in z.items():
        groups.setdefault(sec, []).append((sym, zz))
    out = {}
    for sec, arr in groups.items():
        if len(arr) < min_members:
            continue
        zs = np.array([a[1] for a in arr])
        mom = float(zs.mean())
        breadth = float((zs > 0).mean())
        for sym, zz in arr:
            out[sym] = {
                "sector": sec,
                "sector_mom": mom,
                "sector_breadth": breadth,
                "sector_n": len(arr),
                "sector_rel": float(zz - mom),
            }
    return out
