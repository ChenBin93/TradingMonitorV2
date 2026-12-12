#!/usr/bin/env python3
"""5M 价格行为 (PA) 检测 — 只用于推送时机, 不参与评分

检测最近一根已收盘 5M bar 的形态:
  - 吞没 (看涨/看跌)
  - Pin bar / 拒绝影线
  - 强收盘 (实体 ≥0.5ATR 且收在极值)
  - 微观突破 (收盘越过前 N 根高/低)

返回单个最强事件: {name, dir(long/short), bar_ts, strength}
"""
import numpy as np


def _bar(row):
    return (float(row["open"]), float(row["high"]),
            float(row["low"]), float(row["close"]))


def detect(df, atr, lookback=6):
    """df: 5M K 线 (timestamp/open/high/low/close), atr: 序列

    只用最后一根已收盘 bar; 数据不足返回 None。
    """
    if df is None or len(df) < lookback + 3:
        return None
    try:
        o, h, l, c = _bar(df.iloc[-1])
        po, ph, pl, pc = _bar(df.iloc[-2])
    except (KeyError, TypeError, ValueError):
        return None
    a = float(atr[-1]) if atr is not None and len(atr) else 0.0
    if not np.isfinite(a) or a <= 0:
        return None
    rng = max(h - l, 1e-12)
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    bull = c > o
    ts = df["timestamp"].iloc[-1] if "timestamp" in df.columns else None

    cands = []

    # 吞没: 实体包住前一根实体, 方向相反
    if body >= 0.25 * a:
        if bull and pc < po and c >= po and o <= pc:
            cands.append(("看涨吞没", "long", body / rng))
        if (not bull) and pc > po and c <= po and o >= pc:
            cands.append(("看跌吞没", "short", body / rng))

    # Pin bar: 单侧影线 ≥2×实体 且 ≥50% 振幅
    if lower >= 2 * body and lower >= 0.5 * rng and lower >= 0.4 * a:
        cands.append(("看涨pin", "long", lower / rng))
    if upper >= 2 * body and upper >= 0.5 * rng and upper >= 0.4 * a:
        cands.append(("看跌pin", "short", upper / rng))

    # 强收盘: 实体 ≥0.5ATR 且收在当根极值附近
    if body >= 0.5 * a and body >= 0.6 * rng:
        if bull and c >= h - 0.15 * rng:
            cands.append(("强收盘多", "long", body / rng))
        if (not bull) and c <= l + 0.15 * rng:
            cands.append(("强收盘空", "short", body / rng))

    # 微观突破: 收盘越过前 lookback 根高/低
    prev_high = float(df["high"].iloc[-lookback - 1:-1].max())
    prev_low = float(df["low"].iloc[-lookback - 1:-1].min())
    if c > prev_high:
        cands.append(("上破", "long", (c - prev_high) / a))
    elif c < prev_low:
        cands.append(("下破", "short", (prev_low - c) / a))

    if not cands:
        return None
    name, direction, strength = max(cands, key=lambda x: x[2])
    return {"name": name, "dir": direction,
            "bar_ts": ts, "strength": round(float(strength), 3)}
