#!/usr/bin/env python3
"""斐波那契回调 — 最近一段已确认波段 (SMC 用法)

只用已收盘 bar 与已确认 pivot (右侧 k 根), 不预测方向, 只描述:
  - 当前波段方向 (低→高 / 高→低) 与起止价
  - 0.382 / 0.5 / 0.618 / 0.7 回调位
  - 0.5-0.7 回调带 (与 OB/FVG 重合时的入场参考区)

回调比例定义: 0 = 波段终点, 1 = 波段起点。
  - 上升段 (低→高): price 从高点回落 → retr = (高 - price) / 段长
  - 下降段 (高→低): price 从低点反弹 → retr = (price - 低) / 段长
retr 超出 [-0.1, 1.05] 视为波段失效 (价格已顺势越过终点, 或破掉起点)。
"""
import numpy as np

from smc import _pivots

LEVELS = (0.382, 0.5, 0.618, 0.7)
BAND = (0.5, 0.7)


def _alternating(events):
    """同类型相邻 pivot 只留更极端的, 得到高低交替序列"""
    out = []
    for i, p, typ in events:
        if out and out[-1][2] == typ:
            if ((typ == "H" and p >= out[-1][1])
                    or (typ == "L" and p <= out[-1][1])):
                out[-1] = (i, p, typ)
            continue
        out.append((i, p, typ))
    return out


def active_leg(df, atr, k=2, lookback=200, min_leg_atr=1.5,
               max_age_bars=120):
    """最近一段已确认波段 + 回调位; 无有效波段返回 None"""
    if df is None or len(df) < 2 * k + 5:
        return None
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(c)
    if atr is None or not len(atr):
        return None
    a = float(atr[-1])
    if not np.isfinite(a) or a <= 0:
        return None

    ph, pl = _pivots(h, l, k)
    start = max(0, n - lookback)
    ev = [(i, float(h[i]), "H") for i in ph if i >= start]
    ev += [(i, float(l[i]), "L") for i in pl if i >= start]
    ev.sort()
    seq = _alternating(ev)
    if len(seq) < 2:
        return None

    i0, p0, t0 = seq[-2]
    i1, p1, _t1 = seq[-1]
    if t0 == "L":
        direction = "up"
    elif t0 == "H":
        direction = "down"
    else:
        return None
    if n - 1 - i1 > max_age_bars:            # 波段太老
        return None

    leg = abs(p1 - p0)
    if leg < min_leg_atr * a:
        return None

    price = float(c[-1])
    if direction == "up":
        retr = (p1 - price) / leg
    else:
        retr = (price - p1) / leg
    if retr < -0.1 or retr > 1.05:
        return None

    if direction == "up":
        lv = {r: p1 - r * leg for r in LEVELS}
    else:
        lv = {r: p1 + r * leg for r in LEVELS}
    blo, bhi = sorted((lv[BAND[0]], lv[BAND[1]]))

    return {
        "dir": direction,
        "start": float(p0), "end": float(p1),
        "start_at": int(i0), "end_at": int(i1),
        "leg": float(leg),
        "retrace": float(retr),
        "levels": {f"{r:g}": float(v) for r, v in lv.items()},
        "band": [float(blo), float(bhi)],
        "in_band": bool(blo <= price <= bhi),
        "age": int(n - 1 - i1),
    }


def tag_zones(zones, leg, atr, tol_atr=0.2):
    """区域与 0.5-0.7 回调带重合 → meta["fib_overlap"] (仅展示)"""
    if not zones or not leg:
        return
    a = float(atr[-1]) if atr is not None and len(atr) else 0.0
    tol = tol_atr * a if np.isfinite(a) and a > 0 else 0.0
    lo, hi = leg["band"]
    for z in zones:
        try:
            bottom, top = float(z["bottom"]), float(z["top"])
        except (KeyError, TypeError, ValueError):
            continue
        meta = z.setdefault("meta", {})
        meta["fib_overlap"] = bool(bottom <= hi + tol and top >= lo - tol)
