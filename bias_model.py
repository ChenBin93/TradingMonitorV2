#!/usr/bin/env python3
"""背景层: 1H 主导 + 4H/1D 关键区域切换

输出:
  1H/4H/1D 结构趋势 (确认 swing HH/HL、LH/LL)
  1H 反转状态 (收盘破 swing + 0.2ATR + 下一根 hold + 新反向 pivot)
  4H/1D 区域状态 (outside / approaching / inside / broken)
  bias + bias_source + decision

规则:
  - 不在 4H/1D 区域: 顺 1H 趋势
  - 进入 4H/1D 区域: 暂停 1H 顺势, 等 1H 反转
  - 1H 反转确认且方向与 HTF 趋势一致: 顺 HTF
  - 1H 收盘穿过区域远端: 区域失效, 恢复 1H
  - 1D 区域优先于 4H
"""
import numpy as np

from smc import _pivots


def _arr(df, col):
    return df[col].to_numpy(float)


def structure_trend(df, k=2, max_age=300):
    """确认 swing 结构: HH+HL=up, LH+LL=down, 否则 range"""
    if df is None or len(df) < 2 * k + 3:
        return {"direction": "range", "last_high": None,
                "last_low": None, "age": None}
    h = _arr(df, "high")
    l = _arr(df, "low")
    n = len(df)
    ph, pl = _pivots(h, l, k)
    highs = [(int(i), float(h[i])) for i in ph]
    lows = [(int(i), float(l[i])) for i in pl]
    if len(highs) < 2 or len(lows) < 2:
        return {"direction": "range", "last_high": None,
                "last_low": None, "age": None}
    h1, h2 = highs[-2], highs[-1]
    l1, l2 = lows[-2], lows[-1]
    last = max(h2[0], l2[0])
    if n - 1 - last > max_age:
        return {"direction": "range", "last_high": h2[1],
                "last_low": l2[1], "age": n - 1 - last}
    if h2[1] > h1[1] and l2[1] > l1[1]:
        d = "up"
    elif h2[1] < h1[1] and l2[1] < l1[1]:
        d = "down"
    else:
        d = "range"
    return {"direction": d, "last_high": h2[1], "last_low": l2[1],
            "last_high_idx": h2[0], "last_low_idx": l2[0],
            "age": n - 1 - last}


def reversal_state(df, trend, atr, k=2):
    """1H 反转: 收盘破最近 swing ±0.2ATR + 下一根 hold + 新反向 pivot"""
    if df is None or trend.get("direction") not in ("up", "down"):
        return {"state": "none", "direction": None}
    c = _arr(df, "close")
    h = _arr(df, "high")
    l = _arr(df, "low")
    n = len(df)
    try:
        a = float(atr[-1]) if len(atr) else 0.0
    except TypeError:
        a = float(atr) if atr is not None else 0.0
    if a <= 0:
        return {"state": "none", "direction": None}
    if trend["direction"] == "up":
        sw = trend.get("last_low")
        sw_i = trend.get("last_low_idx")
        if sw is None or sw_i is None:
            return {"state": "none", "direction": None}
        brk = None
        for i in range(int(sw_i) + 1, n):
            if c[i] < sw - 0.2 * a:
                brk = i
                break
        if brk is None:
            return {"state": "none", "direction": None}
        hold = brk + 1 < n and c[brk + 1] < sw
        ph, pl = _pivots(h, l, k)
        new_piv = any(int(i) > brk and float(l[i]) < sw for i in pl)
        state = "confirmed" if (hold and new_piv) else "watch"
        return {"state": state, "direction": "down", "break_idx": brk,
                "hold": bool(hold), "new_pivot": bool(new_piv)}
    else:
        sh = trend.get("last_high")
        sh_i = trend.get("last_high_idx")
        if sh is None or sh_i is None:
            return {"state": "none", "direction": None}
        brk = None
        for i in range(int(sh_i) + 1, n):
            if c[i] > sh + 0.2 * a:
                brk = i
                break
        if brk is None:
            return {"state": "none", "direction": None}
        hold = brk + 1 < n and c[brk + 1] > sh
        ph, pl = _pivots(h, l, k)
        new_piv = any(int(i) > brk and float(h[i]) > sh for i in ph)
        state = "confirmed" if (hold and new_piv) else "watch"
        return {"state": state, "direction": "up", "break_idx": brk,
                "hold": bool(hold), "new_pivot": bool(new_piv)}


def zone_state(price, zones, atr, tf):
    """价格 vs HTF 区域: inside / approaching / broken / outside"""
    if not zones:
        return {"state": "outside", "tf": tf, "dist_atr": None}
    a = float(atr) if atr and atr > 0 else 1.0
    best = None
    for z in zones:
        try:
            top, bottom = float(z["top"]), float(z["bottom"])
        except (KeyError, TypeError, ValueError):
            continue
        side = z.get("side")
        if side not in ("support", "resistance"):
            continue
        if top <= bottom:
            continue
        if bottom - 0.2 * a <= price <= top + 0.2 * a:
            state, dist = "inside", 0.0
        elif side == "support":
            if price < bottom - 0.5 * a:
                state, dist = "broken", (bottom - price) / a
            elif price - top <= 1.0 * a:
                state, dist = "approaching", (price - top) / a
            else:
                state, dist = "outside", (price - top) / a
        else:
            if price > top + 0.5 * a:
                state, dist = "broken", (price - top) / a
            elif bottom - price <= 1.0 * a:
                state, dist = "approaching", (bottom - price) / a
            else:
                state, dist = "outside", (bottom - price) / a
        rank = {"inside": 3, "approaching": 2, "broken": 1,
                "outside": 0}[state]
        cand = {"state": state, "tf": tf, "side": side,
                "top": top, "bottom": bottom, "dist_atr": abs(dist),
                "kind": z.get("kind", "")}
        if best is None or (rank, -cand["dist_atr"]) > (
                {"inside": 3, "approaching": 2, "broken": 1,
                 "outside": 0}[best["state"]], -best["dist_atr"]):
            best = cand
    return best or {"state": "outside", "tf": tf, "dist_atr": None}


def _bias(direction):
    return {"up": "long", "down": "short"}.get(direction, "neutral")


def background(df_1h, df_4h, daily, zones_4h, zones_1d,
               atr_1h, atr_4h, atr_1d):
    """背景层主入口"""
    t1 = structure_trend(df_1h)
    t4 = structure_trend(df_4h)
    td = structure_trend(daily)
    rev = reversal_state(df_1h, t1, atr_1h)
    price = float(df_1h["close"].iloc[-1])

    z1d = zone_state(price, zones_1d, atr_1d, "1D")
    z4 = zone_state(price, zones_4h, atr_4h, "4H")

    # 1D 优先; 但只有 inside/approaching 才压过 4H; broken 作为次选
    if z1d["state"] in ("inside", "approaching"):
        zone = z1d
    elif z4["state"] in ("inside", "approaching"):
        zone = z4
    elif z1d["state"] == "broken":
        zone = z1d
    elif z4["state"] == "broken":
        zone = z4
    else:
        zone = {"state": "outside", "tf": None, "side": None,
                "dist_atr": None}

    htf = td if zone.get("tf") == "1D" else t4
    # 4H 区域但 4H 中性 → 顺更大周期 1D
    if zone.get("tf") == "4H" and t4.get("direction") == "range":
        htf = td
    htf_dir = htf.get("direction")

    if zone["state"] == "broken":
        bias = _bias(t1["direction"])
        source = "1H"
        decision = "HTF_zone_broken"
    elif zone["state"] in ("inside", "approaching"):
        if htf_dir in ("up", "down"):
            bias = _bias(htf_dir)
            source = ("1D" if htf is td else "4H")
            if t1["direction"] == htf_dir:
                decision = "HTF_aligned"
            elif (rev["state"] == "confirmed"
                  and rev["direction"] == htf_dir):
                decision = "HTF_reversal_confirmed"
            else:
                decision = "HTF_watch"
        else:
            bias = "neutral"
            source = zone["tf"]
            decision = "HTF_watch"
    else:
        bias = _bias(t1["direction"])
        source = "1H"
        decision = "1H_continuation"

    return {
        "price": price,
        "1h_trend": t1,
        "4h_trend": t4,
        "1d_trend": td,
        "1h_reversal": rev,
        "zone": zone,
        "htf_trend": htf_dir,
        "bias": bias,
        "bias_source": source,
        "decision": decision,
    }
