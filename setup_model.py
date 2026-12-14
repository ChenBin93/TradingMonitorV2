#!/usr/bin/env python3
"""区域选择层 (setup)

输入: 1H/15M 的 Level 对象 + 活跃 SMC zones + 时间位 + background bias
输出: 主区域 / 备选区域 / 候选列表

规则:
  - 只选与 bias 同向的区域
  - 距离 ≤4 ATR, 宽度 ≤3 ATR, 未失效
  - 结构+OB/FVG > 结构+反应 > 纯 OB/FVG > 纯反应(≥3触) > 纯反应(2触)
  - 纯反应(2触) 只有在没有结构/OB 时才可当主区域
  - 主区域先按距离; 距离相近再按质量
  - 时间位只做 confluence, 不单独成为主区域
"""
import numpy as np


def _sources_of(level):
    kind = getattr(level, "kind", "")
    if kind == "swing+OB":
        return ["swing", "OB"]
    if kind == "swing":
        return ["swing"]
    if kind == "reaction":
        return ["reaction"]
    if kind in ("OB", "FVG"):
        return [kind]
    return []


def from_levels(levels, tf, atr, price):
    """Level 对象 -> 候选区域 (time 跳过, 单独做 confluence)"""
    out = []
    for lv in levels or []:
        try:
            kind = getattr(lv, "kind", "")
            if kind == "time":
                continue
            side = lv.side
            if side not in ("support", "resistance"):
                continue
            srcs = _sources_of(lv)
            if not srcs:
                continue
            out.append({
                "tf": tf, "top": float(lv.top), "bottom": float(lv.bottom),
                "side": side, "sources": srcs,
                "touch": int(getattr(lv, "touch", 1)),
                "age": int(getattr(lv, "age", 0)),
                "atr": float(atr), "price": float(lv.price),
                "label": getattr(lv, "label", kind),
                "bb_overlap": bool((getattr(lv, "meta", {}) or {}).get(
                    "bb_overlap", False)),
                "hvn_overlap": bool((getattr(lv, "meta", {}) or {}).get(
                    "hvn_overlap", False)),
                "time_overlap": bool((getattr(lv, "meta", {}) or {}).get(
                    "time_overlap", False)),
                "fib_overlap": bool((getattr(lv, "meta", {}) or {}).get(
                    "fib_overlap", False)),
            })
        except Exception:
            continue
    return out


def from_smc(zones, tf, atr, price, levels=None):
    """活跃 SMC zones -> 候选; 与已有 level 区域重合时跳过"""
    out = []
    for z in zones or []:
        if z.get("status") not in ("fresh", "touched"):
            continue
        side = "support" if z.get("side") == "bullish" else "resistance"
        top, bottom = float(z["top"]), float(z["bottom"])
        mid = (top + bottom) / 2
        # 已有结构位/反应位在同一价格区 -> 不再重复
        dup = False
        for lv in levels or []:
            lv_side = (getattr(lv, "side", None)
                       if not isinstance(lv, dict) else lv.get("side"))
            lv_price = (getattr(lv, "price", 0)
                        if not isinstance(lv, dict) else lv.get("price", 0))
            if lv_side != side:
                continue
            if abs(float(lv_price) - mid) <= 0.2 * atr:
                dup = True
                break
        if dup:
            continue
        label = z.get("label", z.get("kind", "OB"))
        meta = z.get("meta") or {}
        bb = bool(meta.get("bb_overlap", False))
        hvn = bool(meta.get("hvn_overlap", False))
        tl = bool(meta.get("time_overlap", False))
        fb = bool(meta.get("fib_overlap", False))
        if bb:
            label = f"{label}+BB"
        if hvn:
            label = f"{label}+HVN"
        if tl:
            label = f"{label}+前日"
        if fb:
            label = f"{label}+FIB"
        out.append({
            "tf": tf, "top": top, "bottom": bottom, "side": side,
            "sources": [z.get("kind", "OB")],
            "touch": int(z.get("touch_count", 1) or 1),
            "age": int(z.get("age", 0)),
            "atr": float(atr), "price": mid,
            "label": label, "bb_overlap": bb,
            "hvn_overlap": hvn, "time_overlap": tl,
            "fib_overlap": fb,
        })
    return out


def merge(zones, tol_atr=0.3):
    """同向、同价或高度重叠的区域合并成一个 setup"""
    if not zones:
        return []
    items = sorted(zones, key=lambda z: (z["side"], z["price"]))
    groups = []
    for z in items:
        hit = None
        if groups:
            for g in reversed(groups):
                gz = g[-1]
                if gz["side"] != z["side"]:
                    continue
                center_close = (abs(z["price"] - gz["price"])
                                <= tol_atr * z["atr"])
                inter = min(gz["top"], z["top"]) - max(gz["bottom"], z["bottom"])
                wmin = max(1e-9, min(gz["top"] - gz["bottom"],
                                     z["top"] - z["bottom"]))
                overlap = inter / wmin if inter > 0 else 0.0
                if center_close or overlap >= 0.5:
                    hit = g
                break
        if hit is not None:
            hit.append(z)
        else:
            groups.append([z])
    out = []
    for g in groups:
        srcs = []
        for z in g:
            for s in z["sources"]:
                if s not in srcs:
                    srcs.append(s)
        src_cn = {"swing": "结构", "reaction": "反应",
                  "OB": "OB", "FVG": "FVG"}
        label = "+".join(src_cn.get(s, s) for s in srcs)
        out.append({
            "tf": "/".join(dict.fromkeys(z["tf"] for z in g)),
            "top": max(z["top"] for z in g),
            "bottom": min(z["bottom"] for z in g),
            "side": g[0]["side"],
            "sources": srcs,
            "touch": max(z["touch"] for z in g),
            "age": min(z["age"] for z in g),
            "atr": float(np.median([z["atr"] for z in g])),
            "price": float(np.median([z["price"] for z in g])),
            "label": label,
            "bb_overlap": any(z.get("bb_overlap") for z in g),
            "hvn_overlap": any(z.get("hvn_overlap") for z in g),
            "time_overlap": any(z.get("time_overlap") for z in g),
            "fib_overlap": any(z.get("fib_overlap") for z in g),
        })
    return out


def quality(z):
    srcs = set(z["sources"])
    has_struct = "swing" in srcs
    has_ob = bool(srcs & {"OB", "FVG"})
    has_react = "reaction" in srcs
    if has_struct and has_ob:
        return 4.0
    if has_struct and has_react:
        return 3.0
    if has_ob:
        return 2.5
    if has_react:
        return 2.0 if z.get("touch", 0) >= 3 else 1.0
    return 0.0


def _dist(z, price):
    if z["bottom"] <= price <= z["top"]:
        return 0.0
    return min(abs(price - z["top"]), abs(price - z["bottom"])) / max(z["atr"], 1e-9)


def _invalid(z, price):
    a = max(z["atr"], 1e-9)
    if z["side"] == "support":
        return price < z["bottom"] - 0.5 * a
    return price > z["top"] + 0.5 * a


def select(zones, time_levels, bias, price, max_dist=4.0):
    """返回 {main, alternate, candidates}"""
    if bias not in ("long", "short"):
        return {"main": None, "alternate": None, "candidates": []}
    want = "support" if bias == "long" else "resistance"
    cands = []
    for z in merge(zones):
        if z["side"] != want:
            continue
        if z["top"] - z["bottom"] > 3.0 * z["atr"]:
            continue
        if _invalid(z, price):
            continue
        d = _dist(z, price)
        if d > max_dist:
            continue
        z = dict(z)
        z["dist_atr"] = d
        z["quality"] = quality(z)
        z["time_confluence"] = any(
            z["bottom"] - 0.3 * z["atr"] <= float(tl.price)
            <= z["top"] + 0.3 * z["atr"]
            for tl in (time_levels or []))
        if z["bottom"] - 0.2 * z["atr"] <= price <= z["top"] + 0.2 * z["atr"]:
            z["state"] = "inside"
        elif d <= 1.0:
            z["state"] = "approaching"
        else:
            z["state"] = "armed"
        cands.append(z)

    if not cands:
        return {"main": None, "alternate": None, "candidates": []}

    # 有结构/OB 时, 2 触纯反应位不能当主区域
    has_strong = any(z["quality"] >= 2.5 for z in cands)
    main_pool = [z for z in cands
                 if not (has_strong and z["quality"] < 2.5)]
    main_pool.sort(key=lambda z: (z["dist_atr"], -z["quality"],
                                  -z["touch"]))
    main = main_pool[0] if main_pool else None
    alternate = None
    if main is not None:
        rest = [z for z in main_pool if z is not main]
        rest.sort(key=lambda z: (z["dist_atr"], -z["quality"]))
        for z in rest:
            # 备选应在主区域更外侧 (支撑更低 / 阻力更高)
            if ((main["side"] == "support" and z["price"] < main["price"])
                    or (main["side"] == "resistance"
                        and z["price"] > main["price"])):
                alternate = z
                break
        if alternate is None and rest:
            alternate = rest[0]
    return {"main": main, "alternate": alternate, "candidates": cands}


def warn_side(w):
    """预警方向: support/resistance; 无法判定返回空串"""
    s = str(w.get("side", "")).lower()
    if s in ("support", "支撑", "bullish"):
        return "support"
    if s in ("resistance", "阻力", "bearish"):
        return "resistance"
    return ""


def filter_warns(warns, bias, setup, atr, cfg=None):
    """按背景方向 + setup 区域过滤预警

    规则:
      - bias 非多/空: 丢弃方向性预警
      - 只保留与 bias 同向的预警 (多→支撑, 空→阻力)
      - 预警价须落在主/备区域 ±max_dist_atr 内
      - 主/备都还是 armed (未接近): 不报方向性预警
      - L3 结构穿透按 keep_l3 直接保留
    返回 (kept, dropped)
    """
    cfg = cfg or {}
    kept, dropped = [], 0
    if not warns:
        return kept, dropped
    keep_l3 = bool(cfg.get("keep_l3", True))
    if bias not in ("long", "short"):
        # 背景中性: 只留结构穿透事件
        for w in warns:
            if keep_l3 and (w.get("level") == "L3"
                            or "穿透" in str(w.get("type", ""))):
                kept.append(w)
            else:
                dropped += 1
        return kept, dropped
    want = "support" if bias == "long" else "resistance"
    max_d = float(cfg.get("max_dist_atr", 0.6))

    zones = []
    for key in ("main", "alternate"):
        z = (setup or {}).get(key)
        if not z:
            continue
        if z.get("state") not in ("approaching", "inside"):
            continue
        zones.append(z)

    for w in warns:
        side = warn_side(w)
        price = w.get("price")
        typ = str(w.get("type", ""))
        is_break = w.get("level") == "L3" or "穿透" in typ
        if is_break and keep_l3:
            kept.append(w)
            continue
        if side and side != want:
            dropped += 1
            continue
        if not side or price is None:
            # 无方向的状态类预警 (布林/量能等) 与区域交易无关
            dropped += 1
            continue
        if not zones:
            dropped += 1
            continue
        hit = any(
            float(z["bottom"]) - max_d * atr
            <= float(price)
            <= float(z["top"]) + max_d * atr
            for z in zones)
        if hit:
            kept.append(w)
        else:
            dropped += 1
    return kept, dropped


_GRADE = ((75, "A"), (60, "B"), (45, "C"))


def grade_of(s):
    for cut, g in _GRADE:
        if s >= cut:
            return g
    return "D"


def score(bg, setup):
    """五维机会分: 方向25% + 区域质量25% + 就位20% + RR20% + 时效10%

    返回 {"score", "grade", "parts", "reasons"}
    """
    bg = bg or {}
    st = setup or {}
    main = st.get("main")
    bias = bg.get("bias")
    if main is None or bias not in ("long", "short"):
        return {"score": 0.0, "grade": "D", "parts": {},
                "reasons": ["无方向/setup"]}
    reasons = []

    # ① 方向确定性
    src = bg.get("bias_source")
    dec = bg.get("decision")
    d = {"1D": 100.0, "4H": 90.0}.get(src, 70.0)
    if dec == "HTF_watch":
        d = min(d, 40.0)
    elif dec == "HTF_zone_broken":
        d = min(d, 50.0)
    elif dec == "HTF_reversal_confirmed":
        d = min(100.0, d + 5)
    t1 = (bg.get("1h_trend") or {}).get("direction")
    t4 = (bg.get("4h_trend") or {}).get("direction")
    td = (bg.get("1d_trend") or {}).get("direction")
    want = "up" if bias == "long" else "down"
    if t1 == t4 == td == want:
        d = min(100.0, d + 5)
        reasons.append("三周期同向")
    else:
        reasons.append(f"顺{src or '1H'}")

    # ② 区域质量
    q = {4.0: 100.0, 3.0: 80.0, 2.5: 65.0, 2.0: 55.0}.get(
        float(main.get("quality", 0)), 35.0)
    if int(main.get("touch", 0)) >= 3:
        q += 5
    if main.get("time_confluence"):
        q += 5
        reasons.append("时间位共振")
    width = float(main.get("top", 0)) - float(main.get("bottom", 0))
    a = max(float(main.get("atr", 1.0)), 1e-9)
    if width <= 1.0 * a:
        q += 5
    elif width > 2.0 * a:
        q -= 10
    q = max(0.0, min(100.0, q))
    reasons.append(str(main.get("label", "区域")))

    # ③ 就位
    state = main.get("state")
    dist = float(main.get("dist_atr") or 0.0)
    if state == "inside":
        loc = 100.0
        reasons.append("区内")
    elif state == "approaching":
        loc = max(0.0, 100.0 - 50.0 * dist)
        reasons.append(f"接近{dist:.1f}ATR")
    else:
        loc = 0.0
        reasons.append(f"等待{dist:.1f}ATR")

    # ④ 空间 / RR
    rr = main.get("rr")
    if rr is None:
        rrs = 50.0
        reasons.append("无目标")
    else:
        rr = float(rr)
        if rr >= 3:
            rrs = 100.0
        elif rr >= 2:
            rrs = 80.0
        elif rr >= 1.5:
            rrs = 60.0
        elif rr >= 1.0:
            rrs = 40.0
        else:
            rrs = 10.0
        reasons.append(f"RR{rr:.1f}")

    # ⑤ 时效
    age = int(main.get("age", 0) or 0)
    if age < 20:
        f = 100.0
        reasons.append("新")
    elif age < 60:
        f = 85.0
    elif age < 120:
        f = 70.0
    else:
        f = 55.0
    if age <= 3:
        f = min(100.0, f + 5)

    total = round(d * 0.25 + q * 0.25 + loc * 0.20
                  + rrs * 0.20 + f * 0.10, 1)
    # 区域还没到 (armed): 不可执行, 封顶 C
    if state == "armed":
        total = min(total, 55.0)
    # 空间不足: 风险大于回报时不进 A
    if rr is not None:
        if float(rr) < 0.5:
            total = min(total, 50.0)
        elif float(rr) < 1.0:
            total = min(total, 62.0)
    return {"score": total, "grade": grade_of(total),
            "parts": {"dir": round(d, 1), "quality": round(q, 1),
                      "loc": round(loc, 1), "rr": round(rrs, 1),
                      "fresh": round(f, 1)},
            "reasons": reasons}


def rr_ratio(entry, stop, target):
    """RR = 空间 / 止损距离; 数据无效返回 None"""
    try:
        entry, stop, target = float(entry), float(stop), float(target)
    except (TypeError, ValueError):
        return None
    risk = abs(stop - entry)
    if risk <= 0:
        return None
    return round(abs(target - entry) / risk, 2)
