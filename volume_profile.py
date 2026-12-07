#!/usr/bin/env python3
"""成交量分布 (Volume Profile) — 量加权防线节点

VPoC = Volume Point of Control (成交量最大价)
HVN  = High Volume Node (高成交量区, 吸筹/派发/吸收)
LVN  = Low Volume Node (低成交量区, 真空/快速通过)
VAH/VAL = Value Area High/Low (70% 成交量覆盖区)

口径:
  - 只使用传入 df 的尾部 lookback 根 (live 传入已收盘 K 线 → 因果)
  - 每根 K 线的 volume 均匀摊到它 high-low 跨过的价格 bin (业界常用近似)
  - HVN/LVN 阈值是**窗口内** bin 成交量的分位, 不是全样本/未来数据
  - 相邻同类型 bin 合并成一个价格区间 (top/bottom), 供监控和图表使用
"""
import numpy as np
import pandas as pd


def _merge_zones(mask, bin_vol, edges, total_vol):
    """把相邻 True bin 合并成区间 (top/bottom/price/volume_pct)"""
    n = len(mask)
    zones = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        vol = float(bin_vol[i:j + 1].sum())
        if vol > 0:
            centers = (edges[i:j + 1] + edges[i + 1:j + 2]) / 2.0
            price = float((centers * bin_vol[i:j + 1]).sum() / vol)
        else:
            price = float((edges[i] + edges[j + 1]) / 2.0)
        zones.append({
            "price": price,
            "top": float(edges[j + 1]),
            "bottom": float(edges[i]),
            "volume_pct": float(vol / total_vol) if total_vol > 0 else 0.0,
            "bins": int(j - i + 1),
        })
        i = j + 1
    return zones


def compute_volume_profile(df: pd.DataFrame, lookback: int = 200,
                           n_bins: int = 40, hvn_pct: float = 70.0,
                           lvn_pct: float = 30.0) -> dict | None:
    """从 OHLCV 计算成交量分布 (向量化)

    返回:
      {poc, poc_top, poc_bottom, vah, val,
       hvns: [{price, top, bottom, volume_pct, bins}], lvns: [...],
       bin_size, bars}
    """
    if df is None or len(df) < 20:
        return None
    n = min(int(lookback), len(df))
    if n < 20:
        return None
    window = df.tail(n)
    highs = window["high"].to_numpy(float)
    lows = window["low"].to_numpy(float)
    vols = np.nan_to_num(window["volume"].to_numpy(float),
                         nan=0.0, posinf=0.0, neginf=0.0)
    vols = np.maximum(vols, 0.0)
    if not np.isfinite(highs).all() or not np.isfinite(lows).all():
        return None
    base, top = float(np.nanmin(lows)), float(np.nanmax(highs))
    if top <= base:
        return None
    n_bins = max(5, int(n_bins))
    bin_size = (top - base) / n_bins
    edges = np.linspace(base, top, n_bins + 1)

    # 每根 K 线的成交量均摊到其 high-low 覆盖的 bin
    start = np.clip(((lows - base) / bin_size).astype(int), 0, n_bins - 1)
    end = np.clip(((highs - base) / bin_size).astype(int), 0, n_bins - 1)
    same = (highs - lows) <= 0
    if same.any():
        mid = np.clip(((lows[same] - base) / bin_size).astype(int), 0, n_bins - 1)
        start[same] = mid
        end[same] = mid
    span = end - start + 1
    w = np.where(span > 0, vols / np.maximum(span, 1), 0.0)
    bin_vol = np.zeros(n_bins)
    for k in range(n_bins):
        m = span > k
        if m.any():
            np.add.at(bin_vol, start[m] + k, w[m])

    total = float(bin_vol.sum())
    if total <= 0:
        return None

    pos = bin_vol[bin_vol > 0]
    thr_high = float(np.percentile(pos, hvn_pct)) if len(pos) else float("inf")
    thr_low = float(np.percentile(pos, lvn_pct)) if len(pos) else 0.0
    hvn_mask = bin_vol > thr_high
    lvn_mask = (bin_vol < thr_low) | (bin_vol <= 0)

    hvns = _merge_zones(hvn_mask, bin_vol, edges, total)
    lvns = _merge_zones(lvn_mask, bin_vol, edges, total)
    hvns.sort(key=lambda z: z["volume_pct"], reverse=True)
    # LVN 优先零成交/低成交, 同量级时宽区间优先 (更大的真空)
    lvns.sort(key=lambda z: (z["volume_pct"], -(z["top"] - z["bottom"])))

    # POC
    poc_idx = int(np.argmax(bin_vol))
    poc = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)

    # Value Area: 从最大 bin 开始覆盖 70% 总量
    order = np.argsort(bin_vol)[::-1]
    cum = 0.0
    chosen = []
    for idx in order:
        chosen.append(int(idx))
        cum += float(bin_vol[idx])
        if cum >= 0.70 * total:
            break
    vah = float(edges[max(chosen) + 1])
    val = float(edges[min(chosen)])

    return {
        "poc": poc,
        "poc_top": float(edges[poc_idx + 1]),
        "poc_bottom": float(edges[poc_idx]),
        "vah": vah,
        "val": val,
        "hvns": hvns[:5],
        "lvns": lvns[:3],
        "bin_size": float(bin_size),
        "bars": int(n),
    }


def _zone_bounds(node: dict, bin_size: float):
    top = node.get("top")
    bottom = node.get("bottom")
    if top is None or bottom is None:
        p = float(node.get("price", 0.0))
        top, bottom = p + bin_size / 2.0, p - bin_size / 2.0
    return float(top), float(bottom)


def vp_events(profile: dict | None, price: float, atr: float,
              prev_price: float | None = None, cfg: dict | None = None) -> list[dict]:
    """当前 bar 的 HVN/LVN/POC 行为事件 (只描述, 不预测)

    事件:
      L1 接近HVN / 接近LVN   (从阈值外进入 approach_atr 内)
      L2 进入HVN / 进入LVN   (收盘从区间外进入区间内)
      L2 离开HVN / 离开LVN
      L2 穿POC               (收盘跨越 POC)
    """
    if not profile or atr <= 0:
        return []
    cfg = cfg or {}
    approach = float(cfg.get("approach_atr", 0.5))
    prev = float(prev_price if prev_price is not None else price)
    bs = float(profile.get("bin_size") or 0.0)
    out = []

    for kind, key in (("HVN", "hvns"), ("LVN", "lvns")):
        for node in profile.get(key) or []:
            top, bottom = _zone_bounds(node, bs)
            if top <= bottom:
                continue
            inside = bottom <= price <= top
            prev_inside = bottom <= prev <= top
            dist = 0.0 if inside else min(abs(price - top), abs(price - bottom))
            prev_dist = 0.0 if prev_inside else min(abs(prev - top), abs(prev - bottom))
            pct = float(node.get("volume_pct") or 0.0) * 100.0
            tail = f" 量{pct:.0f}%" if kind == "HVN" else " 真空"
            if inside and not prev_inside:
                out.append({
                    "level": "L2", "type": f"进入{kind}", "kind": kind,
                    "side": "inside", "price": float((top + bottom) / 2.0),
                    "node": node, "desc": f"进入{kind} {top:.5g}-{bottom:.5g}{tail}"})
            elif ((not inside) and prev_inside
                  and bool(cfg.get("emit_leave", False))):
                out.append({
                    "level": "L2", "type": f"离开{kind}", "kind": kind,
                    "side": "support" if top < price else "resistance",
                    "price": float((top + bottom) / 2.0), "node": node,
                    "desc": f"离开{kind} {top:.5g}-{bottom:.5g}"})
            elif (not inside) and dist <= approach * atr and prev_dist > approach * atr:
                out.append({
                    "level": "L1", "type": f"接近{kind}", "kind": kind,
                    "side": "support" if top < price else "resistance",
                    "price": float((top + bottom) / 2.0), "node": node,
                    "desc": f"接近{kind} {dist / atr:.2f}ATR "
                            f"{top:.5g}-{bottom:.5g}{tail}"})

    poc = profile.get("poc")
    if poc:
        poc = float(poc)
        crossed = (prev < poc <= price) or (price <= poc < prev)
        if crossed:
            out.append({
                "level": "L2", "type": "穿POC", "kind": "POC",
                "side": "inside", "price": poc,
                "desc": f"穿POC {poc:.5g}"})

    pri = {"L3": 0, "L2": 1, "L1": 2}
    out.sort(key=lambda e: (pri.get(e["level"], 9), e["price"]))
    max_events = int(cfg.get("max_events", 3))
    return out[:max_events]


def get_nearest_nodes(profile: dict, current_price: float) -> dict:
    """最近 HVN 支撑/阻力 (保持旧接口)"""
    result = {"support": None, "resistance": None}
    if not profile:
        return result
    below = [h for h in profile.get("hvns", []) if h["price"] < current_price]
    above = [h for h in profile.get("hvns", []) if h["price"] > current_price]
    if below:
        result["support"] = max(below, key=lambda x: x["price"])
    if above:
        result["resistance"] = min(above, key=lambda x: x["price"])
    return result


def merge_levels(swing_levels: list, vp_nodes: dict, atr: float) -> dict:
    """swing 极点与量节点合并 (保持旧接口)"""
    result = {"merged": [], "volume_only": []}
    for node in vp_nodes.get("hvns", []):
        np_price = node["price"]
        matched = False
        for lvl in swing_levels:
            if abs(lvl.price - np_price) <= atr * 0.5:
                result["merged"].append({
                    "price": lvl.price,
                    "touches": lvl.touch_count,
                    "vol_pct": node["volume_pct"],
                    "type": "超强" if lvl.touch_count >= 3 else "确认",
                })
                matched = True
                break
        if not matched:
            result["volume_only"].append({
                "price": np_price,
                "vol_pct": node["volume_pct"],
            })
    return result
