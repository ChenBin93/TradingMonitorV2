#!/usr/bin/env python3
"""SMC 订单区域监控 — FVG / OB

只描述"价格走到订单区域时的行为", 不预测方向、不产生交易结论。
所有检测只用已收盘 bar:
  - FVG 在第 3 根 bar 收盘后确认 (created_at = 第 3 根)
  - OB 在结构突破 (BOS) bar 收盘后确认 (created_at = 突破 bar)
  - 区域状态 (触碰/拒绝/穿透) 由确认后的 bar 推导, 不看未来

区域定义:
  FVG  (Fair Value Gap / 失衡):
    多头: low[i] > high[i-2]  → 区间 [high[i-2], low[i]]
    空头: high[i] < low[i-2]  → 区间 [high[i], low[i-2]]
    中间 bar (i-1) 视为位移 bar, 要求实体 ≥ min_body_atr 且方向一致。
  OB   (Order Block / 订单块):
    多头: 最近已确认 swing high 被收盘突破 → 突破前最后一根阴线,
          区间默认取该阴线 high-low (可配 use_body)
    空头: 对称 (最后一根阳线)
    要求位移幅度 ≥ min_disp_atr, 区域宽度 ≤ max_zone_atr。

行为语义 (status):
  fresh     未被触碰
  touched   已被触碰, 未完全回补
  filled    影线已完全穿过区域 (被回补)
  broken    收盘已穿过区域远端 (失效)
  reaction  首次触碰当根收盘: reject / inside / break
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# 各周期默认有效期 (bar 数), 仅防止陈年区域反复报警
AGE_BY_TF = {"15m": 480, "1h": 240, "4h": 120, "日线": 60}

DEFAULTS = {
    "approach_atr": 0.5,
    "fvg": {
        "min_gap_atr": 0.25,
        "max_gap_atr": 3.0,
        "min_body_atr": 0.35,
        "require_body_dir": True,
        "max_zones": 40,
    },
    "ob": {
        "pivot_k": 2,
        "lookback": 12,
        "min_disp_atr": 0.8,
        "min_width_atr": 0.15,
        "max_zone_atr": 3.0,
        "max_swing_age": 120,
        "use_body": False,
        "origin_mode": "last_opposite",
        "max_zones": 40,
    },
}


# ── 基础数据 ─────────────────────────────────────────────────
def _arr(df, col):
    return df[col].to_numpy(float)


def _atr(df, period=14):
    """ATR — 与 market_phase._atr_series 同口径 (ewm, adjust=False)"""
    h, l, c = _arr(df, "high"), _arr(df, "low"), _arr(df, "close")
    n = len(c)
    tr = np.zeros(n)
    if n > 1:
        tr[1:] = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - c[:-1]),
                                       np.abs(l[1:] - c[:-1])))
    return np.asarray(
        pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values,
        float)


def _cfg(cfg, section):
    out = dict(DEFAULTS.get(section, {}))
    if isinstance(cfg, dict):
        out.update(cfg.get(section, {}) or {})
    return out


# ── 区域对象 ─────────────────────────────────────────────────
@dataclass
class Zone:
    kind: str                 # FVG | OB
    side: str                 # bullish | bearish
    top: float
    bottom: float
    created_at: int           # 确认 bar (只用到此 bar 收盘)
    origin_at: int            # FVG=位移 bar / OB=订单块 bar
    created_ts: object = None
    meta: dict = field(default_factory=dict)

    # 由 annotate 填充
    status: str = "fresh"
    first_touch_at: int | None = None
    touch_count: int = 0
    reject_at: int | None = None
    break_at: int | None = None
    filled_at: int | None = None
    reaction: str = ""
    penetration_atr: float = 0.0
    end_at: int | None = None
    dist_atr: float | None = None
    age: int = 0

    @property
    def mid(self):
        return (self.top + self.bottom) / 2.0

    @property
    def width(self):
        return max(self.top - self.bottom, 0.0)

    @property
    def side_cn(self):
        return "多" if self.side == "bullish" else "空"

    @property
    def label(self):
        return f"{self.kind}{self.side_cn}"

    def as_dict(self):
        return {
            "kind": self.kind,
            "side": self.side,
            "side_cn": self.side_cn,
            "label": self.label,
            "top": float(self.top),
            "bottom": float(self.bottom),
            "mid": float(self.mid),
            "width": float(self.width),
            "created_at": int(self.created_at),
            "origin_at": int(self.origin_at),
            "created_ts": str(self.created_ts) if self.created_ts is not None else None,
            "status": self.status,
            "first_touch_at": (int(self.first_touch_at)
                               if self.first_touch_at is not None else None),
            "touch_count": int(self.touch_count),
            "reject_at": (int(self.reject_at)
                          if self.reject_at is not None else None),
            "break_at": (int(self.break_at)
                         if self.break_at is not None else None),
            "filled_at": (int(self.filled_at)
                          if self.filled_at is not None else None),
            "reaction": self.reaction,
            "penetration_atr": float(self.penetration_atr),
            "end_at": int(self.end_at) if self.end_at is not None else None,
            "dist_atr": (float(self.dist_atr)
                         if self.dist_atr is not None else None),
            "age": int(self.age),
            "meta": dict(self.meta),
        }


# ── FVG ─────────────────────────────────────────────────────
def detect_fvg(df, atr, cfg=None):
    """3 根 K 线失衡检测 (第 3 根收盘确认) — 向量化筛选"""
    c = _cfg(cfg, "fvg")
    o, h, l, cc = _arr(df, "open"), _arr(df, "high"), _arr(df, "low"), _arr(df, "close")
    ts = df["timestamp"].values if "timestamp" in df.columns else None
    n = len(df)
    if n < 3:
        return []
    i = np.arange(2, n)
    a = atr[i]
    body = np.abs(cc[i - 1] - o[i - 1])
    ok = (a > 0) & (body >= c["min_body_atr"] * a)
    up = l[i] - h[i - 2]
    dn = l[i - 2] - h[i]
    bull = ok & (up > 0) & (up >= c["min_gap_atr"] * a) & (up <= c["max_gap_atr"] * a)
    bear = ok & (dn > 0) & (dn >= c["min_gap_atr"] * a) & (dn <= c["max_gap_atr"] * a)
    if c["require_body_dir"]:
        bull &= cc[i - 1] > o[i - 1]
        bear &= cc[i - 1] < o[i - 1]
    out = []
    for j in np.flatnonzero(bull):
        idx = int(i[j])
        out.append(Zone(
            "FVG", "bullish", top=float(l[idx]), bottom=float(h[idx - 2]),
            created_at=idx, origin_at=idx - 1,
            created_ts=(ts[idx] if ts is not None else None),
            meta={"gap_atr": float(up[j] / a[j])}))
    for j in np.flatnonzero(bear):
        idx = int(i[j])
        out.append(Zone(
            "FVG", "bearish", top=float(l[idx - 2]), bottom=float(h[idx]),
            created_at=idx, origin_at=idx - 1,
            created_ts=(ts[idx] if ts is not None else None),
            meta={"gap_atr": float(dn[j] / a[j])}))
    out.sort(key=lambda z: z.created_at)
    return out[-int(c["max_zones"]):]


# ── OB ──────────────────────────────────────────────────────
def _pivots(h, l, k):
    """已确认 fractal pivot (左 k 根, 右 k 根; 右严格避免平台重复) — 向量化"""
    n = len(h)
    if k <= 0 or n < 2 * k + 1:
        return [], []
    from numpy.lib.stride_tricks import sliding_window_view
    wh = sliding_window_view(h, 2 * k + 1)
    wl = sliding_window_view(l, 2 * k + 1)
    ph = np.flatnonzero(
        (wh[:, k] >= wh[:, :k].max(axis=1))
        & (wh[:, k] > wh[:, k + 1:].max(axis=1))) + k
    pl = np.flatnonzero(
        (wl[:, k] <= wl[:, :k].min(axis=1))
        & (wl[:, k] < wl[:, k + 1:].min(axis=1))) + k
    return ph.tolist(), pl.tolist()


def _last_opposite(o, c, b, lookback, bullish):
    """突破 bar 之前 lookback 根内最后一根反向 K 线"""
    for j in range(b - 1, max(-1, b - lookback - 1), -1):
        if bullish and c[j] < o[j]:
            return j
        if (not bullish) and c[j] > o[j]:
            return j
    return None


def _ob_origin(o, c, h, l, b, lookback, bullish, mode="last_opposite",
               anchor=None):
    """OB 反向 K 线的取法

    last_opposite: BOS 前最后一根反向 K 线 (严格 ICT 常见口径)
    leg_extreme:   以腿起点 (最近确认 swing low/high) 为锚, 回找那根反向 K
                   (更接近"整段位移的起点/订单块")
    """
    if mode != "leg_extreme":
        return _last_opposite(o, c, b, lookback, bullish)
    start = max(0, b - lookback)
    if bullish:
        if anchor is not None:
            start = max(0, min(start, int(anchor)))
            j0 = int(anchor)
        else:
            j0 = int(np.argmin(l[start:b + 1])) + start
        for j in range(j0, start - 1, -1):
            if c[j] < o[j]:
                return j
        return None
    else:
        if anchor is not None:
            start = max(0, min(start, int(anchor)))
            j0 = int(anchor)
        else:
            j0 = int(np.argmax(h[start:b + 1])) + start
        for j in range(j0, start - 1, -1):
            if c[j] > o[j]:
                return j
        return None


def detect_ob(df, atr, cfg=None):
    """订单块检测 — 最近 swing 被收盘突破后, 回找最后一根反向 K 线"""
    c = _cfg(cfg, "ob")
    o, h, l, cc = _arr(df, "open"), _arr(df, "high"), _arr(df, "low"), _arr(df, "close")
    ts = df["timestamp"].values if "timestamp" in df.columns else None
    n = len(df)
    k = int(c["pivot_k"])
    ph, pl = _pivots(h, l, k)
    # (确认 bar, pivot 下标, 价格)
    conf_hi = sorted((i + k, i, float(h[i])) for i in ph)
    conf_lo = sorted((i + k, i, float(l[i])) for i in pl)
    pi = pj = 0
    act_hi = act_lo = None
    out = []
    for b in range(1, n):
        # 到 b 收盘时才可用 i+k<=b 的 pivot
        while pi < len(conf_hi) and conf_hi[pi][0] <= b:
            _ci, i, p = conf_hi[pi]
            act_hi = (i, p)
            pi += 1
        while pj < len(conf_lo) and conf_lo[pj][0] <= b:
            _ci, i, p = conf_lo[pj]
            act_lo = (i, p)
            pj += 1
        a = float(atr[b]) if np.isfinite(atr[b]) else 0.0
        if a <= 0:
            continue

        # 多头 BOS
        if (act_hi is not None
                and b - act_hi[0] <= int(c["max_swing_age"])
                and cc[b] > act_hi[1]):
            j = _ob_origin(o, cc, h, l, b, int(c["lookback"]), True,
                           c.get("origin_mode", "last_opposite"),
                           anchor=(act_lo[0] if act_lo is not None else None))
            made = False
            if j is not None:
                zl, zh = (min(o[j], cc[j]), max(o[j], cc[j])) if c["use_body"] \
                    else (float(l[j]), float(h[j]))
                width = zh - zl
                disp = float(cc[b]) - zl
                if (width >= c["min_width_atr"] * a
                        and width <= c["max_zone_atr"] * a
                        and disp >= c["min_disp_atr"] * a):
                    out.append(Zone(
                        "OB", "bullish", top=float(zh), bottom=float(zl),
                        created_at=b, origin_at=j,
                        created_ts=(ts[b] if ts is not None else None),
                        meta={"bos_price": float(act_hi[1]),
                              "disp_atr": float(disp / a),
                              "width_atr": float(width / a)}))
                    made = True
            # 只有 OB 真正成立才消费 swing; 位移不足时保留, 后续 bar 继续重试
            if made:
                act_hi = None

        # 空头 BOS
        if (act_lo is not None
                and b - act_lo[0] <= int(c["max_swing_age"])
                and cc[b] < act_lo[1]):
            j = _ob_origin(o, cc, h, l, b, int(c["lookback"]), False,
                           c.get("origin_mode", "last_opposite"),
                           anchor=(act_hi[0] if act_hi is not None else None))
            made = False
            if j is not None:
                zl, zh = (min(o[j], cc[j]), max(o[j], cc[j])) if c["use_body"] \
                    else (float(l[j]), float(h[j]))
                width = zh - zl
                disp = zh - float(cc[b])
                if (width >= c["min_width_atr"] * a
                        and width <= c["max_zone_atr"] * a
                        and disp >= c["min_disp_atr"] * a):
                    out.append(Zone(
                        "OB", "bearish", top=float(zh), bottom=float(zl),
                        created_at=b, origin_at=j,
                        created_ts=(ts[b] if ts is not None else None),
                        meta={"bos_price": float(act_lo[1]),
                              "disp_atr": float(disp / a),
                              "width_atr": float(width / a)}))
                    made = True
            if made:
                act_lo = None
    return out[-int(c["max_zones"]):]


# ── 状态推导 ─────────────────────────────────────────────────
def annotate(zone: Zone, df, atr, max_age_bars, h=None, l=None, c=None):
    """只用确认 bar 之后的已收盘 bar 推导区域状态 (因果)"""
    n = len(df)
    zone.age = max(0, n - 1 - zone.created_at)
    zone.end_at = n - 1
    start = zone.created_at + 1
    if start >= n:
        return zone
    if h is None or l is None or c is None:
        h, l, c = _arr(df, "high"), _arr(df, "low"), _arr(df, "close")
    a = float(atr[-1]) if np.isfinite(atr[-1]) and atr[-1] > 0 else 0.0
    eps = 1e-12

    if zone.side == "bullish":
        touch = l[start:] <= zone.top + eps
        filled = l[start:] <= zone.bottom + eps
        broken = c[start:] < zone.bottom
        if touch.any():
            zone.first_touch_at = int(np.argmax(touch)) + start
            zone.touch_count = int(touch.sum())
            min_low = float(np.min(l[start:]))
            zone.penetration_atr = (max(0.0, zone.top - min_low) / a) if a else 0.0
            j = zone.first_touch_at
            if c[j] > zone.top + eps:
                zone.reaction = "reject"
            elif c[j] < zone.bottom - eps:
                zone.reaction = "break"
            else:
                zone.reaction = "inside"
            rr = np.flatnonzero(c[j:] > zone.top)
            if len(rr):
                zone.reject_at = int(rr[0]) + j
        if filled.any():
            zone.filled_at = int(np.argmax(filled)) + start
        if broken.any():
            zone.break_at = int(np.argmax(broken)) + start
    else:
        touch = h[start:] >= zone.bottom - eps
        filled = h[start:] >= zone.top - eps
        broken = c[start:] > zone.top
        if touch.any():
            zone.first_touch_at = int(np.argmax(touch)) + start
            zone.touch_count = int(touch.sum())
            max_high = float(np.max(h[start:]))
            zone.penetration_atr = (max(0.0, max_high - zone.bottom) / a) if a else 0.0
            j = zone.first_touch_at
            if c[j] < zone.bottom - eps:
                zone.reaction = "reject"
            elif c[j] > zone.top + eps:
                zone.reaction = "break"
            else:
                zone.reaction = "inside"
            rr = np.flatnonzero(c[j:] < zone.bottom)
            if len(rr):
                zone.reject_at = int(rr[0]) + j
        if filled.any():
            zone.filled_at = int(np.argmax(filled)) + start
        if broken.any():
            zone.break_at = int(np.argmax(broken)) + start

    # 状态优先级: broken > filled > touched > fresh
    if zone.break_at is not None:
        zone.status = "broken"
        zone.end_at = zone.break_at
    elif zone.filled_at is not None:
        zone.status = "filled"
        zone.end_at = zone.filled_at
    elif zone.first_touch_at is not None:
        zone.status = "touched"
    else:
        zone.status = "fresh"
    if zone.age > max_age_bars and zone.status in ("fresh", "touched"):
        zone.status = "stale"
    return zone


def _dedupe(zones):
    """同 kind+side 且高度重叠的区域只保留更新的一个"""
    kept = []
    for z in sorted(zones, key=lambda x: x.created_at):
        dup = False
        for k in list(kept):
            if k.kind != z.kind or k.side != z.side:
                continue
            inter = max(0.0, min(k.top, z.top) - max(k.bottom, z.bottom))
            union = max(k.top, z.top) - min(k.bottom, z.bottom)
            if union > 0 and inter / union > 0.6:
                kept.remove(k)
                kept.append(z)
                dup = True
                break
        if not dup:
            kept.append(z)
    return kept


def _distance(zone: Zone, price: float):
    if zone.bottom <= price <= zone.top:
        return 0.0
    return min(abs(price - zone.top), abs(price - zone.bottom))


# ── 事件 (当前 bar) ─────────────────────────────────────────
def _events(zones, df, atr, price, approach_atr, rel=None, dow_dir=None, vp=None):
    n = len(df)
    prev = float(df["close"].values[-2]) if n >= 2 else price
    a = float(atr[-1]) if np.isfinite(atr[-1]) and atr[-1] > 0 else 1.0
    out = []
    for z in zones:
        if z.status == "stale":
            continue
        z.dist_atr = _distance(z, price) / a
        tags = []
        # 与关键位重合
        if rel:
            for side in ("support", "resistance"):
                lv = rel.get(side)
                if lv and abs(z.mid - lv["price"]) <= 0.5 * a:
                    tags.append("叠位")
                    break
        # 与 4H 段方向一致 (仅展示)
        if dow_dir in ("up", "down"):
            aligned = ((z.side == "bullish" and dow_dir == "up")
                       or (z.side == "bearish" and dow_dir == "down"))
            tags.append("顺4H" if aligned else "逆4H")
        if z.age <= 3:
            tags.append("新")
        # 与成交量分布节点重合 (HVN=吸筹/派发, LVN=真空)
        if vp:
            for node in vp.get("hvns") or []:
                _t, _b = node.get("top"), node.get("bottom")
                if _t is None or _b is None:
                    continue
                inter = min(z.top, _t) - max(z.bottom, _b)
                if inter > 0 and inter / max(z.width, 1e-12) >= 0.3:
                    tags.append("叠HVN")
                    break
            for node in vp.get("lvns") or []:
                _t, _b = node.get("top"), node.get("bottom")
                if _t is None or _b is None:
                    continue
                inter = min(z.top, _t) - max(z.bottom, _b)
                if inter > 0 and inter / max(z.width, 1e-12) >= 0.5:
                    tags.append("LVN")
                    break

        tag_s = ("·" + "·".join(tags)) if tags else ""
        if z.break_at == n - 1:
            out.append({"level": "L3", "type": "SMC穿透", "kind": z.kind,
                        "side": z.side, "side_cn": z.side_cn,
                        "price": float(z.mid), "zone": z.as_dict(),
                        "desc": f"{z.label} 收盘穿透 {z.top:.5g}-{z.bottom:.5g}"
                                f" ({z.width / a:.2f}ATR){tag_s}"})
        elif z.reject_at == n - 1 and z.first_touch_at != n - 1:
            out.append({"level": "L2", "type": "SMC拒绝", "kind": z.kind,
                        "side": z.side, "side_cn": z.side_cn,
                        "price": float(z.mid), "zone": z.as_dict(),
                        "desc": f"{z.label} 拒绝收回 (触后{n - 1 - z.first_touch_at}根)"
                                f" {z.top:.5g}-{z.bottom:.5g}{tag_s}"})
        elif z.filled_at == n - 1 and z.break_at is None:
            out.append({"level": "L2", "type": "SMC回补", "kind": z.kind,
                        "side": z.side, "side_cn": z.side_cn,
                        "price": float(z.mid), "zone": z.as_dict(),
                        "desc": f"{z.label} 影线回补 {z.top:.5g}-{z.bottom:.5g}{tag_s}"})
        elif z.first_touch_at == n - 1:
            react = {"reject": "拒绝", "break": "直接穿透",
                     "inside": "停留区内"}.get(z.reaction, z.reaction)
            out.append({"level": "L2", "type": "SMC触碰", "kind": z.kind,
                        "side": z.side, "side_cn": z.side_cn,
                        "price": float(z.mid), "zone": z.as_dict(),
                        "desc": f"进入{z.label} {z.top:.5g}-{z.bottom:.5g}"
                                f" 反应:{react}{tag_s}"})
        elif z.status == "fresh" and z.dist_atr <= approach_atr:
            prev_dist = _distance(z, prev) / a
            if prev_dist > approach_atr:
                out.append({"level": "L1", "type": "SMC接近", "kind": z.kind,
                            "side": z.side, "side_cn": z.side_cn,
                            "price": float(z.mid), "zone": z.as_dict(),
                            "desc": f"接近{z.label} {z.dist_atr:.2f}ATR"
                                    f" ({z.width / a:.2f}ATR宽){tag_s}"})
    # 同一区域同一 bar 只留最高级别事件
    pri = {"L3": 0, "L2": 1, "L1": 2}
    out.sort(key=lambda e: (pri.get(e["level"], 9), e["price"]))
    return out


# ── 对外入口 ─────────────────────────────────────────────────
def tag_bb_overlap(zones, df, atr, tol_atr=0.2):
    """区域形成时, 对应布林带是否落在区域内 (±tol_atr) → meta["bb_overlap"]"""
    c = _arr(df, "close")
    n = len(c)
    if n < 20:
        return
    ma = pd.Series(c).rolling(20).mean().to_numpy()
    sd = pd.Series(c).rolling(20).std().to_numpy()
    up = ma + 2 * sd
    lo = ma - 2 * sd
    for z in zones:
        i = min(max(int(z.created_at), 0), n - 1)
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        band = lo[i] if z.side == "bullish" else up[i]
        tol = tol_atr * a
        z.meta["bb_overlap"] = bool(
            np.isfinite(band) and z.bottom - tol <= band <= z.top + tol)


def analyze(df, cfg=None, tf="1h", price=None, rel=None,
            dow_dir=None, with_events=True, vp=None):
    """某周期 SMC 区域 + 当前 bar 事件

    df: 已收盘 K 线 (timestamp 列可选)
    cfg: config.yaml 的 smc 段
    rel: key_levels.level_relation 结果 (叠加关键位标记用)
    dow_dir: "up"/"down" (4H 段方向, 仅展示顺逆)
    """
    empty = {"zones": [], "events": [], "nearest": []}
    if df is None or len(df) < 30:
        return empty
    atr = _atr(df)
    if not np.isfinite(atr[-1]) or atr[-1] <= 0:
        return empty
    cfg = cfg or {}
    zones = detect_fvg(df, atr, cfg) + detect_ob(df, atr, cfg)
    if not zones:
        return empty
    max_age = int((cfg.get("max_age_bars")
                   or AGE_BY_TF.get(tf, 240)))
    # 超龄区域不会再报警, 也不必推导状态/画图
    n_now = len(df) - 1
    zones = [z for z in zones if n_now - z.created_at <= max_age]
    if not zones:
        return empty
    zones = _dedupe(zones)
    zz_h, zz_l, zz_c = _arr(df, "high"), _arr(df, "low"), _arr(df, "close")
    zones = [annotate(z, df, atr, max_age,
                      h=zz_h, l=zz_l, c=zz_c) for z in zones]
    tag_bb_overlap(zones, df, atr)
    px = float(price if price is not None else df["close"].values[-1])
    a = float(atr[-1])
    for z in zones:
        z.dist_atr = _distance(z, px) / a
    # 展示: 活跃区域优先, 再按距离; 失效区域保留作图上文
    show = [z for z in zones if z.status != "stale"]
    show.sort(key=lambda z: (z.status not in ("fresh", "touched"),
                             z.dist_atr, -z.created_at))
    max_show = int((cfg.get("max_show") or 8))
    show = show[:max_show]
    events = _events(zones, df, atr, px,
                     float(cfg.get("approach_atr", 0.5)),
                     rel=rel, dow_dir=dow_dir, vp=vp) if with_events else []
    nearest = []
    for side in ("bullish", "bearish"):
        cand = [z for z in show if z.side == side]
        if cand:
            nearest.append(cand[0].as_dict())
    return {"zones": [z.as_dict() for z in show],
            "events": events,
            "nearest": nearest}
