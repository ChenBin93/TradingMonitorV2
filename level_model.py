#!/usr/bin/env python3
"""分类型关键位模型 (prototype)

三类关键位:
  swing    结构位: 确认 pivot high/low, 最近 1-2 个/方向, 0.4 ATR 内合并
  reaction 反应位: pivot 聚类, 最少 2 触, 触碰间隔 >4 根, 容差 0.4 ATR
  time     时间位: 前一日 high/low/close, 前一周 high/low

SMC 的 OB 单独作为事件层; swing 落在 OB 区间 ±0.2 ATR 内时合并成
"swing+OB" 区域 (只报一次).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smc import _pivots


@dataclass
class Level:
    kind: str                 # swing | reaction | time | swing+OB
    side: str                 # support | resistance
    price: float
    top: float
    bottom: float
    touch: int = 1
    age: int = 0
    last_touch_at: int | None = None
    sources: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def label(self):
        if self.kind == "swing+OB":
            return f"{self.meta.get('ob_label', 'OB')} + swing"
        if self.kind == "time":
            return self.meta.get("label", "时间位")
        return {"swing": "结构位", "reaction": "反应位",
                "time": "时间位"}.get(self.kind, self.kind)

    def as_dict(self):
        return {
            "kind": self.kind, "side": self.side, "price": float(self.price),
            "top": float(self.top), "bottom": float(self.bottom),
            "touch": int(self.touch), "age": int(self.age),
            "label": self.label, "sources": list(self.sources),
            "band": float((self.top - self.bottom) / 2),
            "meta": dict(self.meta),
        }


def _side_of(price, cur):
    return "support" if price <= cur else "resistance"


def _cluster_events(events, tol):
    """events: [(idx, price)] -> [[(idx,price), ...], ...]"""
    if not events:
        return []
    events = sorted(events, key=lambda x: x[1])
    groups = []
    for e in events:
        if groups and abs(e[1] - groups[-1][-1][1]) <= tol:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def swing_levels(df, atr, k=2, lookback=200, merge_atr=0.4,
                 max_each_side=2, band_atr=0.2):
    if df is None or len(df) < 2 * k + 2:
        return []
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    cur = float(df["close"].iloc[-1])
    n = len(df)
    a = float(atr[-1]) if atr is not None and len(atr) else 1.0
    start = max(0, n - lookback)
    ph, pl = _pivots(h, l, k)
    ev = [(int(i), float(h[i])) for i in ph if i >= start]
    ev += [(int(i), float(l[i])) for i in pl if i >= start]
    out = []
    for g in _cluster_events(ev, merge_atr * a):
        g.sort(key=lambda x: x[0])
        last_i = g[-1][0]
        price = g[-1][1]
        side = _side_of(price, cur)
        band = band_atr * a
        out.append(Level(
            kind="swing", side=side, price=price,
            top=price + band, bottom=price - band,
            touch=len(g), age=n - 1 - last_i, last_touch_at=last_i,
            sources=["swing"],
            meta={"confirmed_at": last_i + k, "pivots": [x[0] for x in g]}))
    # 每侧按离现价最近保留
    final = []
    for side in ("support", "resistance"):
        cand = [x for x in out if x.side == side]
        cand.sort(key=lambda x: abs(x.price - cur))
        final += cand[:max_each_side]
    return final


def reaction_zones(df, atr, lookback=300, tol_atr=0.4, min_touch=2,
                   min_gap=5, max_each_side=2):
    if df is None or len(df) < 20:
        return []
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    cur = float(df["close"].iloc[-1])
    n = len(df)
    a = float(atr[-1]) if atr is not None and len(atr) else 1.0
    start = max(0, n - lookback)
    ph, pl = _pivots(h, l, 2)
    ev = [(int(i), float(h[i])) for i in ph if i >= start]
    ev += [(int(i), float(l[i])) for i in pl if i >= start]
    out = []
    for g in _cluster_events(ev, tol_atr * a):
        g.sort(key=lambda x: x[0])
        # 触碰间隔 > min_gap 才算独立触碰
        kept = []
        for x in g:
            if not kept or x[0] - kept[-1][0] > min_gap:
                kept.append(x)
        if len(kept) < min_touch:
            continue
        prices = [x[1] for x in kept]
        center = float(np.median(prices))
        band = tol_atr * a / 2.0
        last_i = kept[-1][0]
        side = _side_of(center, cur)
        out.append(Level(
            kind="reaction", side=side, price=center,
            top=center + band, bottom=center - band,
            touch=len(kept), age=n - 1 - last_i, last_touch_at=last_i,
            sources=["reaction"],
            meta={"touches": [x[0] for x in kept]}))
    final = []
    for side in ("support", "resistance"):
        cand = [x for x in out if x.side == side]
        cand.sort(key=lambda x: abs(x.price - cur))
        final += cand[:max_each_side]
    return final


def time_levels(daily_df, price, atr):
    """前一日 high/low/close + 前一周 high/low"""
    if daily_df is None or len(daily_df) < 2:
        return []
    d = daily_df.copy()
    if "timestamp" in d.columns:
        d = d.set_index("timestamp")
    elif "index" in d.columns and pd.api.types.is_datetime64_any_dtype(d["index"]):
        d = d.set_index("index")
    elif not isinstance(d.index, pd.DatetimeIndex):
        for col in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[col]):
                d = d.set_index(col)
                break
    d = d.sort_index()
    try:
        a = float(atr[-1]) if len(atr) else 1.0
    except TypeError:
        a = float(atr) if atr is not None else 1.0
    band = 0.1 * a
    out = []
    now = pd.Timestamp.utcnow().normalize()
    last_date = d.index[-1].normalize() if len(d) else now
    if last_date.tzinfo is None:
        now = now.tz_localize(None)
    else:
        now = now.tz_convert(last_date.tz)
    prev = d.iloc[-2] if (len(d) >= 2 and last_date >= now) else d.iloc[-1]
    for label, px in (("前日高", float(prev["high"])),
                      ("前日低", float(prev["low"]))):
        out.append(Level(
            kind="time", side=_side_of(px, price), price=px,
            top=px + band, bottom=px - band, touch=1, age=0,
            sources=["time"], meta={"label": label}))
    try:
        w = d.resample("W-SUN").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum"}).dropna(subset=["close"])
        if len(w) >= 2:
            pw = w.iloc[-2] if w.index[-1].normalize() >= now else w.iloc[-1]
            for label, px in (("前周高", float(pw["high"])),
                              ("前周低", float(pw["low"]))):
                out.append(Level(
                    kind="time", side=_side_of(px, price), price=px,
                    top=px + band, bottom=px - band, touch=1, age=0,
                    sources=["time"], meta={"label": label}))
    except Exception:
        pass
    return out


def merge_swing_ob(swings, ob_zones, atr, tol_atr=0.2):
    """swing 落在 OB 区间 ±tol 内 -> 合并; 返回 (standalone, merged)"""
    a = float(atr[-1]) if atr is not None and len(atr) else 1.0
    tol = tol_atr * a
    standalone, merged = [], []
    for s in swings:
        hit = None
        for z in ob_zones or []:
            zside = "support" if z.get("side") == "bullish" else "resistance"
            if zside != s.side:
                continue
            if (z.get("bottom", 0) - tol <= s.price
                    <= z.get("top", 0) + tol):
                hit = z
                break
        if hit is None:
            standalone.append(s)
            continue
        merged.append(Level(
            kind="swing+OB", side=s.side, price=s.price,
            top=float(hit["top"]), bottom=float(hit["bottom"]),
            touch=s.touch, age=s.age, last_touch_at=s.last_touch_at,
            sources=["swing", "OB"],
            meta={"ob_label": hit.get("label", ""),
                  "ob_status": hit.get("status", ""),
                  "swing_touch": s.touch,
                  "bb_overlap": bool((hit.get("meta") or {}).get(
                      "bb_overlap", False)),
                  "hvn_overlap": bool((hit.get("meta") or {}).get(
                      "hvn_overlap", False)),
                  "time_overlap": bool((hit.get("meta") or {}).get(
                      "time_overlap", False)),
                  "fib_overlap": bool((hit.get("meta") or {}).get(
                      "fib_overlap", False))}))
    return standalone, merged
