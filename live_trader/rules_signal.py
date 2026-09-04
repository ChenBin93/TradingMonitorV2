#!/usr/bin/env python3
"""规则式高频信号引擎 — 压测/校准用 (无模型, 无 edge)

4 个引擎, 均遵循 signal_base 协议 (from_json/add_bar/on_bar/snapshot):

1. AlignBarLong   (align_bar):  阳线做多, 阴线平多转空? 否 — 阳线持多/阴线平多空仓
2. AlignBarShort  ... 实际为 4 个独立引擎:
   - candle_trend   (candle_trend):   阳线多/阴线空 (always 持仓, 翻转=平旧开新)
   - candle_rev     (candle_rev):     阴线多/阳线空 (反向)
   - ma_cross_5_10  (ma_cross_510):   5MA 上穿 10MA 多 / 下穿空
   - ma_cross_10_20 (ma_cross_1020):  10MA 上穿 20MA 多 / 下穿空

设计意图 (压测):
- 每根 5M bar 都可能触发方向翻转 → 高频成交压测框架
- 无未来函数: 只用已收盘 bar 的 close/MA, 信号 bar 的 close 价成交
  (回测口径: 收盘信号 + 收盘价成交, 与 unified runner 的市价执行一致)

均线窗口在 on_bar 时按 history 滚动计算, 每根都因果 (只用 ≤ t 的 close)。
"""
import json
import logging
from typing import Optional

import pandas as pd

log = logging.getLogger("trader.rules")

WARMUP = 0  # 引擎自身不预热, 由 unified warmup_bar 喂足后再进主循环


# ── 方向判定器 ───────────────────────────────────────────────
def _candle_dir(close_prev: float, close: float) -> Optional[str]:
    """阳线→'long', 阴线→'short', 十字→None"""
    if close > close_prev:
        return "long"
    if close < close_prev:
        return "short"
    return None


def _ma_dir(closes, fast: int, slow: int) -> Optional[str]:
    """fastMA vs slowMA: 上多下空; 不足窗口返回 None"""
    if len(closes) < slow + 1:
        return None
    c = pd.Series(closes)
    fa = c.rolling(fast).mean().iloc[-1]
    sa = c.rolling(slow).mean().iloc[-1]
    if fa > sa:
        return "long"
    if fa < sa:
        return "short"
    return None


class _RuleEngine:
    """规则引擎公共骨架: history 累积 + 方向判定 + flip 动作"""

    # 子类覆写
    NAME = "rule"
    SIDE_DESC = ""
    HIST_CAP = 400  # history 上限 (MA20 最远窗口 + 余量, 防无限增长)

    def __init__(self, *a, **kw):
        self.history = pd.DataFrame(columns=["open", "high", "low",
                                             "close", "volume"])
        self._last_bar_ts = None
        self._held_side = None   # 引擎当前"期望方向"
        self._dir_state = None

    @classmethod
    def from_json(cls, path: str = "") -> "_RuleEngine":
        # 规则引擎无模型; path 若给则尝试读取 (保持协议一致)
        if path:
            with open(path) as f:
                json.load(f)  # 仅校验格式
        return cls()

    # ── 数据 ────────────────────────────────────────────────
    def add_bar(self, bar: dict):
        ts = bar.get("timestamp", bar.get("ts"))
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        self.history.loc[ts] = [float(bar["open"]), float(bar["high"]),
                                float(bar["low"]), float(bar["close"]),
                                float(bar.get("volume", 0.0))]
        self.history = self.history.sort_index()
        if len(self.history) > self.HIST_CAP:
            self.history = self.history.iloc[-self.HIST_CAP:]
        self._last_bar_ts = ts

    # 子类实现: 给定最近 closes, 返回期望方向 (None=无信号保持)
    def _dir(self, closes: list) -> Optional[str]:
        raise NotImplementedError

    def on_bar(self, bar: dict) -> dict:
        self.add_bar(bar)
        n = len(self.history)
        if n < 3:
            return {"action": "none", "reason": "warmup",
                    "bar_ts": self._last_bar_ts}
        closes = self.history["close"].tolist()
        d = self._dir(closes)
        if d is None:
            # 无信号 (十字/粘合): 保持当前方向不动
            if self._held_side is None:
                return {"action": "none", "reason": "no_dir",
                        "bar_ts": self._last_bar_ts}
            return {"action": "hold", "side": self._held_side,
                    "bar_ts": self._last_bar_ts}
        if d == self._held_side:
            # 方向未变: 持仓继续 (空仓则入场)
            if self._dir_state is None:
                self._dir_state = d
                self._held_side = d
                return {"action": "open", "side": d,
                        "price": float(closes[-1]), "reason": "entry",
                        "bar_ts": self._last_bar_ts}
            return {"action": "hold", "side": d, "bar_ts": self._last_bar_ts}
        # 方向翻转 (或首次): 平旧开新由 unified 仲裁执行
        was_side = self._held_side
        self._held_side = d
        self._dir_state = d
        return {"action": "open", "side": d, "price": float(closes[-1]),
                "reason": "flip" if was_side else "entry",
                "prev_side": was_side, "bar_ts": self._last_bar_ts}

    def snapshot(self) -> dict:
        return {"name": self.NAME, "dir": self._dir_state,
                "history_bars": len(self.history)}


# ── 4 个引擎 ─────────────────────────────────────────────────
class CandleTrend(_RuleEngine):
    """阳线持多/阴线持空 — always on 顺 K"""

    NAME = "candle_trend"
    SIDE_DESC = "阳线多/阴线空"

    def _dir(self, closes):
        return _candle_dir(closes[-2], closes[-1])


class CandleRev(_RuleEngine):
    """阳线做空/阴线做多 — always on 逆 K"""

    NAME = "candle_rev"
    SIDE_DESC = "阳线空/阴线多"

    def _dir(self, closes):
        d = _candle_dir(closes[-2], closes[-1])
        if d is None:
            return None
        return "short" if d == "long" else "long"


class MACross510(_RuleEngine):
    """5MA 与 10MA 交叉"""

    NAME = "ma_cross_510"
    SIDE_DESC = "MA5/MA10"

    def _dir(self, closes):
        return _ma_dir(closes, 5, 10)


class MACross1020(_RuleEngine):
    """10MA 与 20MA 交叉"""

    NAME = "ma_cross_1020"
    SIDE_DESC = "MA10/MA20"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._held_side = None
        self._dir_state = None

    def _dir(self, closes):
        return _ma_dir(closes, 10, 20)


# 统一注册表 (signal_base 自动发现)
from live_trader.signal_base import register  # noqa: E402

register("candle_trend", CandleTrend)
register("candle_rev", CandleRev)
register("ma_cross_510", MACross510)
register("ma_cross_1020", MACross1020)
