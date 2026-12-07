#!/usr/bin/env python3
"""策略信号引擎 — 顺趋势均值回归 (STRATEGY.md v1.0)

信号定义 (与回测口径一致):
- 做多: dev ≤ -2σ 且 close ≥ MA60 (顺势超卖)
- 做空: dev ≥ +2σ 且 close < MA60 (顺势超买)
- ATR 过滤: atr_pct > 阈值 (5M > 10bp)
- 入场价 = SMA - dir×2σ (挂限价单)
- 出场: ① 5ATR 止损 (入场时 ATR 锚定) ② 回归中轨 (|dev| < 0.5σ) ③ 60 根超时

本模块只输出信号判定 (信号/挂单价/出场判定), 不接触交易所。
"""
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .utils import compute_dev_series


@dataclass
class Signal:
    """一次入场信号"""
    symbol: str
    side: str                 # "long" / "short"
    entry_price: float        # 挂单价 (2σ 价)
    dev: float                # 触发时 dev
    atr: float                # 触发时 ATR (用于锚定止损)
    stop_price: float         # 5ATR 止损价
    signal_time: pd.Timestamp
    extra: dict = field(default_factory=dict)


@dataclass
class ExitDecision:
    """出场判定结果"""
    action: str               # "none" / "stop" / "regress" / "timeout"
    price: Optional[float] = None
    reason: str = ""


class Strategy:
    """顺趋势均值回归策略 — 纯函数信号判定 (无状态, 便于测试/回放)"""

    def __init__(self, params: dict):
        self.p = params
        self.bb_window = params["bb_window"]
        self.bb_std = params["bb_std"]
        self.ma_window = params["ma_window"]
        self.atr_period = params["atr_period"]
        self.atr_min = params["atr_min"]          # 0.001 (5M>10bp)
        self.atr_stop = params["atr_stop"]        # 5 ATR
        self.regress_sigma = params["regress_sigma"]  # 0.5σ
        self.timeout_bars = params["timeout_bars"]    # 60 根

    # ── 信号计算 (对新收盘 bar 调用) ─────────────────────────
    def series(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_dev_series(df, self.bb_window, self.bb_std, self.ma_window)

    def last_row(self, df: pd.DataFrame) -> dict | None:
        """只算最新 bar 的信号值 (增量, 快) — 供逐 bar 回放/实时使用

        返回 {open,high,low,close,sma,sigma,ma60,dev,atr,atr_pct} 或 None
        (数据不足时)。
        """
        import numpy as np
        n = len(df)
        need = max(self.bb_window, self.ma_window, self.atr_period) + 1
        if n < need:
            return None
        tail = df.tail(need)
        c = tail["close"].to_numpy(float)
        # SMA/σ: 最近窗口
        sma_v = float(c[-self.bb_window:].mean())
        sigma_v = float(c[-self.bb_window:].std(ddof=0))
        ma60_v = float(c[-self.ma_window:].mean())
        if sigma_v <= 0:
            return None
        close = float(c[-1])
        dev = (close - sma_v) / sigma_v
        # ATR (Wilder, 全序列计算太贵 → 用 tail 的 ewm 近似, 与 series 同口径)
        h = tail["high"].to_numpy(float)
        l = tail["low"].to_numpy(float)
        pc = np.empty(len(c))
        pc[0] = c[0]
        pc[1:] = c[:-1]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr_v = float(pd.Series(tr).ewm(alpha=1 / self.atr_period,
                                        adjust=False).mean().iloc[-1])
        return {
            "open": float(tail["open"].iloc[-1]),
            "high": float(h[-1]), "low": float(l[-1]), "close": close,
            "sma": sma_v, "sigma": sigma_v, "ma60": ma60_v, "dev": dev,
            "atr": atr_v, "atr_pct": atr_v / close if close else 0.0,
        }

    # ── 基于单行信号值的判定 (增量路径, 快) ──────────────────
    def check_entry_row(self, row: dict) -> Optional[Signal]:
        """用 last_row 输出判定入场 (挂单触及口径)

        方向门控 (收盘确认): close >= MA60 (多) / close < MA60 (空)
        成交 (盘中触及): bar 的 low <= 2σ价 (多) / high >= 2σ价 (空)
        — 触及即成交, 不等收盘 dev 确认 (挂单等触及语义)。
        """
        if row is None or row["sigma"] <= 0 or row["atr"] <= 0:
            return None
        if row["atr_pct"] <= self.atr_min:
            return None
        entry_px = row["sma"] - self.bb_std * row["sigma"]   # 做多 2σ 价
        entry_px_short = row["sma"] + self.bb_std * row["sigma"]  # 做空 2σ 价
        direction = None
        if row["close"] >= row["ma60"] and row["low"] <= entry_px:
            direction = "long"
        elif row["close"] < row["ma60"] and row["high"] >= entry_px_short:
            direction = "short"
        if direction is None:
            return None
        side = 1 if direction == "long" else -1
        entry_px = row["sma"] - side * self.bb_std * row["sigma"]
        stop_px = entry_px - side * self.atr_stop * row["atr"]
        return Signal(
            symbol="", side=direction, entry_price=entry_px, dev=row["dev"],
            atr=row["atr"], stop_price=stop_px, signal_time=None,
            extra={"close": row["close"], "ma60": row["ma60"], "filled": True})

    def check_exit_row(self, row: dict, position: dict) -> ExitDecision:
        """用 last_row 输出判定出场 (K线穿越口径)"""
        if row is None:
            return ExitDecision("none")
        side = 1 if position["side"] == "long" else -1
        if side == 1:
            stop_hit = row["low"] <= position["stop_price"]
        else:
            stop_hit = row["high"] >= position["stop_price"]
        regress_line = row["sma"] - side * self.regress_sigma * row["sigma"]
        if side == 1:
            regress_hit = row["high"] >= regress_line
        else:
            regress_hit = row["low"] <= regress_line
        if stop_hit and regress_hit:
            regress_hit = False
        timeout_hit = position.get("bars_held", 0) >= self.timeout_bars
        if stop_hit:
            return ExitDecision("stop", float(position["stop_price"]), "5ATR止损")
        if regress_hit:
            return ExitDecision("regress", regress_line, "回归中轨")
        if timeout_hit:
            return ExitDecision("timeout", float(row["close"]), "超时")
        return ExitDecision("none")

    def check_entry(self, df: pd.DataFrame, sig: pd.DataFrame | None = None) -> Optional[Signal]:
        """在最新已收盘 bar 上判定入场信号; 无信号返回 None

        df 必须含最新收盘 bar (调用方保证对齐/已收盘)。
        sig: 可选, 预先计算的信号序列 (避免重复计算)。
        成交判定 (挂单口径): 信号 bar 收盘后, 检查该 bar 是否覆盖挂单价
        (做多: low <= 挂单价; 做空: high >= 挂单价) — 覆盖即默认成交,
        成交价 = 挂单价。不依赖收盘价对挂单价的偏离。
        """
        if len(df) < max(self.bb_window, self.ma_window) + 2:
            return None
        sig = sig if sig is not None else self.series(df)
        row = sig.iloc[-1]
        if not all(pd.notna(row[c]) for c in ("sma", "sigma", "dev", "atr")):
            return None
        close = float(df["close"].iloc[-1])
        sym = str(df.attrs.get("symbol", "?"))
        if row.sigma <= 0 or row.atr <= 0 or row.atr_pct <= self.atr_min:
            return None
        direction = None
        if row.dev <= -self.bb_std and close >= row.ma60:
            direction = "long"
        elif row.dev >= self.bb_std and close < row.ma60:
            direction = "short"
        if direction is None:
            return None
        side = 1 if direction == "long" else -1
        entry_px = float(row.sma - side * self.bb_std * row.sigma)
        stop_px = entry_px - side * self.atr_stop * float(row.atr)
        # 挂单成交判定: 最新 bar 的 K 线是否覆盖挂单价
        high = float(sig["high"].iloc[-1])
        low = float(sig["low"].iloc[-1])
        if side == 1:
            filled = low <= entry_px
        else:
            filled = high >= entry_px
        if not filled:
            return None
        return Signal(
            symbol=sym, side=direction, entry_price=entry_px, dev=float(row.dev),
            atr=float(row.atr), stop_price=stop_px,
            signal_time=df.index[-1],
            extra={"close": close, "ma60": float(row.ma60), "filled": True})

    # ── 出场判定 (对持仓调用, 传入当前信号序列) ───────────────
    def check_exit(self, sig: pd.DataFrame, position: dict) -> ExitDecision:
        """判定持仓是否触发止损/回归/超时 — K线穿越口径

        position: {side, entry_price, stop_price, atr_entry, bars_held}
        sig: 当前已收盘信号序列 (含最新 bar)
        规则 (与回测一致):
        - 止损: 最新 bar 的 low <= stop (多) / high >= stop (空) → 穿越即出
        - 回归: 最新 bar 的 high >= 回归线 (多) / low <= 回归线 (空)
          回归线 = sma - dir×0.5σ (动态, 用最新已收盘值)
        - 超时: bars_held >= timeout_bars
        """
        if len(sig) == 0:
            return ExitDecision("none")
        row = sig.iloc[-1]
        if not pd.notna(row.dev) or not pd.notna(row.sma) or not pd.notna(row.sigma):
            return ExitDecision("none")
        side = 1 if position["side"] == "long" else -1
        high = float(sig["high"].iloc[-1])
        low = float(sig["low"].iloc[-1])
        # 止损 (K线穿越)
        if side == 1:
            stop_hit = low <= position["stop_price"]
        else:
            stop_hit = high >= position["stop_price"]
        # 回归线 = sma - dir×0.5σ (动态)
        regress_line = float(row.sma - side * self.regress_sigma * row.sigma)
        if side == 1:
            regress_hit = high >= regress_line
        else:
            regress_hit = low <= regress_line
        # 同根双命中: 保守按止损
        if stop_hit and regress_hit:
            regress_hit = False
        # 超时
        timeout_hit = position.get("bars_held", 0) >= self.timeout_bars
        if stop_hit:
            return ExitDecision("stop", float(position["stop_price"]), "5ATR止损")
        if regress_hit:
            return ExitDecision("regress", regress_line, "回归中轨")
        if timeout_hit:
            return ExitDecision("timeout", float(sig["close"].iloc[-1]), "超时")
        return ExitDecision("none")
