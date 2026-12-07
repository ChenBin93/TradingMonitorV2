#!/usr/bin/env python3
"""指标计算工具 — 全部左对齐滚动 (无未来函数)

与回测口径完全一致:
- SMA(window) / rolling_std(ddof=0) 左对齐 (tail 期 NaN)
- ATR: Wilder RMA (ewm alpha=1/period, adjust=False), 与 research.ctx 一致
"""
import numpy as np
import pandas as pd


def sma(s: pd.Series, window: int) -> pd.Series:
    """简单移动平均 — 左对齐, 不足 window 根为 NaN"""
    return s.rolling(window, min_periods=window).mean()


def rolling_std0(s: pd.Series, window: int) -> pd.Series:
    """滚动标准差 (ddof=0, 与回测/STRATEGY 一致)"""
    return s.rolling(window, min_periods=window).std(ddof=0)


def atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR — ewm(alpha=1/period, adjust=False) 左对齐"""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def compute_dev_series(df: pd.DataFrame, bb_window: int, bb_std: float,
                       ma_window: int) -> pd.DataFrame:
    """策略信号序列 — 全部已收盘 bar 左对齐

    返回 DataFrame 索引与 df 相同, 列:
      sma, sigma, ma60, dev, atr, atr_pct
    dev = (close - SMA) / σ; atr_pct = atr / close
    """
    c = df["close"]
    s = sma(c, bb_window)
    sig = rolling_std0(c, bb_window)
    m = sma(c, ma_window)
    a = atr_series(df)
    dev = (c - s) / sig
    out = pd.DataFrame({
        "open": df["open"], "high": df["high"], "low": df["low"],
        "close": c, "sma": s, "sigma": sig, "ma60": m, "dev": dev,
        "atr": a, "atr_pct": a / c,
    })
    return out
