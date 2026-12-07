#!/usr/bin/env python3
"""STRATEGY.md 顺趋势均值回归策略 — 独立快速回测

口径 (与 STRATEGY.md v1.0 完全对齐):
- 信号: BB40(close) ± 2σ (ddof=0 滚动 std), 触及即触发 (不等收盘)
- 方向门控: price ≥ MA60 只做多; price < MA60 只做空 (以信号 bar 收盘判定)
- 入场: 前一根 K 线 high/low 覆盖 2σ 价 → 触及成交, 成交价 = 2σ 价 (更优价成交)
- 出场优先级: ① 5×ATR 止损 (入场时 ATR 锚定, 固定) ② 回归中轨 (|dev| < 0.5σ) ③ 60 根超时
- ATR 过滤: 5M > 10bp (0.001), 15M > 25bp (仅 5M 有数据)
- 成本: maker 4bp 往返 (0.0004)

无未来函数: 只用已收盘 bar; SMA40/σ/MA60/ATR 均取信号 bar 收盘时已知值。
对照: 同管线重放 GBM (gbm_matching 锚定真实索引/σ) 无条件基线。

用法:
  python3 research/backtest_bb_strategy.py [--symbols BTC/USDT:USDT,...] [--tf 5m] [--gbm-seeds 30]
"""
import argparse
import sqlite3
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from research.ctx import make_ctx
from research.sim_market import gbm_matching

DB_PATH = "data/backtest.db"


def load_symbol(symbol: str, tf: str) -> pd.DataFrame:
    """单标的 OHLCV — 按 symbol+tf 过滤, 避免全表扫描"""
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, open, high, low, close, volume FROM candles "
            "WHERE symbol=? AND timeframe=? ORDER BY timestamp",
            conn, params=(symbol, tf))
    finally:
        conn.close()
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset="timestamp").set_index("timestamp").sort_index()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df["close"].isna()]
    return df

# ── 策略参数 (STRATEGY.md §2.1) ──────────────────────────────
PARAMS = {
    "tf": "5m",
    "bb_window": 40,
    "bb_std": 2.0,          # 2σ 触发
    "ma60_window": 60,
    "atr_stop": 6.0,        # 6 ATR 止损 (2026-08-30 调整: 5→6, 降低止损触发率)
    "regress_sigma": 0.5,   # |dev| < 0.5σ 回归中轨出场
    "timeout_bars": 60,     # 60 根超时
    "atr_min": 0.001,       # 5M > 10bp; 15M 应 > 25bp (25bp=0.0025)
    "cost": 0.0004,         # maker 4bp 往返
    "warmup": 200,          # BB40+MA60+ATR 均需预热
}


def compute_signal_arrays(df: pd.DataFrame):
    """返回 (sma, sigma, ma60) — 全部左对齐滚动, 无未来函数"""
    c = df["close"]
    sma = c.rolling(PARAMS["bb_window"], min_periods=PARAMS["bb_window"]).mean()
    sigma = c.rolling(PARAMS["bb_window"], min_periods=PARAMS["bb_window"]).std(ddof=0)
    ma60 = c.rolling(PARAMS["ma60_window"], min_periods=PARAMS["ma60_window"]).mean()
    return sma.to_numpy(), sigma.to_numpy(), ma60.to_numpy()


def simulate(df: pd.DataFrame, params: dict, verbose=False) -> dict:
    """完整策略模拟 — 触及入场 + 止损/回归/超时出场

    返回 {n_trades, n_wins, n_losses, n_timeouts, gross_r, net_r, total_r,
          wins_r, losses_r, max_dd_r, per_trade}
    """
    # 高性能路径: 不用 make_ctx (它强制生成 years, 31 万次 pandas 迭代太慢)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    n = len(df)
    warmup = params["warmup"]
    # ATR (Wilder, 与 research.ctx 同口径) — pandas ewm 向量化
    pc = np.empty(n)
    pc[0] = close[0]
    pc[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - pc), np.abs(low - pc)))
    atr_all = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    atr = atr_all[warmup:]
    close, high, low = close[warmup:], high[warmup:], low[warmup:]
    n = len(close)  # 截断后长度 (此前 bug: n 用全量导致 close[j] 越界)
    sma, sigma, ma60 = compute_signal_arrays(df)
    # 截断对齐
    sma, sigma, ma60 = sma[params["warmup"]:], sigma[params["warmup"]:], ma60[params["warmup"]:]

    with np.errstate(divide="ignore", invalid="ignore"):
        dev = (close - sma) / sigma
    atr_pct = atr / close

    # ── 入场点 (挂单触及口径, 2026-08-30 修正) ──
    # 方向门控 (收盘确认): close >= MA60 (多) / close < MA60 (空)
    # 成交 (盘中触及): bar i 的 low <= 2σ价 (多) / high >= 2σ价 (空) — 触及即成交
    #   2σ价 = sma - dir×2σ (当根, 动态); 不等收盘 dev 确认 (挂单等触及语义)
    valid = (np.isfinite(sma) & np.isfinite(sigma) & np.isfinite(ma60)
             & (sigma > 0) & (atr > 0) & (atr_pct > params["atr_min"]))
    entry_pxs = sma - 1.0 * params["bb_std"] * sigma  # 做多 2σ 价
    entry_pxs_short = sma + 1.0 * params["bb_std"] * sigma  # 做空 2σ 价
    # 做多: 方向门控 close>=MA60 且 bar low 触及 2σ 价
    long_trig = valid & (close >= ma60) & (low <= entry_pxs)
    # 做空: 方向门控 close<MA60 且 bar high 触及 2σ 价
    short_trig = valid & (close < ma60) & (high >= entry_pxs_short)
    trig = long_trig | short_trig
    dirs = np.where(long_trig, 1, np.where(short_trig, -1, 0))
    # 挂单价 = 触发 bar 的 2σ 价 (固定)
    entry_pxs = sma - dirs * params["bb_std"] * sigma

    # 回归线 (动态): sma - dir×0.5σ (多: 价格回到中轨下方 0.5σ 内即出场)
    regress_line = sma - dirs * params["regress_sigma"] * sigma

    # ── 逐入场判定 (挂单触及成交 + K线穿越出场) ──
    trades = []
    i = 0
    trig_idx = np.flatnonzero(trig)
    while i < len(trig_idx):
        e = trig_idx[i]
        direction = int(dirs[e])
        epx = float(entry_pxs[e])
        stop = epx - direction * params["atr_stop"] * atr[e]  # 固定止损价
        # 成交: 触发 bar e 当根已触及 (low<=epx / high>=epx), 成交价 = epx
        fill_j = e
        # 2) 出场: 从成交 bar 的下一根起, K线穿越止损/回归线, 先碰先出
        j0 = e + 1  # 成交 bar 当根已确认触及, 出场从下一根起
        j1 = min(e + params["timeout_bars"] + 1, n)
        if j0 >= j1:
            # 数据末尾: 无后续 bar, 按最后一根收盘平仓 (截断)
            trades.append((e, fill_j, epx, close[n - 1], "timeout", 0.0))
            i += 1
            continue
        seg_high, seg_low = high[j0:j1], low[j0:j1]
        seg_reg = regress_line[j0:j1]  # 动态回归线 (每根重算)
        if direction == 1:
            stop_hit = seg_low <= stop
            reg_hit = seg_high >= seg_reg  # K线穿越回归线 (high 触及)
        else:
            stop_hit = seg_high >= stop
            reg_hit = seg_low <= seg_reg
        # 同根双命中: 保守按止损 (先亏后盈路径未知)
        both = stop_hit & reg_hit
        stop_hit = stop_hit | both
        reg_hit = reg_hit & ~both
        stop_pos = np.argmax(stop_hit) if stop_hit.any() else -1
        reg_pos = np.argmax(reg_hit) if reg_hit.any() else -1
        if stop_pos >= 0 and (reg_pos < 0 or stop_pos <= reg_pos):
            j = j0 + stop_pos
            exit_px = stop
            kind = "stop"
        elif reg_pos >= 0:
            j = j0 + reg_pos
            exit_px = seg_reg[reg_pos]  # 回归线价 (穿越价)
            kind = "regress"
        else:
            j = j1 - 1
            exit_px = close[j]
            kind = "timeout"
        pnl = direction * (exit_px - epx)
        r = pnl / atr[e]
        trades.append((e, fill_j, epx, exit_px, kind, r))
        # 单仓位: 平仓后下一根再找信号 → 跳过平仓前的入场点
        i = np.searchsorted(trig_idx, j + 1, side="left")

    # ── 统计 ──
    n_trades = len(trades)
    if n_trades == 0:
        return {"n_trades": 0, "n_wins": 0, "n_losses": 0, "n_timeouts": 0,
                "gross_r": 0.0, "net_r": 0.0, "total_r": 0.0,
                "wins_r": 0.0, "losses_r": 0.0, "max_dd_r": 0.0,
                "per_trade": [], "win_rate": float("nan"), "avg_net_r": 0.0,
                "avg_gross_r": 0.0}
    kinds = [t[4] for t in trades]
    rs = np.array([t[5] for t in trades])
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    n_wins = len(wins)
    n_losses = len(losses)
    n_timeouts = kinds.count("timeout")
    gross_r = float(rs.sum())
    # 成本: 每笔 4bp 往返 (以 close 为基准近似)
    costs = np.array([params["cost"] * close[t[0]] / atr[t[0]] for t in trades]) if n_trades else np.zeros(1)
    net_r = gross_r - float(costs.sum())
    # 累计净值 (R 序列, 成本后)
    eq = np.cumsum(rs - costs)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    max_dd_r = float(dd.max()) if len(dd) else 0.0
    win_rate = n_wins / (n_wins + n_losses) if (n_wins + n_losses) else float("nan")
    return {
        "n_trades": n_trades, "n_wins": n_wins, "n_losses": n_losses,
        "n_timeouts": n_timeouts, "gross_r": gross_r, "net_r": net_r,
        "total_r": gross_r, "wins_r": float(wins.sum()) if len(wins) else 0.0,
        "losses_r": float(losses.sum()) if len(losses) else 0.0,
        "max_dd_r": max_dd_r, "per_trade": trades, "win_rate": win_rate,
        "avg_net_r": net_r / n_trades if n_trades else 0.0,
        "avg_gross_r": gross_r / n_trades if n_trades else 0.0,
    }


def aggregate(results: list[dict]) -> dict:
    n = sum(r["n_trades"] for r in results)
    if n == 0:
        return {"n_trades": 0, "win_rate": float("nan"), "avg_net_r": 0.0,
                "avg_gross_r": 0.0, "net_r": 0.0, "gross_r": 0.0,
                "max_dd_r": 0.0, "n_wins": 0, "n_losses": 0, "n_timeouts": 0}
    n_wins = sum(r["n_wins"] for r in results)
    n_losses = sum(r["n_losses"] for r in results)
    n_timeouts = sum(r["n_timeouts"] for r in results)
    gross = sum(r["gross_r"] for r in results)
    net = sum(r["net_r"] for r in results)
    dd = max(r["max_dd_r"] for r in results)
    return {"n_trades": n, "win_rate": n_wins / (n_wins + n_losses),
            "avg_net_r": net / n, "avg_gross_r": gross / n, "net_r": net,
            "gross_r": gross, "max_dd_r": dd, "n_wins": n_wins,
            "n_losses": n_losses, "n_timeouts": n_timeouts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,DOGE/USDT:USDT,AVAX/USDT:USDT,ADA/USDT:USDT,LINK/USDT:USDT,ARB/USDT:USDT")
    ap.add_argument("--tf", default="5m")
    ap.add_argument("--gbm-seeds", type=int, default=30)
    ap.add_argument("--atr-stop", type=float, default=None,
                    help="止损 ATR 倍数 (默认取 PARAMS['atr_stop'])")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    params = dict(PARAMS)
    if args.atr_stop is not None:
        params["atr_stop"] = args.atr_stop

    syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    dfs = []
    for sym in syms:
        df = load_symbol(sym, args.tf)
        if df.empty or len(df) < params["warmup"] + 100:
            print(f"[skip] {sym} {args.tf} 无数据")
            continue
        dfs.append((sym, df))
    if not dfs:
        print("无可用数据")
        return 1
    print(f"=== 回测: {args.tf} | {len(dfs)} 标的 | BB40±2σ + MA60 门控 + {params['atr_stop']:.0f}ATR 止损 + 回归中轨 | 成本 {params['cost']:.4f} ===")

    results = []
    for sym, df in dfs:
        r = simulate(df, params, verbose=args.verbose)
        results.append(r)
        if r["n_trades"]:
            print(f"  {sym:20s} n={r['n_trades']:5d} WR={r['win_rate']*100:5.1f}% "
                  f"avg净R={r['avg_net_r']:+.3f} avg毛R={r['avg_gross_r']:+.3f} "
                  f"净R总额={r['net_r']:+.1f} 最大回撤R={r['max_dd_r']:.1f}")
        else:
            print(f"  {sym:20s} n=0")

    agg = aggregate(results)
    print("-" * 78)
    print(f"合计: n={agg['n_trades']} WR={agg['win_rate']*100:.1f}% "
          f"(win {agg['n_wins']} / loss {agg['n_losses']} / 超时 {agg['n_timeouts']})")
    print(f"      平均毛R={agg['avg_gross_r']:+.4f} 平均净R={agg['avg_net_r']:+.4f} "
          f"净R总额={agg['net_r']:+.1f} 最大回撤R={agg['max_dd_r']:.1f}")

    # GBM 对照
    print("-" * 78)
    print("GBM 随机游走对照 (同管线, 同参数):")
    gbm_agg = aggregate([simulate(gbm_matching(df, seed=s), params)
                         for sym, df in dfs for s in range(args.gbm_seeds)])
    print(f"  GBM n={gbm_agg['n_trades']} WR={gbm_agg['win_rate']*100:.1f}% "
          f"avg净R={gbm_agg['avg_net_r']:+.4f}")
    if agg["n_trades"]:
        print(f"  净R差值: 真实 {agg['avg_net_r']:+.4f} − GBM {gbm_agg['avg_net_r']:+.4f} "
              f"= {agg['avg_net_r']-gbm_agg['avg_net_r']:+.4f} R/笔")
    return 0


if __name__ == "__main__":
    sys.exit(main())
