#!/usr/bin/env python3
"""端到端回放测试 — 用 backtest.db 历史数据驱动 Trader (paper 模式)

验证完整闭环: 信号 → 成交开仓 → 出场 (止损/回归/超时) → 状态持久化。
不回放实时节奏, 直接循环喂 bar (最快速度)。

用法:
  python3 live_trader/tests/test_replay_e2e.py [--symbol BTC/USDT:USDT] [--start 2023-08-01] [--bars 50000]
"""
import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import sqlite3
import pandas as pd

from live_trader.main import Trader, load_yaml
from live_trader.executor import PaperBroker

log = logging.getLogger("test.e2e")


def load_bars(symbol: str, tf: str, start: str, bars: int) -> pd.DataFrame:
    conn = sqlite3.connect(os.path.join(ROOT, "data/backtest.db"))
    q = ("SELECT timestamp, open, high, low, close, volume FROM candles "
         "WHERE symbol=? AND timeframe=? AND timestamp >= ? ORDER BY timestamp LIMIT ?")
    df = pd.read_sql_query(q, conn, params=[symbol, tf, start, bars])
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTC/USDT:USDT")
    ap.add_argument("--start", default="2023-08-01")
    ap.add_argument("--bars", type=int, default=150000)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_yaml(os.path.join(ROOT, "live_trader/config.yaml"))
    cfg["symbol"]["name"] = args.symbol
    trader = Trader(cfg, {}, mode="paper")

    df = load_bars(args.symbol, trader.tf, args.start, args.bars)
    log.info("回放 %s %s %d bars", args.symbol, trader.tf, len(df))
    # 预热: 前 200 根只积累历史不交易
    warmup = 200
    for i, (ts, row) in enumerate(df.iterrows()):
        hist = df.iloc[max(0, i - 199):i + 1]
        bar = row.to_dict()
        if i < warmup:
            trader.history[args.symbol] = hist
            continue
        trader.history[args.symbol] = hist
        trader.on_bar(bar, hist)

    broker = trader.broker
    log.info("=== 回放完成 ===")
    log.info("已平仓 %d 笔, 当前持仓: %s", len(broker.trades_log),
             "有" if broker.get_position(args.symbol) else "无")
    log.info("统计: %s", trader.state.summary())
    if broker.trades_log:
        wins = sum(1 for t in broker.trades_log if t["pnl"] > 0)
        losses = sum(1 for t in broker.trades_log if t["pnl"] <= 0)
        total_pnl = sum(t["pnl"] for t in broker.trades_log)
        log.info("胜 %d / 负 %d, 总盈亏 %.4f USDT (paper 100U 起)",
                 wins, losses, total_pnl)
        for t in broker.trades_log[:5]:
            log.info("  示例: %s %s entry=%.1f exit=%.1f pnl=%.3f (%s)",
                     t["symbol"], t["side"], t["entry_price"], t["exit_price"],
                     t["pnl"], t["reason"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
