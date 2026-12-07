#!/usr/bin/env python3
"""BBML demo 信号触发测试 — 人为构造深偏离场景验证自动交易链路

做法: 加载当前行情 → 把尾部若干根 close 压低/抬高制造 dev<-2σ (做多) 或
dev>+2σ (做空) → 喂 run_signals → 若产生入场信号, 走正常开仓逻辑在
OKX demo 真实下单。用于验证"策略信号 → 自动开仓"端到端。

用法:
  python3.10 live_trader/bbml_force_trigger.py --side long [--qty 0.0064]
"""
import argparse
import json
import sys
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import yaml

from bb_ml_reversion.strategy_bb_ml import BBMLReversion
from live_trader.executor import OkxBroker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="long", choices=["long", "short"])
    ap.add_argument("--qty", type=float, default=0.0064)
    ap.add_argument("--hold-sec", type=float, default=15,
                    help="开仓后持有秒数再平仓 (验证出场链路)")
    ap.add_argument("--auto-close", action="store_true", default=True,
                    help="验证后自动平仓")
    args = ap.parse_args()

    secrets = yaml.safe_load(open(os.path.join(ROOT, "live_trader", "secrets_bbml.yaml")))
    b = OkxBroker({"sandbox": True}, secrets)
    print(f"余额: {b.get_equity():.2f} USDT")

    # 1. 加载行情
    df5 = b.get_candles("BTC/USDT:USDT", "5m", 300)
    df1 = b.get_candles("BTC/USDT:USDT", "1h", 300)
    df4 = b.get_candles("BTC/USDT:USDT", "4h", 300)
    # 补足 5m 历史 (demo 只给 ~5 天, 足够 15M 指标)
    # 构造深偏离: 尾部 ~15 根 close 压低 (做多) / 抬高 (做空)
    n_press = 12
    mid = df5["close"].rolling(20).mean()
    sd = df5["close"].rolling(20).std(ddof=0)
    dev = (df5["close"] - mid) / sd
    last_dev = dev.iloc[-1]
    print(f"当前 dev (最新): {last_dev:.2f} (|dev|<2 无信号)")
    df5f = df5.copy()
    shift = 3.0 * sd.iloc[-1]  # 压到 ~-3σ
    if args.side == "long":
        df5f.loc[df5f.index[-n_press:], "close"] -= shift
        df5f.loc[df5f.index[-n_press:], "low"] -= shift
    else:
        df5f.loc[df5f.index[-n_press:], "close"] += shift
        df5f.loc[df5f.index[-n_press:], "high"] += shift

    # 2. 喂信号
    m = json.load(open(os.path.join(ROOT, "bb_ml_reversion", "models_btc.json")))
    em = {int(k): (np.array(v["coef"]), float(v["threshold"]))
          for k, v in m["entry_models"].items()}
    xm = np.array(m["exit_model"]["coef"])
    strat = BBMLReversion()
    sig = strat.run_signals(df5f, df_1h=df1, df_4h=df4,
                            entry_models=em, exit_model=xm)
    last_state = int(sig.iloc[-1])
    print(f"构造偏离后信号状态: {last_state} (1=做多 -1=做空 0=无)")

    # 3. 若信号产生, 真下单
    if last_state == 0:
        print("!! 构造后仍无信号 (阈值未过), 未下单")
        return
    side = "buy" if last_state == 1 else "sell"
    pos = b.open_market("BTC/USDT:USDT", side, args.qty,
                        {"side": "long" if last_state == 1 else "short",
                         "trigger": "force_test"})
    print(f"!! demo 自动开仓: {side} entry={pos.get('entry_price')} "
          f"qty={args.qty}")

    if args.auto_close and args.hold_sec > 0:
        time.sleep(args.hold_sec)
        rec = b.close_market("BTC/USDT:USDT", args.qty, {"reason": "force_test_close"})
        print(f"!! 自动平仓: exit={rec.get('exit_price') if rec else None}")
        time.sleep(1)
        print(f"平仓后持仓: {b.get_position('BTC/USDT:USDT')}")
        print(f"余额: {b.get_equity():.2f} USDT")


if __name__ == "__main__":
    main()
