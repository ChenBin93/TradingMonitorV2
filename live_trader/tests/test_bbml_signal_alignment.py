#!/usr/bin/env python3
"""对齐验证: live_trader/bbml_signal.py 自包含实现 vs 策略包 v1.0 run()

同一历史 5M, 分别跑:
  A) bb_ml_reversion/V1/strategy_bb_ml.py BBMLReversion.run() (参考实现)
  B) live_trader/bbml_signal.py BBMLSignal 逐 bar on_bar (实盘自包含)
比较两者交易 (entry_time/side/exit 应逐笔一致)。

运行: python3 live_trader/tests/test_bbml_signal_alignment.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

ATR_COST_REF = 4.0  # 与策略包 ATR_COST 同值 (成本常数)

# A) 参考: 策略包 run() (测试仅作对照, 生产代码不依赖)
from bb_ml_reversion.V1.strategy_bb_ml import BBMLReversion
# B) 实盘自包含
from live_trader.bbml_signal import BBMLSignal


def load_5m(n=1000):
    import sqlite3
    conn = sqlite3.connect(os.path.join(ROOT, "data", "backtest.db"))
    df = pd.read_sql_query(
        "SELECT timestamp, open, high, low, close, volume FROM candles "
        "WHERE symbol='BTC/USDT:USDT' AND timeframe='5m' "
        "ORDER BY timestamp DESC LIMIT ?", conn, params=[n])
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


def main():
    df = load_5m(n=1000)
    print(f"数据: {len(df)} 根 5M  {df.index[0]} ~ {df.index[-1]}")

    # A) 参考 run()
    with open(os.path.join(ROOT, "bb_ml_reversion", "V1", "models_btc.json")) as f:
        import json
        m = json.load(f)
    em = {int(k): (np.array(v["coef"]), float(v["threshold"]))
          for k, v in m["entry_models"].items()}
    xm = np.array(m["exit_model"]["coef"])
    ref = BBMLReversion().run(df, entry_models=em, exit_model=xm)
    ref_by_entry = {(r.entry_time, int(r.side)) for r in ref.itertuples()}
    print(f"A) 策略包 run(): {len(ref)} 笔")

    # B) 自包含逐 bar
    sig = BBMLSignal(em, xm)
    trades = []
    open_ = None
    for ts, r in df.iterrows():
        act = sig.on_bar({"ts": ts, "open": r.open, "high": r.high,
                          "low": r.low, "close": r.close, "volume": r.volume})
        if act["action"] == "open":
            open_ = {"ts": ts, "side": act["side"], "price": act["price"],
                     "seg": act.get("seg_start")}
        elif act["action"] == "close" and open_ is not None:
            trades.append({**open_, "exit_ts": act["bar_ts"],
                           "exit_price": act["price"], "reason": act["reason"]})
            open_ = None
    got = {(t["ts"], 1 if t["side"] == "long" else -1) for t in trades}
    print(f"B) 自包含: {len(trades)} 笔")

    only_ref = ref_by_entry - got
    only_got = got - ref_by_entry
    print(f"\n对齐: 一致 {len(ref_by_entry & got)}  run独有 {len(only_ref)}  "
          f"signal独有 {len(only_got)}")
    for x in sorted(only_ref)[:8]:
        print("  run-only:", x, "->", ref[ref.entry_time == x[0]].iloc[0].to_dict()
              if len(ref[ref.entry_time == x[0]]) else "")
    for x in sorted(only_got)[:8]:
        print("  sig-only:", x)
    if only_ref or only_got:
        print("\n[FAIL] 未对齐")
        sys.exit(1)
    print("\n[PASS] 入场完全一致")

    # 出场对比 (净收益, 扣 4bp 成本)
    ref_by_t = {r.entry_time: r for r in ref.itertuples()}
    diffs = []
    for t in trades:
        r = ref_by_t.get(t["ts"])
        if r is None:
            continue
        sgn = 1 if t["side"] == "long" else -1
        got_bp = np.log(t["exit_price"] / t["price"]) * 1e4 * sgn
        ref_bp = r.net_bp + ATR_COST_REF  # net_bp 已含成本
        diffs.append(got_bp - ref_bp)
    if diffs:
        print(f"出场价差 (扣成本后, got-ref): mean={np.mean(diffs):+.3f} "
              f"max|.|={np.max(np.abs(diffs)):.3f} bp")
        if np.max(np.abs(diffs)) > 1.0:
            print("[FAIL] 出场价差 >1bp")
            sys.exit(1)
        print("[PASS] 出场价差 <1bp")


if __name__ == "__main__":
    main()
