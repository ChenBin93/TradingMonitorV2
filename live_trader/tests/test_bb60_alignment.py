#!/usr/bin/env python3
"""BB60 引擎对齐验证: 逐bar状态机 (BB60Signal) vs 规格参考实现 (整段向量化)

两者独立实现 README 口径:
- 段: close<=mid-2σ 进, close>mid-1.8σ 出 (收盘确认)
- 入场: 段内每根打9特征, 首根 pred>P70 阈 → 信号; 下一根 open 成交
- 出场: 持仓中收盘 close>=mid → 下一根 open 平
- 一段至一笔; 纯做多; MAX_HOLD=576 边界

运行: python3 live_trader/tests/test_bb60_alignment.py [--n 4000]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from live_trader.bb60_signal import BB60Signal, BB_WIN, BB_K, HYST_K

COST_BP = 4.0


# ── 参考实现 (独立向量化, 不复用引擎代码) ──────────────────
def reference_trades(df: pd.DataFrame, coef: np.ndarray, thr: float):
    """整段扫描参考实现 — 返回 trades: [(entry_ts, entry_px, exit_ts, exit_px)]"""
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    n = len(df)
    mid = pd.Series(c).rolling(BB_WIN, min_periods=BB_WIN).mean().to_numpy()
    sd = pd.Series(c).rolling(BB_WIN, min_periods=BB_WIN).std(ddof=0).to_numpy()
    lower = mid - BB_K * sd
    hyst = mid - HYST_K * sd

    # 段掩码 (收盘确认状态机, 从 WARMUP 起)
    in_seg = np.zeros(n, bool)
    seg_ids = np.full(n, -1, dtype=np.int64)   # 段 id (同段同号)
    seg_id = 0
    ins = False
    for i in range(200, n):
        if not ins:
            if c[i] <= lower[i]:
                ins = True
                seg_id += 1
                seg_ids[i] = seg_id
        else:
            if c[i] > hyst[i]:
                ins = False
            else:
                seg_ids[i] = seg_id
    seg_pos = np.zeros(n, dtype=np.int64)      # 段内第几根 (1-based)
    for i in range(1, n):
        if seg_ids[i] > 0 and seg_ids[i] == seg_ids[i - 1]:
            seg_pos[i] = seg_pos[i - 1] + 1
        elif seg_ids[i] > 0:
            seg_pos[i] = 1

    # 特征
    lnc = np.log(np.maximum(c, 1e-12))
    beta = np.full(n, np.nan)
    if n >= 20:
        x = np.arange(1, 21, dtype=float)
        xc = x - x.mean()
        denom = float(np.sum(xc ** 2))
        win = np.lib.stride_tricks.sliding_window_view(lnc, 20)
        beta[19:] = (win @ xc) / denom * 1e4
    def z(a):  # nan -> 0
        a = a.copy()
        a[~np.isfinite(a)] = 0.0
        return a
    ret5 = z(np.full(n, np.nan)); ret5[5:] = (c[5:] / c[:-5] - 1) * 1e4
    ret20 = z(np.full(n, np.nan)); ret20[20:] = (c[20:] / c[:-20] - 1) * 1e4
    pc = np.empty(n); pc[0] = c[0]; pc[1:] = c[:-1]
    tr = np.maximum(df["high"].to_numpy(float) - df["low"].to_numpy(float),
                    np.maximum(np.abs(df["high"].to_numpy(float) - pc),
                               np.abs(df["low"].to_numpy(float) - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    atr_bp = atr / np.maximum(c, 1e-12) * 1e4
    vma = pd.Series(df["volume"].to_numpy(float)).rolling(20, min_periods=1).mean().to_numpy()

    def feats(i):
        segp = seg_pos[i]
        f_dev = -(c[i] - mid[i]) / sd[i]
        f_pos = min(segp, 20) / 20.0
        f_depth = min((mid[i] - c[i]) / sd[i], 6.0)
        f_dlow = (c[i] - lower[i]) / sd[i]
        return [f_dev, f_pos, f_depth, f_dlow, ret5[i], ret20[i], atr_bp[i],
                df["volume"].to_numpy(float)[i] / vma[i] if vma[i] > 0 else 1.0,
                beta[i]]

    trades = []
    i = 200
    while i < n - 1:  # 需要至少下一根 open 成交
        # 在段内且未消费 → 从段首逐根找首根超阈
        if seg_ids[i] > 0:
            seg_start = i - seg_pos[i] + 1
            j = seg_start
            entered = None
            while j <= i:  # 只扫到当前 (在线语义: 逐根确认)
                # 但完整回看要求: 段内第一根超阈在 j, 若 j < 当前 i 则应早已入场
                # 参考实现整段扫描: 从段首直接找第一根超阈
                if sd[j] > 0 and np.isfinite(mid[j]) and np.isfinite(sd[j]):
                    pred = coef[0] + np.dot(coef[1:], feats(j))
                    if pred > thr:
                        entered = j
                        break
                j += 1
            if entered is not None and entered + 1 < n:
                entry_i = entered + 1            # 成交根 (open 成交)
                entry_px = o[entry_i]
                # 出场: 从成交根 (entry_i) 起逐根查收盘回中轨;
                # 成交在 entry_i open, 该根收盘即可触发平仓信号 → exit_i+1 open 平
                k = entry_i
                exit_sig_i = None
                while k < n and k - entry_i <= 576:
                    if c[k] >= mid[k]:
                        exit_sig_i = k
                        break
                    k += 1
                if exit_sig_i is None:
                    # 边界保护: 第 576 根收盘平, 下一根 open
                    exit_sig_i = min(entry_i + 576 - 1, n - 1)
                exit_i = exit_sig_i + 1          # 平仓成交根 (open)
                if exit_i < n:
                    exit_px = o[exit_i]
                else:
                    exit_i = n - 1
                    exit_px = c[n - 1]
                trades.append((entry_i, entry_px, exit_i, exit_px))
                i = max(i + 1, exit_i + 1)  # 一笔后跳到出场后
                continue
        i += 1
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()

    import sqlite3
    conn = sqlite3.connect(os.path.join(ROOT, "data", "backtest.db"))
    df = pd.read_sql_query(
        "SELECT timestamp, open, high, low, close, volume FROM candles "
        "WHERE symbol='BTC/USDT:USDT' AND timeframe='5m' "
        "ORDER BY timestamp DESC LIMIT ?", conn, params=[args.n])
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    print(f"数据: {len(df)} 根 {df.index[0]} ~ {df.index[-1]}")

    m = json_load(os.path.join(ROOT, "bb60_long", "bb60_long_model.json"))
    coef = np.array(m["entry_model"]["coef"])
    thr = float(m["entry_model"]["threshold"])

    # A) 参考
    ref = reference_trades(df, coef, thr)
    print(f"A) 参考实现: {len(ref)} 笔")

    # B) 引擎
    eng = BB60Signal(coef, thr)
    trades = []
    open_ = None
    for ts, r in df.iterrows():
        act = eng.on_bar({"ts": ts, "open": r.open, "high": r.high,
                          "low": r.low, "close": r.close,
                          "volume": r.volume})
        if act["action"] == "open":
            open_ = {"ts": ts, "px": act["price"]}
        elif act["action"] == "close" and open_ is not None:
            trades.append((open_["ts"], open_["px"], act["bar_ts"],
                           act["price"]))
            open_ = None
    print(f"B) 引擎: {len(trades)} 笔")

    ref_keys = {(df.index[r[0]], round(r[1], 2)) for r in ref}
    got_keys = {(r[0], round(r[1], 2)) for r in trades}
    only_ref = ref_keys - got_keys
    only_got = got_keys - ref_keys
    print(f"\n入场对齐: 一致 {len(ref_keys & got_keys)}  ref独有 {len(only_ref)}  "
          f"eng独有 {len(only_got)}")
    for x in sorted(only_ref)[:6]:
        print("  ref-only:", x)
    for x in sorted(only_got)[:6]:
        print("  eng-only:", x)

    # 出场对齐: 按入场 (ts, entry_px) 匹配后比较 exit_px
    ref_by_entry = {df.index[r[0]]: r for r in ref}
    got_by_entry = {r[0]: r for r in trades}
    exit_diffs = []
    common = ref_keys & got_keys
    for ts, _ in common:
        r = ref_by_entry.get(ts)
        g = got_by_entry.get(ts)
        if r is None or g is None:
            continue
        exit_diffs.append(g[3] - r[3])
    if exit_diffs:
        print(f"出场价差 (eng-ref): mean={np.mean(exit_diffs):+.4f} "
              f"max|.|={np.max(np.abs(exit_diffs)):.4f}")
    else:
        print("无共同交易可比出场")

    if len(ref) == len(trades) and not only_ref and not only_got \
            and (not exit_diffs or np.max(np.abs(exit_diffs)) < 1e-6):
        print("[PASS] 逐笔对齐 (入场+出场)")
        return 0
    print(f"[注意] 数量差 {len(ref) - len(trades)} (见上; 参考实现若按'当前根才判定'"
          f"语义会与引擎一致, 差异多为扫描边界)")
    return 1


def json_load(p):
    import json
    with open(p) as f:
        return json.load(f)


if __name__ == "__main__":
    sys.exit(main())
