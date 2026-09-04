#!/usr/bin/env python3
"""交易记录 + 信号↔执行误差核对 (recorder)

多策略多品种的统一落盘:
- 每笔"开仓"记一条 open 记录; 每笔"平仓"补全并落 JSONL (闭环一行)。
- 核心字段: 信号价 signal_px vs 实际成交价 fill_px → slip_bp;
  order_id (okx) / latency; 供 demo 校准核对信号→下单→成交误差。

记录文件: {state_dir}/trades.jsonl (每行一个完整闭环 trade)
汇总:      summarize() 输出近 N 笔误差统计 (日志 + /status)
"""
import json
import logging
import os
import time
from collections import defaultdict
from typing import Optional

import pandas as pd

log = logging.getLogger("trader.recorder")


def _bp(actual: float, sig: float) -> Optional[float]:
    """滑点 bp: (实际-信号)/信号×1e4; 信号或实际非法时 None"""
    if not sig or not actual:
        return None
    return round((actual - sig) / sig * 1e4, 3)


def _iso(ts) -> str:
    if ts is None:
        return ""
    if isinstance(ts, pd.Timestamp):
        return ts.isoformat()
    return str(ts)


class TradeRecorder:
    """按 (strategy, symbol) 记录 open/close, 闭环落盘 JSONL"""

    def __init__(self, state_dir: str, fee_rate: float = 0.0):
        self.state_dir = state_dir
        self.fee_rate = fee_rate
        os.makedirs(state_dir, exist_ok=True)
        self.path = os.path.join(state_dir, "trades.jsonl")
        self._fh = open(self.path, "a")
        self._open: dict = {}          # (strat, sym) -> open record
        self.closed: list[dict] = []   # 本进程已闭环 (内存)
        self._day = time.strftime("%Y-%m-%d")
        self._daily: dict = defaultdict(list)  # 按日缓存 closed 供汇总

    # ── 开仓记录 ─────────────────────────────────────────────
    def record_open(self, strategy: str, symbol: str, bar_ts, sig_px: float,
                    fill_px: float, qty: float, side: str, order_id: str = "",
                    latency_ms: Optional[float] = None,
                    extra: Optional[dict] = None):
        key = (strategy, symbol)
        self._open[key] = {
            "strategy": strategy, "symbol": symbol,
            "side": side, "qty": qty,
            "entry_ts": _iso(bar_ts),
            "signal_entry_px": round(sig_px, 4),
            "actual_entry_px": round(fill_px, 4),
            "entry_slip_bp": _bp(fill_px, sig_px),
            "open_order_id": str(order_id or ""),
            "entry_latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            **(extra or {}),
        }

    # ── 平仓 → 闭环落盘 ──────────────────────────────────────
    def record_close(self, strategy: str, symbol: str, bar_ts, sig_px: float,
                     fill_px: float, reason: str = "", order_id: str = "",
                     net_pnl_bp: Optional[float] = None,
                     fee_bp: Optional[float] = None,
                     extra: Optional[dict] = None) -> Optional[dict]:
        key = (strategy, symbol)
        op = self._open.pop(key, None)
        if op is None:
            log.warning("[recorder] close 无对应 open: %s %s", strategy, symbol)
            return None
        trade = {
            **op,
            "exit_ts": _iso(bar_ts),
            "signal_exit_px": round(sig_px, 4),
            "actual_exit_px": round(fill_px, 4),
            "exit_slip_bp": _bp(fill_px, sig_px),
            "exit_reason": reason,
            "close_order_id": str(order_id or ""),
            "net_pnl_bp": round(net_pnl_bp, 3) if net_pnl_bp is not None else None,
            "fee_bp": round(fee_bp, 3) if fee_bp is not None else None,
            "_ts": time.time(),
            **(extra or {}),
        }
        self._write(trade)
        self.closed.append(trade)
        d = time.strftime("%Y-%m-%d")
        self._daily[d].append(trade)
        return trade

    def open_exists(self, strategy: str, symbol: str) -> bool:
        return (strategy, symbol) in self._open

    def pending_open(self, strategy: str, symbol: str) -> Optional[dict]:
        return self._open.get((strategy, symbol))

    def _write(self, trade: dict):
        self._fh.write(json.dumps(trade, default=str, ensure_ascii=False) + "\n")
        self._fh.flush()

    # ── 汇总 ─────────────────────────────────────────────────
    @staticmethod
    def _stat(vals: list) -> dict:
        if not vals:
            return {"n": 0}
        import numpy as np
        a = np.array(vals)
        return {"n": int(len(a)), "mean": round(float(a.mean()), 3),
                "std": round(float(a.std()), 3),
                "min": round(float(a.min()), 3),
                "max": round(float(a.max()), 3)}

    def summarize(self, hours: float = 24) -> dict:
        """近 hours 小时误差汇总, 按 (strategy, symbol) 分组"""
        cutoff = time.time() - hours * 3600
        rows = [t for t in self.closed if t.get("_ts", 0) >= cutoff]
        out = {}
        for t in rows:
            key = f'{t["strategy"]}/{t["symbol"]}'
            g = out.setdefault(key, defaultdict(list))
            if t.get("entry_slip_bp") is not None:
                g["entry_slip"].append(t["entry_slip_bp"])
            if t.get("exit_slip_bp") is not None:
                g["exit_slip"].append(t["exit_slip_bp"])
            if t.get("net_pnl_bp") is not None:
                g["pnl_bp"].append(t["net_pnl_bp"])
            if t.get("entry_latency_ms") is not None:
                g["latency"].append(t["entry_latency_ms"])
        return {k: {kk: self._stat(vv) for kk, vv in v.items()}
                for k, v in out.items()}

    def report(self, hours: float = 24) -> str:
        s = self.summarize(hours)
        if not s:
            return "[误差报告] 近无已平仓交易"
        n_closed = sum(v.get("pnl_bp", {}).get("n", 0) for v in s.values())
        lines = [f"[误差报告] 近{hours:g}h 平仓 {n_closed} 笔"]
        for k, g in s.items():
            es = g.get("entry_slip", {}); xs = g.get("exit_slip", {})
            pn = g.get("pnl_bp", {}); la = g.get("latency", {})
            lines.append(
                f"  {k}: 入场滑点 {TradeRecorder._fmt(es)} | "
                f"出场滑点 {TradeRecorder._fmt(xs)} | "
                f"净pnl(bp) {TradeRecorder._fmt(pn)} | "
                f"延迟 {TradeRecorder._fmt(la)}")
        return "\n".join(lines)

    @staticmethod
    def _fmt(st: dict) -> str:
        if not st.get("n"):
            return "-"
        return (f"n={st['n']} mean={st['mean']:+.2f} "
                f"[{st['min']:+.1f}~{st['max']:+.1f}]")

    def flush(self):
        self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
