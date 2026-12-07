#!/usr/bin/env python3
"""交易状态管理 — 持仓/挂单/已平仓记录持久化

JSON 快照 + 日志双写; 重启恢复。
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("trader.state")


class TraderState:
    """持久化交易状态 (single-symbol 单仓位)"""

    def __init__(self, state_dir: str):
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.path = os.path.join(state_dir, "trader_state.json")
        self.position: Optional[dict] = None     # 当前持仓 (来自 broker 同步)
        self.pending_order: Optional[dict] = None  # 当前挂单
        self.closed_trades: list[dict] = []
        self.stats = {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                d = json.load(f)
            self.position = d.get("position")
            self.pending_order = d.get("pending_order")
            self.closed_trades = d.get("closed_trades", [])
            self.stats = d.get("stats", self.stats)
            log.info("状态恢复: %d 笔历史, 当前持仓=%s 挂单=%s",
                     len(self.closed_trades),
                     "有" if self.position else "无",
                     "有" if self.pending_order else "无")
        except Exception as e:
            log.warning("状态加载失败: %s", e)

    def save(self):
        with open(self.path, "w") as f:
            json.dump({
                "position": self.position,
                "pending_order": self.pending_order,
                "closed_trades": self.closed_trades[-500:],  # 保留最近 500 笔
                "stats": self.stats,
                "updated": time.time(),
            }, f, indent=2, ensure_ascii=False)

    # ── 持仓 ─────────────────────────────────────────────────
    def set_position(self, pos: dict):
        self.position = pos
        self.save()

    def clear_position(self):
        self.position = None
        self.save()

    def set_pending(self, order: Optional[dict]):
        self.pending_order = order
        self.save()

    # ── 已平仓记录 ───────────────────────────────────────────
    def record_close(self, trade: dict):
        """trade: {symbol, side, entry_price, exit_price, qty, pnl, fee, reason, ts}"""
        self.closed_trades.append(trade)
        self.stats["trades"] += 1
        pnl = trade.get("pnl", 0.0)
        self.stats["net_pnl"] = round(self.stats["net_pnl"] + pnl, 6)
        if pnl > 0:
            self.stats["wins"] += 1
        else:
            self.stats["losses"] += 1
        self.save()

    def summary(self) -> dict:
        return {
            **self.stats,
            "open_position": bool(self.position),
            "pending_order": bool(self.pending_order),
        }
