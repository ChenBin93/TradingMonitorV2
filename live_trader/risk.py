#!/usr/bin/env python3
"""风控模块 — 仓位/杠杆/止损/频率限制

核心原则 (STRATEGY.md §3.3):
- 每笔仓位 ∝ 1/ATR: 高波动自动减仓
- 单笔风险 = 杠杆 × 5ATR × 仓位 = 常数 (ATR 自适应)
- 建议杠杆 BTC 3-5x, 山寨 2-3x
- 单笔最大亏损 5ATR; 连亏保护; 日最大亏损熔断
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("trader.risk")


@dataclass
class RiskConfig:
    equity: float = 100.0            # 账户权益 (USDT)
    leverage: float = 3.0            # 目标杠杆
    risk_per_trade_pct: float = 0.01  # 单笔风险占总权益比例 (预留, 默认按 5ATR 计算)
    max_daily_loss_pct: float = 0.05  # 日最大亏损熔断 5%
    max_consecutive_losses: int = 4   # 连亏 4 笔暂停
    max_open_positions: int = 1       # 同时持仓上限 (单仓位策略)
    min_equity: float = 50.0          # 权益下限 (低于则停止交易)
    cooldown_after_loss: float = 3600.0  # 止损后冷却 1 小时


class RiskManager:
    """风控裁决 — 纯逻辑, 由 executor/main 调用"""

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.consecutive_losses = 0
        self.daily_realized = 0.0      # 当日已实现盈亏 (USDT)
        self.last_loss_time = 0.0
        self.trades_today = 0
        self._day_key = time.strftime("%Y-%m-%d")

    def _roll_day(self):
        k = time.strftime("%Y-%m-%d")
        if k != self._day_key:
            self._day_key = k
            self.daily_realized = 0.0
            self.trades_today = 0

    # ── 仓位计算 (ATR 自适应) ────────────────────────────────
    def position_size(self, equity: float, price: float, atr: float,
                      stop_atr: float = 6.0) -> float:
        """返回合约数量 (USDT 本位: qty × price = 名义价值)

        单笔亏损预算 = equity × risk_per_trade_pct
        止损距离 = stop_atr × ATR
        名义价值 = 亏损预算 / (止损距离/price)
        数量 = 名义价值 / price
        """
        budget = equity * self.cfg.risk_per_trade_pct
        stop_dist = stop_atr * atr
        if stop_dist <= 0 or price <= 0:
            return 0.0
        notional = budget / (stop_dist / price)
        return notional / price

    # ── 交易许可 ─────────────────────────────────────────────
    def can_open(self, equity: float) -> tuple[bool, str]:
        """是否允许开新仓; 返回 (允许, 原因)"""
        self._roll_day()
        if equity < self.cfg.min_equity:
            return False, f"权益 {equity:.1f} < 下限 {self.cfg.min_equity:.1f}"
        if self.daily_realized <= -self.cfg.max_daily_loss_pct * self.cfg.equity:
            return False, f"日亏损熔断 {self.daily_realized:.2f} USDT"
        if self.consecutive_losses >= self.cfg.max_consecutive_losses:
            return False, f"连亏 {self.consecutive_losses} 笔暂停"
        if time.time() - self.last_loss_time < self.cfg.cooldown_after_loss:
            return False, "止损冷却中"
        return True, ""

    def on_trade_close(self, realized_pnl: float):
        """记录平仓结果 (用于连亏/日亏损统计)"""
        self._roll_day()
        self.trades_today += 1
        self.daily_realized += realized_pnl
        if realized_pnl < 0:
            self.consecutive_losses += 1
            self.last_loss_time = time.time()
        else:
            self.consecutive_losses = 0

    def status(self) -> dict:
        self._roll_day()
        return {
            "equity_floor": self.cfg.min_equity,
            "daily_realized": round(self.daily_realized, 4),
            "daily_loss_limit": round(self.cfg.max_daily_loss_pct * self.cfg.equity, 4),
            "consecutive_losses": self.consecutive_losses,
            "trades_today": self.trades_today,
            "cooldown_until": self.last_loss_time + self.cfg.cooldown_after_loss,
        }


# ── 多单元风控 (unified 框架用) ───────────────────────────────
class UnitRiskManager:
    """多策略×多品种统一风控 — 每 (strategy, symbol) 独立状态 + 全局熔断

    - per-key: 日亏/连亏/冷却 独立 (每单元 = 一个策略×品种)
    - 全局: 账户总日亏熔断 (所有单元合计), 总持仓数上限
    与旧 RiskManager 并存, 不动其字段 (main.py 老用法保持)。
    """

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self._units: dict[str, "_UnitState"] = {}
        self.global_daily = 0.0        # 账户日已实现盈亏
        self.global_open = 0           # 当前总持仓数
        self._day_key = time.strftime("%Y-%m-%d")
        self.max_open = cfg.max_open_positions

    def _roll_day(self):
        k = time.strftime("%Y-%m-%d")
        if k != self._day_key:
            self._day_key = k
            self.global_daily = 0.0
            for u in self._units.values():
                u.daily = 0.0
                u.losses_today = 0

    def _unit(self, key: str) -> "_UnitState":
        if key not in self._units:
            self._units[key] = _UnitState()
        return self._units[key]

    # ── 仓位 (ATR 自适应, 单笔风险预算按单元分配资金) ────────
    def position_size(self, key: str, equity: float, price: float, atr: float,
                      stop_atr: float = 6.0, alloc_pct: float = 0.1) -> float:
        """单笔亏损预算 = equity × alloc_pct × risk_per_trade_pct"""
        budget = equity * alloc_pct * self.cfg.risk_per_trade_pct
        stop_dist = stop_atr * atr
        if stop_dist <= 0 or price <= 0:
            return 0.0
        notional = budget / (stop_dist / price)
        return notional / price

    # ── 开仓许可 ─────────────────────────────────────────────
    def can_open(self, key: str, equity: float) -> tuple[bool, str]:
        self._roll_day()
        u = self._unit(key)
        if equity < self.cfg.min_equity:
            return False, f"权益 {equity:.1f} < 下限"
        if u.daily <= -self.cfg.max_daily_loss_pct * self.cfg.equity * 0.3:
            return False, f"单元日亏熔断 {u.daily:.2f}"
        if u.consecutive_losses >= max(2, self.cfg.max_consecutive_losses):
            return False, f"单元连亏 {u.consecutive_losses} 暂停"
        if time.time() - u.last_loss < self.cfg.cooldown_after_loss:
            return False, "单元冷却中"
        if self.global_daily <= -self.cfg.max_daily_loss_pct * self.cfg.equity:
            return False, f"账户日亏熔断 {self.global_daily:.2f}"
        if self.global_open >= self.max_open:
            return False, f"总持仓已达上限 {self.max_open}"
        return True, ""

    def on_open(self, key: str):
        self.global_open += 1

    def on_close(self, key: str, realized_pnl: float):
        self._roll_day()
        u = self._unit(key)
        u.daily += realized_pnl
        self.global_daily += realized_pnl
        self.global_open = max(0, self.global_open - 1)
        if realized_pnl < 0:
            u.consecutive_losses += 1
            u.last_loss = time.time()
        else:
            u.consecutive_losses = 0

    def status(self) -> dict:
        self._roll_day()
        return {
            "global_daily": round(self.global_daily, 4),
            "global_open": self.global_open,
            "max_open": self.max_open,
            "daily_limit": round(self.cfg.max_daily_loss_pct * self.cfg.equity, 4),
            "units": {k: {"daily": round(u.daily, 4),
                          "consecutive_losses": u.consecutive_losses,
                          "cooldown_until": u.last_loss + self.cfg.cooldown_after_loss}
                      for k, u in self._units.items()},
        }


class _UnitState:
    __slots__ = ("daily", "consecutive_losses", "last_loss", "losses_today")

    def __init__(self):
        self.daily = 0.0
        self.consecutive_losses = 0
        self.last_loss = 0.0
        self.losses_today = 0
