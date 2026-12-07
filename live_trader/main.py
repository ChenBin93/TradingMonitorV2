#!/usr/bin/env python3
"""live_trader 主循环 — 顺趋势均值回归策略实盘执行

流程 (每 5m 对齐收盘):
  1. 拉取最新已收盘 bar 序列 (paper: 注入; okx: REST 轮询)
  2. 若有挂单 → 成交判定 (bar high/low 覆盖挂单价)
  3. 若有持仓 → 出场判定 (止损/回归/超时) → 平仓
  4. 无持仓且风控允许 → 入场信号判定 → 挂限价单
  5. 状态持久化 + 监控上报

模式:
  paper   — PaperBroker 模拟 (默认, 无密钥)
  okx     — 真实/测试网 ccxt (需 secrets.yaml)

用法:
  python3 live_trader/main.py --mode paper --config live_trader/config.yaml
"""
import argparse
import logging
import os
import sys
import time

# 仓库根入 path (live_trader 用相对包引用)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml

from live_trader.signals import Strategy
from live_trader.risk import RiskConfig, RiskManager
from live_trader.executor import PaperBroker, OkxBroker
from live_trader.state import TraderState
from live_trader.monitor import Monitor
from live_trader.data_feed import ReplayFeed, OkxFeed

log = logging.getLogger("trader.main")


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler()],
    )


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_secrets(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


class Trader:
    """交易编排 — 信号 → 风控 → 执行 → 状态"""

    def __init__(self, cfg: dict, secrets: dict, mode: str = "paper",
                 feed: str = "", speed: float = 1.0, start: str = ""):
        self.cfg = cfg
        self.mode = mode
        strat_cfg = cfg["strategy"]
        self.strategy = Strategy(strat_cfg)
        self.risk = RiskManager(RiskConfig(**cfg["risk"]))
        self.state_dir = cfg.get("state_dir", "live_trader/state")
        self.state = TraderState(self.state_dir)

        symbol = cfg["symbol"]
        self.symbol = symbol["name"]
        self.tf = symbol.get("timeframe", "5m")
        self.bb = symbol.get("bb", 2.0)  # 挂单价 = sma - dir×bb×sigma
        # 历史行情缓存 (用于指标计算)
        self.history: dict = {}  # symbol -> DataFrame

        if mode == "paper":
            self.broker = PaperBroker(cfg.get("paper", {}), self.state_dir)
            log.info("模式: PAPER (模拟撮合)")
            if feed == "replay":
                self.feed = ReplayFeed(self.symbol, self.tf, speed=speed, start=start)
            elif feed == "okx":
                self.feed = OkxFeed(self.symbol, self.tf)
            else:
                self.feed = None
        else:
            if not secrets.get("okx"):
                raise SystemExit("okx 密钥缺失 (live_trader/secrets.yaml)")
            self.broker = OkxBroker(cfg, secrets)
            self.feed = None
            log.info("模式: OKX 实盘 (sandbox=%s)", cfg.get("okx", {}).get("sandbox", False))

        self.monitor = Monitor(cfg.get("health", {}).get("port", 8090), self.status)
        self.market: dict = {}  # 最新已收盘 bar

    # ── 行情获取 ─────────────────────────────────────────────
    def fetch_candles(self) -> dict:
        """返回最新已收盘 bar (dict) + 更新 history 缓存"""
        if self.feed is not None:
            if isinstance(self.feed, OkxFeed):
                bar = self.feed.refresh()
                self.history[self.symbol] = self.feed.history
                return bar
            bar = self.feed.next_bar()
            if bar is None:
                raise StopIteration("回放结束")
            self.history[self.symbol] = self.feed.history
            return bar
        if self.mode == "okx":
            df = self.broker.get_candles(self.symbol, self.tf, 300)
            self.history[self.symbol] = df
            return df.iloc[-1].to_dict()
        raise NotImplementedError("paper 模式需要 --feed (replay/okx)")

    # ── 核心 step (每根已收盘 bar 调用) ───────────────────────
    def on_bar(self, bar: dict, history: object):
        """处理一根新收盘 bar

        bar: {open, high, low, close, volume}
        history: DataFrame (含该 bar, 用于指标)
        口径 (与回测一致): 信号 bar 收盘确认 + K线覆盖挂单价 → 成交;
        出场 = 止损/回归线被 K线穿越。增量计算 (last_row) 保证逐 bar 速度。
        """
        sym = self.symbol
        row = self.strategy.last_row(history)
        if row is None:
            return
        # 0. okx 模式: 检查未成交挂单状态 (成交则同步持仓; 超时则撤销)
        if self.mode == "okx":
            self._sync_pending_order()

        # 1. 持仓: 先给出场判定 (止损/回归/超时)
        pos = self.broker.get_position(sym)
        if pos:
            # 合并策略状态 (stop_price/bars_held 由本地持久化, 交易所查询没有)
            spos = self.state.position or {}
            pos["stop_price"] = spos.get("stop_price") or pos.get("stop_price")
            pos["bars_held"] = spos.get("bars_held", 0) + 1
            dec = self.strategy.check_exit_row(row, pos)
            if dec.action != "none":
                self._close_position(pos, dec.price, f"{dec.action}:{dec.reason}")
                return

        # 2. 入场 (无持仓且风控允许) — 信号 bar 收盘 + K线覆盖 → 直接成交
        if not self.broker.get_position(sym):
            self._try_open(row)

    def _sync_pending_order(self):
        """okx 模式: 检查本地记录的挂单是否已成交/需撤销"""
        pend = self.state.pending_order
        if not pend:
            return
        try:
            order = self.broker.ex.fetch_order(pend["id"], self.symbol)
        except Exception as e:
            log.warning("[okx] 订单查询失败 %s: %s", pend["id"], e)
            return
        status = order.get("status")
        filled = float(order.get("filled", 0) or 0)
        # 挂单超时: 超过 60 根 (5m=5h) 未成交 → 撤销
        if status not in ("closed", "filled", "canceled", "rejected"):
            age = time.time() - pend.get("ts", time.time())
            if age > self.strategy.timeout_bars * 5 * 60:
                self.broker.cancel(self.symbol, pend["id"])
                self.state.set_pending(None)
                self.state.clear_position()
                log.info("[okx] 挂单超时撤销: %s", pend["id"])
                return
        if status in ("closed", "filled") or filled > 0:
            # 已成交 → 更新本地持仓状态
            pos = self.broker.get_position(self.symbol)
            if pos:
                pos["stop_price"] = pend.get("stop_price")
                pos["bars_held"] = 0
                self.state.set_position(pos)
                log.info("[okx] 挂单成交: %s %s @ %s", self.symbol, pend.get("side"), order.get("price"))
            self.state.set_pending(None)
        elif status in ("canceled", "rejected"):
            self.state.set_pending(None)
            self.state.clear_position()

    def _try_open(self, row: dict):
        entry = self.strategy.check_entry_row(row)
        if not entry:
            return
        equity = self.broker.get_equity()
        ok, reason = self.risk.can_open(equity)
        if not ok:
            log.info("风控拦截开仓: %s (信号 %s %s @ %.2f)",
                     reason, entry.side, self.symbol, entry.entry_price)
            return
        # 仓位: ATR 自适应
        qty = self.risk.position_size(equity, entry.entry_price, entry.atr,
                                      self.cfg["strategy"]["atr_stop"])
        if qty <= 0:
            return
        side = "buy" if entry.side == "long" else "sell"
        meta = {"side": entry.side, "dev": entry.dev,
                "stop_price": entry.stop_price, "entry_atr": entry.atr,
                "bars_held": 0}
        if self.mode == "okx":
            # 限价挂单 → 记录 pending, 等 _sync_pending_order 确认成交
            pos = self.broker.open_position(self.symbol, side, entry.entry_price, qty, meta)
            pend = {"id": pos.get("okx_order_id"), "symbol": self.symbol,
                    "side": side, "price": entry.entry_price, "qty": qty,
                    "ts": time.time(), "stop_price": entry.stop_price}
            self.state.set_pending(pend)
            self.state.set_position({**pos, **meta})
            log.info("入场挂单: %s %s @ %.2f qty=%.4f stop=%.2f (dev=%.2f) 待成交",
                     self.symbol, entry.side, entry.entry_price, qty,
                     entry.stop_price, entry.dev)
        else:
            # paper: 信号 bar 覆盖挂单价 → 直接成交
            pos = self.broker.open_position(self.symbol, side, entry.entry_price, qty, meta)
            self.state.set_position(pos)
            log.info("入场成交: %s %s @ %.2f qty=%.4f stop=%.2f (dev=%.2f)",
                     self.symbol, entry.side, entry.entry_price, qty,
                     entry.stop_price, entry.dev)

    def _close_position(self, pos: dict, price: float, reason: str):
        rec = self.broker.close_position(self.symbol, price, reason)
        if rec:
            # okx 模式: rec 缺 pnl, 用 pos 的 entry_price 与真实成交价近似计算
            if self.mode == "okx" and "pnl" not in rec:
                entry_px = pos.get("entry_price") or 0
                exit_px = rec.get("exit_price") or price
                side = 1 if pos.get("side") == "long" else -1
                rec["pnl"] = side * (exit_px - entry_px) * pos.get("qty", 0)
            self.risk.on_trade_close(rec.get("pnl", 0.0))
            self.state.record_close(rec)
            self.state.clear_position()
            log.info("平仓完成: %s %s pnl=%.4f (%s)",
                     self.symbol, rec.get("side"), rec.get("pnl", 0.0), reason)

    # ── 状态/监控 ────────────────────────────────────────────
    def status(self) -> dict:
        pos = self.broker.get_position(self.symbol) if hasattr(self.broker, "get_position") else None
        pend = self.broker.get_pending(self.symbol) if hasattr(self.broker, "get_pending") else None
        return {
            "mode": self.mode,
            "symbol": self.symbol,
            "equity": round(self.broker.get_equity(), 4),
            "position": pos,
            "pending": pend,
            "risk": self.risk.status(),
            "stats": self.state.summary(),
            "last_bar": self.market,
        }

    # ── 主循环 ───────────────────────────────────────────────
    def run(self, duration_sec: float = 0):
        """主循环: 每 tf 对齐收盘轮询; duration_sec=0 无限运行

        replay feed: 按 speed 加速, 回放完自动退出
        """
        self.monitor.start()
        log.info("启动: %s %s mode=%s", self.symbol, self.tf, self.mode)
        tf_min = int(self.tf.rstrip("m")) if self.tf.endswith("m") else 60
        period = tf_min * 60
        start = time.time()
        feed = getattr(self, "feed", None)
        replay = feed is not None and feed.__class__.__name__ == "ReplayFeed"
        if replay:
            speed = feed.speed
            period = period / speed  # 加速
        while True:
            if duration_sec and time.time() - start > duration_sec:
                log.info("运行时长到, 退出")
                break
            try:
                bar = self.fetch_candles()
                self.market = bar
                hist = self.history.get(self.symbol)
                if hist is not None and len(hist) > 0:
                    self.on_bar(bar, hist)
            except StopIteration:
                log.info("回放结束")
                break
            except NotImplementedError as e:
                log.error("%s; paper 模式需要 --feed (replay/okx)", e)
                break
            except Exception as e:
                log.exception("主循环异常: %s", e)
            if replay:
                # 回放模式: 不等待 (全力回放, 由 duration 控制时长)
                time.sleep(0.0)
                continue
            # 对齐到下一根 tf
            now = time.time()
            next_bar = (int(now // period) + 1) * period
            time.sleep(max(0.5, next_bar - now))
        self.monitor.stop()
        log.info("已退出" + (f", 回放 %d 根" % (feed.pos if replay else 0)))


def main():
    ap = argparse.ArgumentParser(description="live_trader 顺趋势均值回归实盘")
    ap.add_argument("--mode", choices=["paper", "okx"], default="paper")
    ap.add_argument("--config", default="live_trader/config.yaml")
    ap.add_argument("--secrets", default="live_trader/secrets.yaml")
    ap.add_argument("--duration", type=float, default=0, help="运行秒数 (0=无限)")
    ap.add_argument("--feed", default="", choices=["", "replay", "okx"],
                    help="paper 模式行情源: replay(历史回放)/okx(公开行情)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay 加速倍率")
    ap.add_argument("--start", default="", help="replay 起始时间 (YYYY-MM-DD)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    setup_logging(args.log_level)
    cfg = load_yaml(args.config)
    secrets = load_secrets(args.secrets)
    trader = Trader(cfg, secrets, mode=args.mode, feed=args.feed,
                    speed=args.speed, start=args.start)
    trader.run(args.duration)


if __name__ == "__main__":
    main()
