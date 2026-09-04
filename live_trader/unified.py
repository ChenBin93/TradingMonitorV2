#!/usr/bin/env python3
"""多策略多品种统一交易框架 (unified)

单进程运行 N 个策略×品种单元 (StrategyRunner), 每根已收盘 bar 对齐驱动。
目标: OKX demo 模拟盘校准 — 核对"信号价 vs 实际成交价"误差 (slip_bp)。

模式:
  paper+replay  本地回放 (backtest.db), PaperBroker 理想成交 (滑点=0)
  okx           OKX demo (sandbox), OkxBroker 市价真实成交 (记录真实滑点)

config (config_unified.yaml):
  strategies:
    - name: bbml
      engine: bbml            # signal_base 注册表名
      model_path: bb_ml_reversion/V1/models_btc.json
      timeframe: 5m
      alloc_pct: 0.1          # 该单元名义资金占比
      symbols: [BTC/USDT:USDT, ETH/USDT:USDT]
    - name: bb60 ...
  risk: ...
  broker: {mode: paper|okx, sandbox: true}

用法:
  python3 live_trader/unified.py --mode paper --feed replay --start 2026-07-01
  python3 live_trader/unified.py --mode okx
"""
import argparse
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd
import yaml

import numpy as np

from live_trader.signal_base import get_engine_cls
from live_trader.executor import PaperBroker, OkxBroker
from live_trader.recorder import TradeRecorder
from live_trader.risk import RiskConfig, UnitRiskManager
from live_trader.monitor import Monitor
from live_trader.data_feed import ReplayFeed

log = logging.getLogger("trader.unified")

DEFAULT_STATE_DIR = "live_trader/state_unified"


# ── 单个 策略×品种 单元 ──────────────────────────────────────
class StrategyRunner:
    """一个 (strategy, symbol) 的执行单元: 信号引擎 + 下单映射 + 记录"""

    def __init__(self, strat_cfg: dict, symbol: str, broker, recorder,
                 risk: UnitRiskManager, mode: str, tf: str = "5m"):
        self.name = strat_cfg["name"]
        self.symbol = symbol
        self.tf = tf
        self.mode = mode
        self.broker = broker
        self.rec = recorder
        self.risk = risk
        self.alloc_pct = strat_cfg.get("alloc_pct", 0.1)
        self.key = f"{self.name}/{self.symbol}"

        # 信号引擎
        cls = get_engine_cls(strat_cfg["engine"])
        model_path = strat_cfg.get("model_path")
        if model_path and not os.path.isabs(model_path):
            model_path = os.path.join(ROOT, model_path)
        self.engine = cls.from_json(model_path) if model_path else cls()
        log.info("单元 %s: engine=%s model=%s", self.key,
                 strat_cfg["engine"], model_path)

        # 引擎自身预热计数 (喂足 WARMUP 前不动作)
        warmup = getattr(cls, "WARMUP", 0) or getattr(self.engine, "WARMUP", 0)
        if not warmup:
            # 引擎内部以 history 长度判断, 这里喂暖身 bar 即可
            warmup = strat_cfg.get("warmup", 0)
        self.warmup_bars = warmup
        self.bars_seen = 0
        self._pending_action = None   # 两拍引擎的 pending (下根 bar 才执行)
        self._last_action = None

    # ── 喂 bar ───────────────────────────────────────────────
    def warmup_bar(self, bar: dict):
        """预热喂 bar — 只累积不交易 (启动拉历史时用)"""
        try:
            self.engine.add_bar(bar)
        except Exception as e:
            log.debug("[%s] warmup_bar 异常: %s", self.key, e)

    def on_bar(self, bar: dict) -> dict:
        """喂已收盘 bar → 引擎判定 → 返回动作 (不执行, 由仲裁后 execute_action)"""
        self.bars_seen += 1
        act = self.engine.on_bar(bar)
        self._last_action = act
        return act

    # ── 动作执行 (仲裁后调用) ────────────────────────────────
    def execute_action(self, act: dict, bar: dict):
        a = act.get("action")
        side = act.get("side", "long")
        sig_px = float(act.get("price", 0))
        bar_ts = act.get("bar_ts", bar.get("ts"))
        if a == "close":
            self._do_close(sig_px, side, bar_ts, act.get("reason", ""))
        elif a in ("open",):
            self._do_open_smart(sig_px, side, bar_ts, act.get("reason", ""))

    def _do_open_smart(self, sig_px: float, side: str, bar_ts: str, reason: str):
        """智能开仓: 无仓直接开; 有仓同方向忽略; 反方向 flip (平旧开新)"""
        pos = self.broker.get_position(self.symbol)
        if pos is not None:
            cur = pos.get("side")
            if cur == side:
                return  # 已持同向, 无动作
            # flip: 平旧仓 (记录平仓), 再开新方向
            qty = float(pos.get("qty") or 0)
            log.info("[%s] FLIP %s -> %s @ %.2f (平旧仓 %s)",
                     self.key, cur, side, sig_px, reason)
            self._do_close(sig_px, cur, bar_ts, f"flip_to_{side}")
            # 平仓后继续走开仓流程
        # 风控许可
        eq = self.broker.get_equity()
        ok, why = self.risk.can_open(self.key, eq)
        if not ok:
            log.info("[%s] 风控拦截开仓: %s (引擎回滚)", self.key, why)
            self._reject_open()
            return
        qty = self.risk.position_size(self.key, eq, sig_px,
                                      self._atr(), alloc_pct=self.alloc_pct)
        if qty <= 0:
            log.info("[%s] 仓位为 0, 跳过 (引擎回滚)", self.key)
            self._reject_open()
            return

        t0 = time.time()
        if self.mode == "okx":
            r = self.broker.open_market(self.symbol, "buy" if side == "long" else "sell",
                                        qty, {"strategy": self.name})
            fill_px = float(r.get("entry_price") or sig_px)
            oid = r.get("okx_order_id", "")
        else:
            r = self.broker.open_position(self.symbol,
                                          "buy" if side == "long" else "sell",
                                          sig_px, qty,
                                          {"strategy": self.name, "side": side})
            fill_px = sig_px
            oid = r.get("id", "")
        lat = (time.time() - t0) * 1000
        self.rec.record_open(self.name, self.symbol, bar_ts, sig_px, fill_px,
                             qty, side, order_id=oid, latency_ms=lat,
                             extra={"reason": reason})
        self.risk.on_open(self.key)
        log.info("[%s] 开仓 %s @ fill=%.2f (sig=%.2f slip=%.2fbp) qty=%.6f "
                 "order=%s lat=%.0fms", self.key, side, fill_px, sig_px,
                 (fill_px - sig_px) / sig_px * 1e4, qty, oid, lat)

    def _reject_open(self):
        """开仓被拒 → 引擎回滚 (引擎已设 pos, 需撤销)"""
        try:
            self.engine.reject_open()
        except AttributeError:
            # 引擎无 reject_open: 退化为 clear (可能同段重触发, 可接受)
            try:
                self.engine.clear()
            except AttributeError:
                pass

    def _do_close(self, sig_px: float, side: str, bar_ts, reason: str):
        pos = self.broker.get_position(self.symbol)
        if pos is None:
            log.warning("[%s] 无持仓却收到平仓 (%s)", self.key, reason)
            return
        qty = float(pos.get("qty") or 0)
        t0 = time.time()
        if self.mode == "okx":
            rec = self.broker.close_market(self.symbol, qty, {"reason": reason})
            fill_px = float(rec.get("exit_price") or sig_px) if rec else sig_px
            oid = rec.get("order", "") if rec else ""
        else:
            rec = self.broker.close_position(self.symbol, sig_px, reason)
            fill_px = sig_px
            oid = ""
        # 净盈亏 (bp): 信号价口径 (与回测 net_bp 可比)
        entry_px = float(pos.get("entry_price") or 0)
        net_bp = None
        if entry_px:
            side_sgn = 1 if pos.get("side") == "long" else -1
            net_bp = side_sgn * (fill_px - entry_px) / entry_px * 1e4
        self.rec.record_close(self.name, self.symbol, bar_ts, sig_px, fill_px,
                              reason=reason, order_id=oid, net_pnl_bp=net_bp)
        pnl = 0.0
        if rec:
            pnl = float(rec.get("pnl") or 0.0)
        self.risk.on_close(self.key, pnl)
        log.info("[%s] 平仓 %s @ fill=%.2f (sig=%.2f) reason=%s net=%.1fbp "
                 "order=%s", self.key, side, fill_px, sig_px, reason,
                 net_bp if net_bp is not None else 0, oid)

    def _atr(self) -> float:
        """近似 ATR: 从引擎 history 最近 15 根粗算 (仅风控仓位用)"""
        try:
            df = getattr(self.engine, "history", None)
            if df is not None and len(df) > 16:
                h = df["high"].tail(15).to_numpy()
                l = df["low"].tail(15).to_numpy()
                c = df["close"].tail(16).to_numpy()
                pc = c[:-1]
                tr = np.maximum(h - l,
                                np.maximum(np.abs(h - pc), np.abs(l - pc)))
                return float(tr.mean())
        except Exception:
            pass
        # 无历史时给一个默认波动率占位 (价格×0.2%)
        last_px = float((self._last_action or {}).get("price") or 0)
        return max(last_px * 0.002, 1e-9)

    def snapshot(self) -> dict:
        return {"engine": self.engine.snapshot(),
                "bars_seen": self.bars_seen,
                "last_action": (self._last_action or {}).get("action")}


# ── 统一主循环 ────────────────────────────────────────────────
class UnifiedTrader:
    def __init__(self, cfg: dict, mode: str = "paper", feed: str = "",
                 start: str = "", secrets: dict | None = None):
        self.cfg = cfg
        self.mode = mode
        self.state_dir = cfg.get("state_dir", DEFAULT_STATE_DIR)
        os.makedirs(self.state_dir, exist_ok=True)

        # Broker
        if mode == "okx":
            if not secrets or not secrets.get("okx"):
                raise SystemExit("okx 模式需要密钥 (--secrets)")
            sandbox = cfg.get("okx", {}).get("sandbox", True)
            self.broker = OkxBroker({"sandbox": sandbox}, secrets)
            log.info("Broker: OKX demo (sandbox=%s)", sandbox)
        else:
            self.broker = PaperBroker(cfg.get("paper", {}), self.state_dir)
            log.info("Broker: PAPER (本地模拟)")

        # 风控 + 记录
        risk_cfg = RiskConfig(**cfg.get("risk", {}))
        if mode == "paper":
            risk_cfg.equity = cfg.get("paper", {}).get("initial_equity", 100.0)
        self.risk = UnitRiskManager(risk_cfg)
        self.rec = TradeRecorder(self.state_dir)

        # 构建 runners (strategy × symbol)
        self.runners: list[StrategyRunner] = []
        self.symbols: set[str] = set()
        for sc in cfg.get("strategies", []):
            tf = sc.get("timeframe", "5m")
            for sym in sc.get("symbols", []):
                self.runners.append(StrategyRunner(sc, sym, self.broker,
                                                   self.rec, self.risk,
                                                   mode, tf))
                self.symbols.add(sym)
        if not self.runners:
            raise SystemExit("config 无 strategies")
        log.info("单元数: %d (%s)", len(self.runners),
                 ", ".join(r.key for r in self.runners))

        # Monitor
        self.monitor = Monitor(cfg.get("health", {}).get("port", 8097),
                               self.status)

        # 行情源
        self.feed = None
        self._last_bar_ts: dict[str, object] = {}
        if mode == "paper":
            if feed == "replay":
                # 多品种回放: 每 symbol 一个 ReplayFeed (同起点), 按 ts 交错
                self.feeds = {}
                for sym in sorted(self.symbols):
                    f = ReplayFeed(sym, "5m", start=start, warmup_bars=2000)
                    f.speed = 999999
                    self.feeds[sym] = f
                self.is_replay = True
            else:
                self.is_replay = False
                raise SystemExit("paper 模式需 --feed replay")
        else:
            self.is_replay = False
            # okx: 启动 warmup 每个 symbol (独立 try, 单个失败不阻塞整体)
            for sym in sorted(self.symbols):
                try:
                    self._warmup_symbol(sym)
                except Exception as e:
                    log.error("[warmup %s] 失败: %s", sym, e)
            self._reconcile_positions()

    def _reconcile_positions(self):
        """启动对账: broker 有持仓但本进程无记录的 (上次遗留/手动开的),
        导入 recorder 为当前持仓 (入场价 = broker 实际价, 滑点未知)"""
        for runner in self.runners:
            pos = self.broker.get_position(runner.symbol)
            if pos is None:
                continue
            key = (runner.name, runner.symbol)
            if self.rec.open_exists(*key):
                continue
            entry_px = float(pos.get("entry_price") or 0)
            if entry_px <= 0:
                continue
            side = pos.get("side", "long")
            qty = float(pos.get("qty") or 0)
            self.rec.record_open(
                runner.name, runner.symbol, None, entry_px, entry_px, qty,
                side, order_id=pos.get("okx_order_id", "") or "legacy",
                latency_ms=None,
                extra={"legacy": True,
                       "note": "重启对账导入 (信号价未知, 滑点不可比)"})
            log.info("[%s] 对账: 导入遗留持仓 %s @ %.4f qty=%.6f",
                     runner.key, side, entry_px, qty)

    def _warmup_symbol(self, sym: str):
        """okx 模式启动: 拉历史喂所有跑该 symbol 的 runner"""
        df = self.broker.get_candles(sym, "5m", 300)
        pages = [df]
        oldest = df.index[0]
        while sum(len(p) for p in pages) < 1200:
            try:
                ohlcv = self.broker.ex.fetch_ohlcv(
                    sym, timeframe="5m", limit=300,
                    params={"after": str(int(oldest.value // 1e6))})
                if not ohlcv:
                    break
                bdf = pd.DataFrame(ohlcv, columns=["ts", "open", "high",
                                                   "low", "close", "volume"])
                bdf["ts"] = pd.to_datetime(bdf["ts"], unit="ms", utc=True)
                p = bdf.set_index("ts")
                pages.append(p)
                oldest = p.index[0]
            except Exception as e:
                log.warning("[warmup %s] 分页失败: %s", sym, e)
                break
        full = pd.concat(pages).sort_index()
        # 剔除未收盘 bar
        now = pd.Timestamp.now(tz="UTC")
        full = full[full.index + pd.Timedelta(minutes=5) <= now]
        n = 0
        for ts, r in full.iterrows():
            bar = {"ts": ts, "open": float(r.open), "high": float(r.high),
                   "low": float(r.low), "close": float(r.close),
                   "volume": float(r.volume)}
            for runner in self.runners:
                if runner.symbol == sym:
                    runner.warmup_bar(bar)
            n += 1
            self._last_bar_ts[sym] = ts
        log.info("warmup %s: %d 根 (至 %s)", sym, n,
                 full.index[-1] if len(full) else "?")

    # ── 主循环 ───────────────────────────────────────────────
    def _dispatch_bar(self, sym: str, bar: dict):
        """同 symbol 多引擎仲裁分发 (config 声明序 = 优先级)

        每根 bar 只允许一个引擎执行 (OKX 单账户单向持仓单槽):
        - 无持仓: 第一个发 open/flip 的引擎获得执行, 其余同 bar open 被拒
        - 有持仓: 仅当前持仓方向翻转时平旧开新; 其他引擎请求被拒
        全部引擎的信号都记录 (供滑点/冲突分析)。
        """
        sym_runners = [r for r in self.runners if r.symbol == sym]
        # 先喂 bar + 收动作 (引擎状态推进)
        acts = []
        for r in sym_runners:
            act = r.on_bar(bar)   # on_bar 内部已 add_bar + 引擎判定
            if act.get("action") in ("open", "flip_open"):
                acts.append((r, act))
        if not acts:
            return
        # 仲裁: 只有第一个能执行
        winner, wact = acts[0]
        for r, act in acts[1:]:
            # 落选引擎: 若已产生开仓意向, 需回滚引擎状态
            if act.get("action") in ("open", "flip_open"):
                r._reject_open()
                log.info("[%s] 同bar冲突, %s 让位给 %s", sym,
                         r.key, winner.key)
        winner.execute_action(wact, bar)

    def _tick_replay(self):
        """多 symbol feed 交错: 每轮取所有 feed 中时间最早的下一根喂对应 runner"""
        best_sym, best_bar, best_ts = None, None, None
        for sym, f in self.feeds.items():
            if f.pos >= len(f.df):
                continue
            ts = f.df.index[f.pos]
            if best_ts is None or ts < best_ts:
                best_ts, best_sym = ts, sym
        if best_sym is None:
            return False  # 全部回放完
        f = self.feeds[best_sym]
        bar = f.next_bar()
        last = self._last_bar_ts.get(best_sym)
        if last is None or bar["ts"] > last:
            self._last_bar_ts[best_sym] = bar["ts"]
            self._dispatch_bar(best_sym, bar)
        return True

    def _tick_okx(self):
        for sym in sorted(self.symbols):
            df = self.broker.get_candles(sym, "5m", 300)
            # 剔除未收盘 bar
            now = pd.Timestamp.now(tz="UTC")
            df = df[df.index + pd.Timedelta(minutes=5) <= now]
            last = self._last_bar_ts.get(sym)
            new = df[df.index > last] if last is not None else df
            for ts, r in new.iterrows():
                bar = {"ts": ts, "open": float(r.open), "high": float(r.high),
                       "low": float(r.low), "close": float(r.close),
                       "volume": float(r.volume)}
                self._dispatch_bar(sym, bar)
                self._last_bar_ts[sym] = ts

    def run(self, duration_sec: float = 0):
        self.monitor.start()
        log.info("Unified 启动: mode=%s units=%d symbols=%s",
                 self.mode, len(self.runners), sorted(self.symbols))
        start = time.time()
        last_report = 0.0
        while True:
            if duration_sec and time.time() - start > duration_sec:
                break
            try:
                if self.is_replay:
                    if not self._tick_replay():
                        log.info("回放结束")
                        break
                else:
                    self._tick_okx()
            except KeyboardInterrupt:
                break
            except Exception as e:
                log.exception("循环异常: %s", e)
                break
            if self.is_replay:
                continue
            # 定时误差报告 (每 30 分钟)
            if time.time() - last_report > 1800:
                last_report = time.time()
                log.info(self.rec.report(24))
            time.sleep(3)
        log.info(self.rec.report(24))
        self.monitor.stop()
        self.rec.close()

    # ── 状态 ─────────────────────────────────────────────────
    def status(self) -> dict:
        return {
            "mode": self.mode,
            "units": [{"key": r.key, "symbol": r.symbol,
                       "pos": self.broker.get_position(r.symbol),
                       **r.snapshot()} for r in self.runners],
            "equity": round(self.broker.get_equity(), 4),
            "risk": self.risk.status(),
            "summary": self.rec.summarize(24),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper", choices=["paper", "okx"])
    ap.add_argument("--config", default="live_trader/config_unified.yaml")
    ap.add_argument("--secrets", default="live_trader/secrets_bbml.yaml")
    ap.add_argument("--feed", default="replay")
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(open(args.config))
    secrets = None
    if args.mode == "okx":
        p = args.secrets if os.path.isabs(args.secrets) else os.path.join(ROOT, args.secrets)
        secrets = yaml.safe_load(open(p)) if os.path.exists(p) else {}
    t = UnifiedTrader(cfg, mode=args.mode, feed=args.feed, start=args.start,
                      secrets=secrets)
    t.run(args.duration)


if __name__ == "__main__":
    main()
