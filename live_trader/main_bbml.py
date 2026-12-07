#!/usr/bin/env python3
"""BBML v1.0 实盘跟随 — 自包含信号引擎 (live_trader/bbml_signal.py)

策略包 bb_ml_reversion/ (第三方) 仅提供冻结模型 json (V1/models_btc.json),
信号判定全部在 live_trader 自包含实现, 不依赖策略包代码 (其随时更新)。

模式:
  paper: 本地 PaperBroker (数据也走历史库/回放)
  okx:   OKX demo (sandbox) 真实下单 + 实时行情轮询

用法:
  python3 live_trader/main_bbml.py --mode paper --feed replay --start 2026-07-01
  python3 live_trader/main_bbml.py --mode okx          # demo 真实行情+下单
"""
import argparse
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import yaml

from live_trader.bbml_signal import BBMLSignal
from live_trader.executor import PaperBroker, OkxBroker
from live_trader.state import TraderState
from live_trader.monitor import Monitor
from live_trader.data_feed import ReplayFeed

log = logging.getLogger("trader.bbml")

WARMUP = 300         # 前 300 根只累积不交易 (因果 warmup)
WIN_CAP = 4000       # history 上限 (5M ≈ 14 天)


class BBMLTrader:
    def __init__(self, cfg: dict, mode: str = "paper", feed: str = "",
                 start: str = "", secrets: dict | None = None):
        self.cfg = cfg
        self.mode = mode
        symbol = cfg["symbol"]
        self.symbol = symbol["name"]
        self.tf = symbol.get("timeframe", "5m")
        self.state_dir = cfg.get("state_dir", "live_trader/state_bbml")
        model_path = os.path.join(
            ROOT, cfg.get("model_path", "bb_ml_reversion/V1/models_btc.json"))
        self.sig = BBMLSignal.from_json(model_path)
        log.info("模型加载: %s (v1.0)", model_path)

        # Broker
        if mode == "okx":
            if not secrets or not secrets.get("okx"):
                raise SystemExit("okx 模式需要密钥 (live_trader/secrets_bbml.yaml)")
            self.broker = OkxBroker({"sandbox": secrets["okx"].get("sandbox", True)},
                                    secrets)
            log.info("Broker: OKX demo (sandbox)")
        else:
            self.broker = PaperBroker(cfg.get("paper", {}), self.state_dir)
            log.info("Broker: PAPER (本地模拟)")
        self.state = TraderState(self.state_dir)
        self.monitor = Monitor(cfg.get("health", {}).get("port", 8095), self.status)

        self.bars_seen = 0
        self.pnl_bps = []        # 已平仓收益 bp
        self.trades = []         # 完整交易记录
        self._last_bar_ts = None

        # 行情源
        if mode == "okx":
            # 拉历史 warmup (demo 行情源 = 真实行情)
            df = self.broker.get_candles(self.symbol, self.tf, 300)
            pages = [df]
            oldest = df.index[0]
            while sum(len(p) for p in pages) < WARMUP + 500:
                try:
                    ohlcv = self.broker.ex.fetch_ohlcv(
                        self.symbol, timeframe=self.tf, limit=300,
                        params={"after": str(int(oldest.value // 1e6))})
                    if not ohlcv:
                        break
                    bdf = pd.DataFrame(ohlcv, columns=["ts", "open", "high",
                                                       "low", "close", "volume"])
                    bdf["ts"] = pd.to_datetime(bdf["ts"], unit="ms", utc=True)
                    before = bdf.set_index("ts")
                    pages.append(before)
                    oldest = before.index[0]
                except Exception as e:
                    log.warning("分页拉历史失败: %s", e)
                    break
            full = pd.concat(pages).sort_index().tail(WARMUP + 500)
            for ts, r in full.iterrows():
                self.sig.add_bar({"ts": ts, "open": r.open, "high": r.high,
                                  "low": r.low, "close": r.close,
                                  "volume": r.volume})
                self.bars_seen += 1
                self._last_bar_ts = ts
            self.feed = None
            self.is_replay = False
            log.info("OKX demo warmup: %d 根 5M", len(self.sig.history))
        elif feed == "replay":
            self.feed = ReplayFeed(self.symbol, self.tf, start=start,
                                   warmup_bars=WARMUP)
            self.feed.speed = 999999
            self.is_replay = True
        else:
            self.feed = None
            self.is_replay = False

    # ── 每根 5M 收盘 ────────────────────────────────────────
    def on_bar(self, bar: dict):
        ts = bar.get("timestamp", bar.get("ts"))
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        self.bars_seen += 1
        # 丢弃重复 bar
        if self._last_bar_ts is not None and ts <= self._last_bar_ts:
            return
        self._last_bar_ts = ts
        if self.bars_seen <= WARMUP or len(self.sig.history) < 260:
            self.sig.add_bar(bar)
            return
        act = self.sig.on_bar(bar)
        # 同步 broker 实际持仓 (可能因重启/撤单与策略状态不一致)
        pos = self.broker.get_position(self.symbol)
        if pos is not None and self.sig.pos is None:
            # broker 有仓但策略无: 查询成交信息恢复 (或按当前信号反向)
            log.warning("broker 有仓但策略无状态: %s", pos)
        if act["action"] == "open":
            self._do_open(act)
        elif act["action"] == "close":
            self._do_close(act)
        elif act["action"] == "hold" and pos is not None:
            # 策略持仓中 — 引擎已自行推进 bars_held (无需动作)
            pass

    def _do_open(self, act: dict):
        pos = self.broker.get_position(self.symbol)
        if pos is not None:
            log.warning("已有持仓 %s, 忽略开仓信号", pos.get("side"))
            # 状态重同步: 若引擎新开但 broker 已有仓, 以 broker 为准
            return
        price = act["price"]
        qty = self._position_size(price)
        side = "buy" if act["side"] == "long" else "sell"
        if self.mode == "okx":
            r = self.broker.open_market(self.symbol, side, qty,
                                        {"side": act["side"], "state": 1})
            px = r.get("entry_price") or price
        else:
            r = self.broker.open_position(self.symbol, side, price, qty,
                                          {"side": act["side"]})
            px = price
        self.state.set_position(r)
        log.info("开仓 %s %s @ %.4f qty=%.6f (signal @%.4f)",
                 self.symbol, act["side"], px, qty, price)
        self.trades.append({"entry_ts": act.get("bar_ts"), "side": act["side"],
                            "entry_price": px, "sig_price": price})

    def _do_close(self, act: dict):
        pos = self.broker.get_position(self.symbol)
        if pos is None:
            log.warning("无持仓却收到平仓信号 (%s), 忽略", act["reason"])
            return
        qty = pos.get("qty", 0.0)
        px = None
        rec = None
        if self.mode == "okx" and qty > 0:
            rec = self.broker.close_market(self.symbol, qty,
                                           {"reason": act["reason"]})
            px = rec.get("exit_price") if rec else None
        else:
            px = act["price"]
            rec = self.broker.close_position(self.symbol, px, act["reason"])
        entry_px = pos.get("entry_price") or 0
        if rec and entry_px and px:
            side = 1 if pos.get("side") == "long" else -1
            bp = side * (np.log(px / entry_px) * 1e4) - 4
            self.pnl_bps.append(bp)
            log.info("平仓 %s %s @ %.4f (sig %.4f) reason=%s bp=%.1f",
                     self.symbol, pos.get("side"), px, act["price"],
                     act["reason"], bp)
            if self.trades:
                self.trades[-1].update({"exit_ts": act.get("bar_ts"),
                                        "exit_price": px, "reason": act["reason"],
                                        "bp": bp})
        self.state.clear_position()

    def _position_size(self, price: float) -> float:
        eq = self.broker.get_equity()
        notional = eq * 0.1  # 10% 名义
        return max(notional / price, 1e-8)

    def status(self) -> dict:
        pos = None
        try:
            pos = self.broker.get_position(self.symbol)
        except Exception:
            pass
        return {
            "symbol": self.symbol,
            "equity": round(self.broker.get_equity(), 4),
            "position": pos,
            "strategy_pos": self.sig.pos,
            "bars_seen": self.bars_seen,
            "closed": len(self.pnl_bps),
            "avg_bp": round(sum(self.pnl_bps) / len(self.pnl_bps), 2) if self.pnl_bps else 0,
        }

    def run(self, duration_sec: float = 0):
        self.monitor.start()
        log.info("BBML 启动 (v1.0 自包含信号): %s mode=%s", self.symbol, self.mode)
        start = time.time()
        while True:
            if duration_sec and time.time() - start > duration_sec:
                break
            try:
                if self.is_replay:
                    bar = self.feed.next_bar()
                    if bar is None:
                        log.info("回放结束")
                        break
                    self.on_bar(bar)
                elif self.mode == "okx":
                    df = self.broker.get_candles(self.symbol, self.tf, 300)
                    last_ts = self._last_bar_ts
                    new = df[df.index > last_ts] if last_ts is not None else df
                    for ts, r in new.iterrows():
                        self.on_bar({"ts": ts, "open": r.open, "high": r.high,
                                     "low": r.low, "close": r.close,
                                     "volume": r.volume})
                    time.sleep(2)
                else:
                    raise NotImplementedError("paper 模式需 --feed replay")
            except StopIteration:
                break
            except KeyboardInterrupt:
                break
            except Exception as e:
                log.exception("循环异常: %s", e)
                break
        if self.pnl_bps:
            log.info("=== 完成: %d 笔, 平均 %.2fbp/笔, 胜率 %.1f%% ===",
                     len(self.pnl_bps), sum(self.pnl_bps) / len(self.pnl_bps),
                     100 * sum(1 for x in self.pnl_bps if x > 0) / len(self.pnl_bps))
        self.monitor.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper", choices=["paper", "okx"])
    ap.add_argument("--config", default="live_trader/config_bbml.yaml")
    ap.add_argument("--secrets", default="live_trader/secrets_bbml.yaml")
    ap.add_argument("--feed", default="replay", help="仅 paper 模式用")
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(args.config))
    secrets = None
    if args.mode == "okx":
        secrets = (yaml.safe_load(open(args.secrets))
                   if os.path.exists(args.secrets) else {})
    t = BBMLTrader(cfg, mode=args.mode, feed=args.feed, start=args.start,
                   secrets=secrets)
    t.run(args.duration)


if __name__ == "__main__":
    main()
