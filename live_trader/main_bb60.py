#!/usr/bin/env python3
"""BB60-Long demo 交易循环 — live_trader/bb60_signal.py 自包含引擎

bb60_long/ 为校准策略 (回测已过, 用于实盘 vs 回测差异发现):
- 纯 5M 单周期, BB60(MA60±2σ) 超跌段 + OLS 入场器 (P70)
- 执行: 信号 bar 下一根 open 成交 (引擎内建两拍), 回中轨下一根 open 平
- 本程序负责把引擎动作映射到 broker 市价单, 记录 信号价 vs 实际成交价 差

模式:
  paper: PaperBroker + ReplayFeed (历史回放, 校准链路)
  okx:   OKX demo (sandbox) 真实下单 + 实时行情轮询

用法:
  python3 live_trader/main_bb60.py --mode paper --feed replay --start 2026-07-15
  python3 live_trader/main_bb60.py --mode okx
"""
import argparse
import json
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

from live_trader.bb60_signal import BB60Signal, WARMUP
from live_trader.executor import PaperBroker, OkxBroker
from live_trader.state import TraderState
from live_trader.monitor import Monitor
from live_trader.data_feed import ReplayFeed

log = logging.getLogger("trader.bb60")

WARMUP_EXTRA = 300   # 拉历史 warmup 时额外多取的量 (覆盖 BB60 预热)


class BB60Trader:
    def __init__(self, cfg: dict, mode: str = "paper", feed: str = "",
                 start: str = "", secrets: dict | None = None):
        self.cfg = cfg
        self.mode = mode
        symbol = cfg["symbol"]
        self.symbol = symbol["name"]
        self.tf = symbol.get("timeframe", "5m")
        self.state_dir = cfg.get("state_dir", "live_trader/state_bb60")
        model_path = os.path.join(ROOT, cfg.get(
            "model_path", "bb60_long/bb60_long_model.json"))
        self.eng = BB60Signal.from_json(model_path)
        log.info("模型加载: %s", model_path)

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
        self.monitor = Monitor(cfg.get("health", {}).get("port", 8096), self.status)

        self.bars_seen = 0
        self.trades = []         # 完整交易记录 (含 sig_px vs fill_px)
        self.pnl_bps = []
        self._last_bar_ts = None
        self._last_action = None
        # 交易记录落盘 (每笔闭环一行 JSONL, 供 demo 校准核对)
        os.makedirs(self.state_dir, exist_ok=True)
        self._trades_fh = open(os.path.join(self.state_dir,
                                            "trades_bb60.jsonl"), "a")

        # 行情源
        if mode == "okx":
            df = self.broker.get_candles(self.symbol, self.tf, 300)
            pages = [df]
            oldest = df.index[0]
            while sum(len(p) for p in pages) < WARMUP + WARMUP_EXTRA:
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
            full = pd.concat(pages).sort_index().tail(WARMUP + WARMUP_EXTRA)
            # 丢弃未收盘 bar (进行中 bar 的 close 是实时价, 不能当已收盘喂引擎)
            now = pd.Timestamp.now(tz="UTC")
            tf_min = int(self.tf.rstrip("m"))
            full = full[full.index + pd.Timedelta(minutes=tf_min) <= now]
            for ts, r in full.iterrows():
                # warmup 数据直接累积, 不触发动作
                self.eng.add_bar({"ts": ts, "open": r.open, "high": r.high,
                                  "low": r.low, "close": r.close,
                                  "volume": r.volume})
                self.bars_seen += 1
                self._last_bar_ts = ts
            self.feed = None
            self.is_replay = False
            log.info("OKX demo warmup: %d 根 5M (剔除未收盘)", len(self.eng.history))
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
        if self._last_bar_ts is not None and ts <= self._last_bar_ts:
            return  # 重复 bar
        self._last_bar_ts = ts
        if self.bars_seen <= WARMUP:
            self.eng.add_bar(bar)
            return
        act = self.eng.on_bar(bar)
        self._last_action = act
        if act["action"] == "open":
            self._do_open(act)
        elif act["action"] == "close":
            self._do_close(act)
        elif act["action"] in ("pending", "pending_close"):
            log.info("信号待执行: %s (%s @ bar %s)", act["action"],
                     act.get("reason"), ts)
            # 引擎会在下一根返回 open/close 成交动作, 无需立即下单
        # hold/none 无动作

    def _do_open(self, act: dict):
        pos = self.broker.get_position(self.symbol)
        if pos is not None:
            log.warning("已有持仓 %s, 忽略开仓", pos.get("side"))
            return
        qty = self._position_size(act["price"])
        side = "buy"
        sig_px = act["price"]
        if self.mode == "okx":
            r = self.broker.open_market(self.symbol, side, qty,
                                        {"side": "long", "strategy": "bb60"})
            fill_px = r.get("entry_price") or sig_px
        else:
            r = self.broker.open_position(self.symbol, side, sig_px, qty,
                                          {"side": "long", "strategy": "bb60"})
            fill_px = sig_px
        self.state.set_position(r)
        slip = (fill_px - sig_px) / sig_px * 1e4
        log.info("[BB60] 开仓 long @ %.2f (sig=%.2f slip=%.1fbp) qty=%.6f",
                 fill_px, sig_px, slip, qty)
        self.trades.append({"entry_ts": act.get("bar_ts"),
                            "entry_price": fill_px, "sig_px": sig_px,
                            "slip_bp": slip,
                            "open_order_id": r.get("okx_order_id") or r.get("order")})

    def _do_close(self, act: dict):
        pos = self.broker.get_position(self.symbol)
        if pos is None:
            log.warning("无持仓却收到平仓 (%s), 忽略", act["reason"])
            return
        qty = pos.get("qty", 0.0)
        sig_px = act["price"]
        rec = None
        if self.mode == "okx" and qty > 0:
            rec = self.broker.close_market(self.symbol, qty,
                                           {"reason": act["reason"]})
            fill_px = rec.get("exit_price") if rec else None
        else:
            fill_px = sig_px
            rec = self.broker.close_position(self.symbol, fill_px,
                                             act["reason"])
        entry_px = pos.get("entry_price") or 0
        if rec and entry_px and fill_px:
            bp = np.log(fill_px / entry_px) * 1e4
            self.pnl_bps.append(bp)
            log.info("[BB60] 平仓 long @ %.2f (sig=%.2f) reason=%s bp=%.1f",
                     fill_px, sig_px, act["reason"], bp)
            if self.trades:
                self.trades[-1].update({
                    "exit_ts": act.get("bar_ts"), "exit_price": fill_px,
                    "sig_exit_px": sig_px, "reason": act["reason"], "bp": bp,
                    "close_order_id": rec.get("order")})
                # 闭环完成 → 落盘
                recd = dict(self.trades[-1])
                for k, v in list(recd.items()):
                    if isinstance(v, pd.Timestamp):
                        recd[k] = v.isoformat()
                self._trades_fh.write(json.dumps(recd, default=str) + "\n")
                self._trades_fh.flush()
        self.state.clear_position()

    def _position_size(self, price: float) -> float:
        eq = self.broker.get_equity()
        notional = eq * 0.1   # 10% 名义 (校准用, 与回测 R 口径无直接对应)
        return max(notional / price, 1e-8)

    def status(self) -> dict:
        pos = None
        try:
            pos = self.broker.get_position(self.symbol)
        except Exception:
            pass
        return {
            "strategy": "bb60_long",
            "symbol": self.symbol,
            "equity": round(self.broker.get_equity(), 4),
            "position": pos,
            "engine": self.eng.snapshot(),
            "bars_seen": self.bars_seen,
            "closed": len(self.pnl_bps),
            "avg_bp": round(sum(self.pnl_bps) / len(self.pnl_bps), 2)
            if self.pnl_bps else 0,
        }

    def run(self, duration_sec: float = 0):
        self.monitor.start()
        log.info("BB60 启动: %s mode=%s", self.symbol, self.mode)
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
                    # 丢弃未收盘 bar (OKX 返回最后一根进行中 bar, close 为实时价)
                    now = pd.Timestamp.now(tz="UTC")
                    tf_min = int(self.tf.rstrip("m"))
                    df = df[df.index + pd.Timedelta(minutes=tf_min) <= now]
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
                     100 * sum(1 for x in self.pnl_bps if x > 0)
                     / len(self.pnl_bps))
        self.monitor.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="paper", choices=["paper", "okx"])
    ap.add_argument("--config", default="live_trader/config_bb60.yaml")
    ap.add_argument("--secrets", default="live_trader/secrets_bbml.yaml")
    ap.add_argument("--feed", default="replay", help="仅 paper 模式用")
    ap.add_argument("--start", default="2026-07-15")
    ap.add_argument("--duration", type=float, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(args.config))
    secrets = None
    if args.mode == "okx":
        secrets = (yaml.safe_load(open(args.secrets))
                   if os.path.exists(args.secrets) else {})
    t = BB60Trader(cfg, mode=args.mode, feed=args.feed, start=args.start,
                   secrets=secrets)
    t.run(args.duration)


if __name__ == "__main__":
    main()
