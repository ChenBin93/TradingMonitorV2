#!/usr/bin/env python3
"""BB60-Long 逐 bar 信号引擎 — live_trader 自包含实现

策略包 bb60_long/ (v1.0, 2026-09-03) 的实盘信号跟随实现。纯 5M 单周期,
无多周期对齐; 本模块不复用策略包代码, 只读冻结模型 json (系数+阈值)。

规格 (bb60_long/README.md):
- 框架: 5M 收盘价 BB60 (MA60 ± 2σ, ddof=0), 收盘破下轨进"超跌段"
- 段退出: 收盘回到 mid − 1.8σ (hyst_lower) 迟滞带内 → 段结束
- 入场器: 段内每根 t 打 9 特征线性分, 第一根 pred > 阈值 → 入场信号
- 执行: 信号 bar 的下一根 open 成交 (非同根 close)
- 出场: 持仓中收盘 close ≥ mid (动态 mid) → 下一根 open 平仓
- 一段至多一笔; 最长持有 576 根 (48h 边界保护, 实际极少触发)
- 仅做多

引擎语义 (两拍执行, 与回测一致):
- on_bar(t) 收已收盘 bar; 若 t 是信号产生 bar, 返回 action="pending"
  (trader 不应立即成交); t+1 的 open 出现时返回 action="open" (price=t+1 open)。
- 出场同: 回中轨确认在 t (close>=mid) → t 返回 "pending_close";
  t+1 返回 "close" (price=t+1 open)。

用法:
    eng = BB60Signal.from_json("bb60_long/bb60_long_model.json")
    act = eng.on_bar({ts, open, high, low, close, volume})
"""
import json
import logging
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("trader.bb60")

# ── 冻结参数 (json 内亦有, 此为代码默认) ──────────────────
BB_WIN = 60          # 布林带窗口 (5M 根, = 5h)
BB_K = 2.0           # 段进入 σ 倍数
HYST_K = 1.8         # 段退出 σ 倍数 (迟滞)
RET_W = (5, 20)      # ret 窗口
ATR_ALPHA = 1 / 14   # ATR EWM
VOL_WIN = 20         # vol_ma 窗口
BETA_WIN = 20        # beta20 窗口
WARMUP = 200         # 指标预热 (前 200 根不交易)
MAX_HOLD = 576       # 最长持有 (48h 边界保护)
COST_BP = 4.0        # 成本 bp/往返 (回测口径)
LOOKBACK = 900       # 单次重算窗口 (5M 根 ≈ 3.1 天, 覆盖 MA60+576 需 ~640)


class BB60Signal:
    """逐 bar 信号跟随器: 每根已收盘 5M bar 调 on_bar, 返回动作建议。

    状态机内部维护段状态/入场/持仓/两拍执行, 与交易所 broker 仓位
    由上层 trader (main_bb60.py) 同步。
    """

    def __init__(self, coef: np.ndarray, threshold: float):
        self.coef = np.asarray(coef, dtype=float)      # 10 个: 截距 + 9 特征
        self.threshold = float(threshold)
        self.history = pd.DataFrame(columns=["open", "high", "low",
                                             "close", "volume"])
        # 引擎状态
        self.in_seg = False
        self.seg_start_ts: Optional[pd.Timestamp] = None   # 段首 ts
        self.pending_entry = False               # 信号已发, 等下一根 open 成交
        self.entry_consumed = False              # 本段已入场 (一段一笔)
        self.pos: Optional[dict] = None          # 持仓 (信号侧模拟)
        self.pending_close = False               # 回中轨已确认, 等下一根 open 平
        self.bars_held = 0
        self.seg_pos = 0                         # 段内第几根 (1-based)
        self._close_reason = "mid_revert"

    # ── 数据 ────────────────────────────────────────────────
    def add_bar(self, bar: dict):
        ts = bar.get("timestamp", bar.get("ts"))
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        self.history.loc[ts] = [float(bar["open"]), float(bar["high"]),
                                float(bar["low"]), float(bar["close"]),
                                float(bar.get("volume", 0.0))]
        self.history = self.history.sort_index()

    # ── 因果指标 (全部含 t, t 收盘已知) ───────────────────
    def _arrays(self, df: pd.DataFrame):
        c = df["close"].to_numpy(float)
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        v = df["volume"].to_numpy(float)
        n = len(df)
        # mid/sd (ddof=0, 含 t)
        mid = pd.Series(c).rolling(BB_WIN, min_periods=BB_WIN).mean().to_numpy()
        sd = pd.Series(c).rolling(BB_WIN, min_periods=BB_WIN).std(ddof=0).to_numpy()
        # ret
        ret5 = np.full(n, np.nan)
        ret20 = np.full(n, np.nan)
        ret5[RET_W[0]:] = (c[RET_W[0]:] / c[:-RET_W[0]] - 1.0) * 1e4
        ret20[RET_W[1]:] = (c[RET_W[1]:] / c[:-RET_W[1]] - 1.0) * 1e4
        # ATR (EWM α=1/14, 含 t)
        pc = np.empty(n)
        pc[0] = c[0]
        pc[1:] = c[:-1]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        atr = pd.Series(tr).ewm(alpha=ATR_ALPHA, adjust=False).mean().to_numpy()
        atr_bp = atr / np.maximum(c, 1e-12) * 1e4
        # vol_ma
        vol_ma = pd.Series(v).rolling(VOL_WIN, min_periods=1).mean().to_numpy()
        # beta20: ln(close) 对 x=1..20 OLS 斜率 ×1e4 (窗口含 t)
        lnc = np.log(np.maximum(c, 1e-12))
        beta = np.full(n, np.nan)
        if n >= BETA_WIN:
            x = np.arange(1, BETA_WIN + 1, dtype=float)
            xc = x - x.mean()
            denom = float(np.sum(xc ** 2))
            win = np.lib.stride_tricks.sliding_window_view(lnc, BETA_WIN)
            beta[BETA_WIN - 1:] = (win @ xc) / denom * 1e4
        return {"c": c, "o": o, "h": h, "l": l, "v": v, "n": n,
                "mid": mid, "sd": sd, "ret5": ret5, "ret20": ret20,
                "atr_bp": atr_bp, "vol_ma": vol_ma, "beta": beta}

    def _features(self, arr: dict, i: int, seg_pos: int) -> list:
        """9 特征 (§4.2), i=bar 索引, seg_pos=段内第几根 (1-based)。"""
        c, mid, sd = arr["c"][i], arr["mid"][i], arr["sd"][i]
        lower = mid - BB_K * sd
        f_dev = -(c - mid) / sd
        f_pos = min(seg_pos, 20) / 20.0
        f_depth = min((mid - c) / sd, 6.0)
        f_dlow = (c - lower) / sd
        f_ret5 = arr["ret5"][i] if np.isfinite(arr["ret5"][i]) else 0.0
        f_ret20 = arr["ret20"][i] if np.isfinite(arr["ret20"][i]) else 0.0
        f_atr = arr["atr_bp"][i] if np.isfinite(arr["atr_bp"][i]) else 0.0
        vm = arr["vol_ma"][i]
        f_volr = arr["v"][i] / vm if vm > 0 else 1.0
        f_beta = arr["beta"][i] if np.isfinite(arr["beta"][i]) else 0.0
        return [f_dev, f_pos, f_depth, f_dlow, f_ret5, f_ret20, f_atr,
                f_volr, f_beta]

    def _pred(self, feats: list) -> float:
        return float(self.coef[0] + np.dot(self.coef[1:], np.asarray(feats)))

    # ── 决策 ────────────────────────────────────────────────
    def on_bar(self, bar: dict) -> dict:
        self.add_bar(bar)
        df = self.history
        if len(df) < WARMUP + 1:
            return {"action": "none", "reason": "warmup"}
        if len(df) > LOOKBACK:
            df = df.iloc[-LOOKBACK:]   # 指标窗口 cap (段状态增量维护, 不受影响)
        arr = self._arrays(df)
        n = arr["n"]
        i = n - 1
        ts = df.index[i]
        c = arr["c"][i]
        o = arr["o"][i]
        mid = arr["mid"][i]
        sd = arr["sd"][i]
        hyst_lower = mid - HYST_K * sd

        # ── 两拍执行: 上一根产生的入场/出场信号, 本根 open 成交 ──
        exec_action = None
        if self.pending_entry:
            self.pending_entry = False
            self.pos = {"entry_ts": ts, "entry_price": float(o),
                        "side": "long"}
            self.bars_held = 0
            self.entry_consumed = True
            log.debug("BB60 入场成交 @ %.2f (ts=%s)", o, ts)
            exec_action = {"action": "open", "side": "long",
                           "price": float(o), "bar_ts": ts,
                           "reason": "seg_entry",
                           "seg_start_ts": self.seg_start_ts}
        elif self.pending_close:
            self.pending_close = False
            exec_action = {"action": "close", "side": "long",
                           "price": float(o), "bar_ts": ts,
                           "reason": self._close_reason,
                           "entry_ts": self.pos["entry_ts"],
                           "entry_price": self.pos["entry_price"]}
            self.pos = None
            self.bars_held = 0
            log.debug("BB60 平仓成交 @ %.2f (ts=%s)", o, ts)

        # ── 持仓: 每根收盘检查回中轨 (close >= mid) ──
        # 若本根刚 open 成交 (pending_entry), 收盘检查依然生效 (同根开+信号)
        if self.pos is not None:
            self.bars_held += 1
            exit_reason = None
            if self.bars_held > MAX_HOLD:
                exit_reason = "max_hold"
            elif np.isfinite(mid) and c >= mid:
                exit_reason = "mid_revert"
            if exit_reason:
                self.pending_close = True
                self._close_reason = exit_reason
                # 同根 open 成交 + 收盘触发平仓: 先给 open (trader 开仓),
                # pending_close 下一根执行; 极端同根开+平在真实中不可能 (开盘已知)
                if exec_action and exec_action["action"] == "open":
                    self.pos["exit_same_bar"] = True  # 标记: 下根 open 平
                    return exec_action
                return {"action": "pending_close", "reason": exit_reason,
                        "bar_ts": ts, "mid": float(mid) if np.isfinite(mid)
                        else None}
            if exec_action and exec_action["action"] == "open":
                return exec_action
            return {"action": "hold", "side": "long", "bar_ts": ts,
                    "bars_held": self.bars_held}
        if exec_action:
            return exec_action

        # ── 空仓: 段状态机 + 入场判定 ──
        if not np.isfinite(sd) or sd <= 0:
            return {"action": "none", "reason": "ind_warmup"}
        lower = mid - BB_K * sd
        if not self.in_seg:
            if c <= lower:
                # 进入超跌段
                self.in_seg = True
                self.seg_start_ts = ts
                self.entry_consumed = False
                self.seg_pos = 1
            else:
                return {"action": "none", "reason": "no_seg"}
        else:
            if c > hyst_lower:
                # 段结束 (迟滞退出)
                self.in_seg = False
                self.seg_start_ts = None
                self.entry_consumed = False
                return {"action": "none", "reason": "seg_end"}
            self.seg_pos += 1

        # 段内: 入场判定 (一段一笔, 首根超阈即信号)
        if self.in_seg and not self.entry_consumed:
            feats = self._features(arr, i, self.seg_pos)
            pred = self._pred(feats)
            if pred > self.threshold:
                self.pending_entry = True  # 等下一根 open 成交
                return {"action": "pending", "reason": "entry_pred",
                        "pred": pred, "threshold": self.threshold,
                        "bar_ts": ts, "seg_pos": self.seg_pos,
                        "feats": feats}
        return {"action": "none", "reason": "in_seg" if self.in_seg
                else "no_seg", "bar_ts": ts}

    def snapshot(self) -> dict:
        return {"in_seg": self.in_seg, "pending_entry": self.pending_entry,
                "pos": self.pos, "pending_close": self.pending_close,
                "bars_held": self.bars_held,
                "history_bars": len(self.history)}

    def reset(self):
        self.in_seg = False
        self.seg_start_ts = None
        self.pending_entry = False
        self.entry_consumed = False
        self.pos = None
        self.pending_close = False
        self.bars_held = 0
        self.seg_pos = 0
        self.history = pd.DataFrame(columns=["open", "high", "low",
                                             "close", "volume"])

    def reject_open(self):
        """开仓被上层拒绝 (风控拦截): 回滚持仓, 保持本段已消费 (不再入场)

        open 动作返回时 self.pos 已设; broker 未成交时调用本方法回滚。
        """
        self.pos = None
        self.pending_entry = False
        self.pending_close = False
        self.bars_held = 0
        # entry_consumed 保留 → 本段不再触发入场 (与一段一笔语义一致)

    # ── 加载 ────────────────────────────────────────────────
    @classmethod
    def from_json(cls, path: str) -> "BB60Signal":
        with open(path) as f:
            m = json.load(f)
        coef = np.array(m["entry_model"]["coef"], dtype=float)
        thr = float(m["entry_model"]["threshold"])
        return cls(coef, thr)
