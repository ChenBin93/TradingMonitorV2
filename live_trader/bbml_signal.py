#!/usr/bin/env python3
"""BBML v1.0 实盘信号引擎 — live_trader 自包含实现 (不依赖策略包代码)

策略包 bb_ml_reversion/ 是第三方参考, 随时会更新 (V1/V2... 目录),
本模块不复用其内部函数, 只把其冻结模型参数 (models_btc.json) 当配置读入。

本模块独立实现 v1.0 策略全链路 (与 bb_ml_reversion/V1 规格一致):
  框架:   15M MA20 ± 2σ (σ=close 20根滚动std, 全部 shift1 因果滞后)
  决策:   5M close (仅已收盘 bar), 15M 指标 ffill 到 5M (取最新已收盘15M值)
  偏离段: 多 = close < mid−2σ 进, 回 mid−1.2σ 内出; 空镜像 (迟滞 1.2σ)
  入场器: 10 特征 (dev/run_len/ret5/ret20/vol_ratio/atr_bp/beta5/20/40/
          dist_support) 线性分 > 训练P90阈值 → 入场, 每段至多一笔
  出场器: 持仓中 k≥3 起, 9 特征线性分 > −10bp → 提前市价平
  自然出: 5M high/low 触及 15M 中轨 → 按 mid 限价平; 60 根超时 → 市价平
  成本:   4bp/往返 (maker) — 仅回测口径, 实盘由 broker 真实费率体现

无任何未来函数 (与 v1.0 审计一致): 所有指标 shift(1) 后才可用,
5M 决策只用已收盘 bar。

用法:
    sig = BBMLSignal.from_json("bb_ml_reversion/V1/models_btc.json")
    act = sig.on_bar({ts, open, high, low, close, volume})   # 每根已收盘 bar
    # act: {action: open/close/hold/none, side, price, reason, ...}
"""
import json
import logging
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("trader.bbml_signal")

# ── v1.0 冻结参数 (模型 json 内也有, 此处为代码级默认) ─────
BAND = 2.0          # 偏离段进入阈值 (σ)
HYST_EXIT = 1.2     # 偏离段退出阈值 (σ, 迟滞)
BB_WIN = 20         # 布林带窗口 (15M 根数)
ATR_COST = 4.0      # 成本 bp/往返 (回测口径)
MAXK = 60           # 最大持仓 (5M 根数)
ENTRY_Q = 90        # 入场器阈值分位
EXIT_TH = -10.0     # 出场器触发阈值 (bp)
MIN_TR_BARS = 3     # 出场器最早触发
ATR_ALPHA = 1 / 14  # ATR ewm
ENV_LOOKBACK = 900  # 单次重算窗口 (5M 根数 ≈ 3.1 天)


def _rolling_beta_bp(close: np.ndarray, w: int) -> np.ndarray:
    """ln(close) 在窗口 w 上的 OLS 斜率 β (bp/bar), 结果不含当前 bar。"""
    n = len(close)
    y = np.log(np.maximum(close, 1e-12))
    win = np.lib.stride_tricks.sliding_window_view(y, w)
    x = np.arange(1, w + 1, dtype=float)
    xc = x - x.mean()
    beta = (win @ xc) / float(np.sum(xc ** 2)) * 1e4
    out = np.full(n, np.nan)
    out[w - 1:] = beta
    out2 = np.full(n, np.nan)
    out2[1:] = out[:-1]
    return out2


def _ols_predict(coef: np.ndarray, x: list) -> float:
    """线性预测: coef[0] 为截距, 其余为特征系数。"""
    return float(coef[0] + np.dot(coef[1:], np.asarray(x, dtype=float)))


class BBMLSignal:
    """逐 bar 信号跟随器: 每根已收盘 5M bar 调 on_bar, 返回动作建议。

    维护内部累积 history, 每根 bar 重放整段因果计算 (窗口 ~3000 根
    时约 0.2s/根, 5M 节奏充裕)。持仓状态由本引擎跟踪, 与交易所
    broker 仓位由上层 main_bbml.py 同步。
    """

    def __init__(self, entry_models: dict, exit_model: np.ndarray):
        self.entry_models = entry_models   # {1: (coef, thr), -1: (coef, thr)}
        self.exit_model = exit_model       # 9 特征系数 (含截距)
        self.history = pd.DataFrame(columns=["open", "high", "low",
                                             "close", "volume"])
        self.pos: Optional[dict] = None    # side/entry_price/entry_ts/
        #                                    bars_held/peak_bp/seg_start
        self._consumed_seg = {}            # {side: seg_start} 同段一笔
        self.last_env = None               # 诊断

    @classmethod
    def from_json(cls, path: str) -> "BBMLSignal":
        """从策略包冻结模型 json 加载 (只读数据, 不 import 其代码)。"""
        with open(path) as f:
            m = json.load(f)
        entry_models = {
            int(k): (np.array(v["coef"], dtype=float), float(v["threshold"]))
            for k, v in m["entry_models"].items()}
        exit_model = np.array(m["exit_model"]["coef"], dtype=float)
        return cls(entry_models, exit_model)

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

    # ── 因果特征 (15M 框架 + ffill, 无未来) ─────────────────
    def _build_env(self):
        """重放 history → 全量因果环境。返回 dict 或 None (数据不足)。

        只取最近 ENV_LOOKBACK 根 5M 计算 (15M 布林带需 ~20 桶 = 100 根
        5M 的因果历史; 900 根 ≈ 3.1 天, 覆盖 15M rolling 20 与 60 根
        低点/高点窗口绰绰有余), 控制单次重算成本。
        """
        df = self.history
        if len(df) < 260:
            return None
        if len(df) > ENV_LOOKBACK:
            df = df.iloc[-ENV_LOOKBACK:]
        # 15M 重采样 (已收盘 5M bar 聚合)
        d15 = df.resample("15min").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last",
             "volume": "sum"}).dropna(subset=["close"])
        c15 = d15["close"].to_numpy()
        h15 = d15["high"].to_numpy()
        l15 = d15["low"].to_numpy()
        v15 = d15["volume"].to_numpy()
        # 15M 指标全部 shift(1): 决策时只用已收盘 15M bar
        mid = pd.Series(c15).rolling(BB_WIN).mean().shift(1).to_numpy()
        sd = pd.Series(c15).rolling(BB_WIN).std(ddof=0).shift(1).to_numpy()
        tr = np.zeros(len(c15))
        tr[1:] = np.maximum(h15[1:] - l15[1:],
                            np.maximum(np.abs(h15[1:] - c15[:-1]),
                                       np.abs(l15[1:] - c15[:-1])))
        atr = pd.Series(tr).ewm(alpha=ATR_ALPHA, adjust=False).mean().shift(1).to_numpy()
        atr_bp = atr / np.maximum(c15, 1e-9) * 1e4
        vma = pd.Series(v15).rolling(20).mean().shift(1).to_numpy()
        lo60 = pd.Series(l15).rolling(60).min().shift(1).to_numpy()
        hi60 = pd.Series(h15).rolling(60).max().shift(1).to_numpy()
        b5 = _rolling_beta_bp(c15, 5)
        b20 = _rolling_beta_bp(c15, 20)
        b40 = _rolling_beta_bp(c15, 40)
        r5 = np.full(len(c15), np.nan); r5[5:] = (c15[5:] / c15[:-5] - 1) * 1e4
        r20 = np.full(len(c15), np.nan); r20[20:] = (c15[20:] / c15[:-20] - 1) * 1e4

        # ffill 15M → 5M: 每根 5M 取"其所在15M桶之前"最新已收盘 15M 桶。
        # (5M 19:00 属 19:00 桶[19:00-19:15), 该桶未收盘, 只能取 18:45 及之前)
        ts15 = d15.index
        ts5 = df.index
        n5 = len(ts5)
        # 桶起点 (每根 5M 所在 15M 桶的起始时间); 已收盘桶 = 严格早于桶起点
        bucket0 = np.asarray(ts5.floor("15min").values, dtype="datetime64[ns]")
        idx = np.searchsorted(ts15.values.astype("datetime64[ns]"), bucket0,
                              side="left") - 1
        # idx<0: 无已收盘桶 → nan (冷启动)

        def ffill(arr15):
            out = np.full(n5, np.nan)
            valid = idx >= 0
            out[valid] = arr15[idx[valid]]
            return out

        env = {
            "c5": df["close"].to_numpy(), "h5": df["high"].to_numpy(),
            "l5": df["low"].to_numpy(), "v5": df["volume"].to_numpy(),
            "ts5": ts5, "n5": n5,
            "mid": ffill(mid), "sd": ffill(sd), "atr_bp": ffill(atr_bp),
            "vma": ffill(vma), "lo60": ffill(lo60), "hi60": ffill(hi60),
            "b5": ffill(b5), "b20": ffill(b20), "b40": ffill(b40),
            "r5": ffill(r5), "r20": ffill(r20),
        }
        dev = (env["c5"] - env["mid"]) / np.maximum(env["sd"], 1e-9)
        env["dev"] = dev
        env["in_long"] = self._seg_mask(dev, 1)
        env["in_short"] = self._seg_mask(dev, -1)
        env["seg_id_l"] = self._seg_ids(env["in_long"])
        env["seg_id_s"] = self._seg_ids(env["in_short"])
        return env

    @staticmethod
    def _seg_mask(dev: np.ndarray, direction: int) -> np.ndarray:
        """偏离段布尔掩码: 进 2σ, 出 1.2σ (迟滞)。"""
        n = len(dev)
        m = np.zeros(n, bool)
        ins = False
        for i in range(50, n):
            if not ins:
                if (direction == 1 and dev[i] < -BAND) or \
                   (direction == -1 and dev[i] > BAND):
                    ins = True
            else:
                if (direction == 1 and dev[i] > -HYST_EXIT) or \
                   (direction == -1 and dev[i] < HYST_EXIT):
                    ins = False
            m[i] = ins
        return m

    @staticmethod
    def _seg_ids(mask: np.ndarray) -> np.ndarray:
        """每根 bar 所在段起始索引 (段外 = -1)。"""
        n = len(mask)
        out = np.full(n, -1, dtype=np.int64)
        start = -1
        for i in range(n):
            if mask[i]:
                if start < 0:
                    start = i
                out[i] = start
            else:
                start = -1
        return out

    # ── 特征 ────────────────────────────────────────────────
    def _entry_feat(self, env: dict, i: int, side: int) -> Optional[list]:
        """10 特征 (v1.0 口径), i 为 5M bar 索引。"""
        seg_ids = env["seg_id_l"] if side == 1 else env["seg_id_s"]
        run_len = 0.0
        if seg_ids[i] >= 0:
            run_len = float(i - seg_ids[i] + 1)   # 段内第几根 (1-based)
        vma = env["vma"][i]
        vol_r = env["v5"][i] / vma if vma > 0 else 1.0
        atr_bp = env["atr_bp"][i]
        if side == 1:
            dist = (env["c5"][i] - env["lo60"][i]) / max(atr_bp, 1e-9)
        else:
            dist = (env["hi60"][i] - env["c5"][i]) / max(atr_bp, 1e-9)
        feats = [env["dev"][i], min(run_len, 10), env["r5"][i], env["r20"][i],
                 vol_r, atr_bp, env["b5"][i], env["b20"][i], env["b40"][i],
                 dist]
        return feats if all(np.isfinite(feats)) else None

    def _exit_feat(self, env: dict, i: int, side: int) -> Optional[list]:
        """9 特征 (v1.0 口径), 持仓中每根。"""
        sgn = 1 if side == "long" else -1
        entry = self.pos["entry_price"]
        if side == "long":
            cur = np.log(env["c5"][i] / entry) * 1e4
        else:
            cur = -np.log(env["c5"][i] / entry) * 1e4
        k = self.pos["bars_held"]
        peak = self.pos["peak_bp"]
        vma = env["vma"][i]
        vol_r = env["v5"][i] / vma if vma > 0 else 1.0
        feats = [k / MAXK, cur, peak - cur if peak > 0 else 0.0,
                 (env["c5"][i] - env["mid"][i]) / max(env["sd"][i], 1e-9) * sgn,
                 env["b5"][i] * sgn, env["b20"][i] * sgn,
                 env["r5"][i] * sgn, env["atr_bp"][i], vol_r]
        return feats if all(np.isfinite(feats)) else None

    # ── 决策 ────────────────────────────────────────────────
    def on_bar(self, bar: dict) -> dict:
        """新 5M bar 已收盘 → 动作。"""
        self.add_bar(bar)
        env = self._build_env()
        if env is None:
            return {"action": "none", "reason": "warmup"}
        n = env["n5"] - 1
        c5, h5, l5 = env["c5"], env["h5"], env["l5"]
        now = env["ts5"][n]

        # 持仓中: 先判出场
        if self.pos is not None:
            side = self.pos["side"]
            sgn = 1 if side == "long" else -1
            self.pos["bars_held"] += 1
            k = self.pos["bars_held"]
            entry = self.pos["entry_price"]
            if side == "long":
                cur = np.log(c5[n] / entry) * 1e4
            else:
                cur = -np.log(c5[n] / entry) * 1e4
            self.pos["peak_bp"] = max(self.pos["peak_bp"], cur)

            # 1) 出场器 (k≥3)
            if k >= MIN_TR_BARS:
                f = self._exit_feat(env, n, side)
                if f is not None and _ols_predict(self.exit_model, f) > EXIT_TH:
                    return self._close(env, n, "exit_model", float(c5[n]))
            # 2) 触及中轨限价 (自然出场)
            mid = env["mid"][n]
            if side == "long" and h5[n] >= mid:
                return self._close(env, n, "mid_touch", float(mid))
            if side == "short" and l5[n] <= mid:
                return self._close(env, n, "mid_touch", float(mid))
            # 3) 超时
            if k >= MAXK:
                return self._close(env, n, "timeout", float(c5[n]))
            return {"action": "hold", "side": side, "bar_ts": now}

        # 空仓: 判入场
        for side in (1, -1):
            coef, thr = self.entry_models[side]
            seg_ids = env["seg_id_l"] if side == 1 else env["seg_id_s"]
            seg_start = seg_ids[n]
            if seg_start < 0 or seg_start == self._consumed_seg.get(side):
                continue
            f = self._entry_feat(env, n, side)
            if f is None:
                continue
            if _ols_predict(coef, f) > thr:
                s = "long" if side == 1 else "short"
                act = {"action": "open", "side": s, "price": float(c5[n]),
                       "reason": "entry_model", "bar_ts": now,
                       "seg_start": int(seg_start)}
                self.pos = {"side": s, "entry_price": float(c5[n]),
                            "entry_ts": now, "bars_held": 0,
                            "peak_bp": 0.0, "seg_start": int(seg_start)}
                self._consumed_seg[side] = int(seg_start)
                return act
        return {"action": "none", "reason": "no_signal", "bar_ts": now}

    def _close(self, env: dict, n: int, reason: str, price: float) -> dict:
        """出场: 返回 close 动作并清策略侧持仓。"""
        act = {"action": "close", "side": self.pos["side"], "price": price,
               "reason": reason, "bar_ts": env["ts5"][n],
               "entry_ts": self.pos["entry_ts"],
               "entry_price": self.pos["entry_price"],
               "bars_held": self.pos["bars_held"]}
        self.pos = None
        return act

    # ── 状态 ────────────────────────────────────────────────
    def snapshot(self) -> dict:
        return {"pos": self.pos, "history_bars": len(self.history)}

    def clear(self):
        self.pos = None
        self._consumed_seg = {}

    def reject_open(self):
        """开仓信号被上层拒绝 (风控拦截): 回滚持仓, 但保持本段已消费

        引擎在返回 open 动作时已设 self.pos; 若 broker 侧未真正成交
        (风控/资金拦截), 调用本方法让引擎回到"空仓但本段不再入场"。
        """
        self.pos = None
        # _consumed_seg 保留 → 同段不会再触发入场
