#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""[学习级] C87 资金流能否预测后续价格 (2026-12-14)

问题:
  OKX 的资金流指标 (taker 买卖差 / OI 变化 / 多空账户比 / 资金费率)
  能否预测未来 1D / 3D 的横截面收益?

数据:
  - 标的: 当日流动池候选 (成交额≥2M), 含存活偏差
  - 价格: OKX 日线 (公开接口)
  - 资金流: OKX rubik (taker 72 天 / OI 180 天 / 多空比 180 天)
  - 资金费率: public/funding-rate-history (约 33 天)
  - 板块: data/sectors.json, 3D 波动归一横截面动量

方法:
  - 信号用第 t 日已收盘数据, 收益从第 t 日收盘算 (无未来函数)
  - 特征: taker / oi_chg / trend_flow=sign(3D过去收益)×oi_chg /
          ls / funding / sector_mom / confirm_flow
  - 标签: 未来 1D/3D 收益, 按过去 30 日波动归一并横截面排名
  - 统计: 每日 Spearman IC → 均值/t/p (日内置换 1000 次) + 五分位

限制:
  - 存活偏差 (只含当前还活着的币), 历史仅 2-6 个月
  - 无成本 / 无 GBM; 只能作探索性参考

运行: python3 research/studies/c87_flow_predictive.py [--dev]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import flow as flow_mod                             # noqa: E402
import sectors as sectors_mod                       # noqa: E402
import screener                                     # noqa: E402
from okx import OKXClient                           # noqa: E402

P = {"limit": 250, "min_turnover": 2e6, "min_bars": 120,
     "warmup": 30, "vol_win": 30, "horizons": (1, 3),
     "dev_symbols": 20, "perm": 500}

BASE = "https://www.okx.com/api/v5"


def inst_of(sym):
    return sym.replace("/", "-").replace(":USDT", "-SWAP")


def daily_closes(sym, limit=200):
    try:
        r = requests.get(f"{BASE}/market/candles",
                         params={"instId": inst_of(sym), "bar": "1D",
                                 "limit": str(limit)}, timeout=15).json()
        rows = [b for b in (r.get("data") or []) if len(b) > 8 and b[8] == "1"]
        if not rows:
            return None
        rows = list(reversed(rows))
        idx = pd.DatetimeIndex(pd.to_datetime(
            [int(b[0]) for b in rows], unit="ms")).normalize()
        return pd.Series([float(b[4]) for b in rows], index=idx).sort_index()
    except Exception:
        return None


def funding_history(sym, limit=100):
    try:
        r = requests.get(f"{BASE}/public/funding-rate-history",
                         params={"instId": inst_of(sym), "limit": str(limit)},
                         timeout=15).json()
        rows = r.get("data") or []
        if not rows:
            return None
        s = pd.Series(
            [float(x["fundingRate"]) for x in rows],
            index=pd.DatetimeIndex(pd.to_datetime(
                [int(x["fundingTime"]) for x in rows], unit="ms")).normalize())
        return s.groupby(level=0).mean().sort_index()
    except Exception:
        return None


def rubik_series(path, ccy, col, params=None):
    p = {"ccy": ccy, "period": "1D"}
    if params:
        p.update(params)
    d = flow_mod._rubik_get(path, p)
    if not d:
        return None
    try:
        rows = list(reversed(d))
        idx = pd.DatetimeIndex(pd.to_datetime(
            [int(r[0]) for r in rows], unit="ms")).normalize()
        return pd.Series([float(r[col]) for r in rows], index=idx)
    except Exception:
        return None


def load_symbol(sym):
    close = daily_closes(sym)
    if close is None or len(close) < P["min_bars"]:
        return None
    ccy = sym.split("/")[0]
    oi = rubik_series("/rubik/stat/contracts/open-interest-volume", ccy, 1)
    tv = rubik_series("/rubik/stat/taker-volume", ccy, 1,
                      {"instType": "CONTRACTS"})
    sv = rubik_series("/rubik/stat/taker-volume", ccy, 2,
                      {"instType": "CONTRACTS"})
    ls = rubik_series("/rubik/stat/contracts/long-short-account-ratio",
                      ccy, 1)
    fund = funding_history(sym)
    df = pd.DataFrame({"close": close})
    if oi is not None:
        df["oi"] = oi
    if tv is not None and sv is not None:
        df["taker"] = (tv - sv) / (tv + sv) * 100
    if ls is not None:
        df["ls"] = ls
    if fund is not None:
        df["funding"] = fund * 100
    return df


def build_panel(data, sector_map):
    """{sym: DataFrame} → 长表 (date, sym, feature..., fwd1, fwd3)"""
    recs = []
    for sym, df in data.items():
        d = df.copy()
        if "oi" in d:
            d["oi_chg"] = d["oi"].pct_change() * 100
        r = np.log(d["close"]).diff()
        d["ret3"] = d["close"] / d["close"].shift(3) - 1
        d["sig"] = r.rolling(P["vol_win"]).std()
        for h in P["horizons"]:
            fwd = d["close"].shift(-h) / d["close"] - 1
            d[f"fwd{h}"] = fwd / (d["sig"] * np.sqrt(h))
        if "oi_chg" in d:
            d["trend_flow"] = np.sign(d["ret3"]) * d["oi_chg"]
        if "taker" in d:
            d["confirm_flow"] = np.where(
                (d["taker"] > 0) & (d["ret3"] > 0), 1,
                np.where((d["taker"] < 0) & (d["ret3"] < 0), -1, 0))
        # 3D 波动归一收益 (板块用)
        d["z3"] = d["ret3"] / (d["sig"] * np.sqrt(3))
        d["sym"] = sym
        recs.append(d.reset_index().rename(columns={"index": "date"}))
    if not recs:
        return pd.DataFrame()
    panel = pd.concat(recs, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    # 板块动量 (含自身; 板块成员≥3)
    sec = {}
    for date, g in panel.groupby("date"):
        closes = {s.split("/")[0]: None for s in g["sym"]}
        zmap = dict(zip(g["sym"], g["z3"]))
        groups = {}
        for sym, z in zmap.items():
            s = sector_map.get(sym.split("/")[0])
            if s and np.isfinite(z):
                groups.setdefault(s, []).append(z)
        mom = {s: float(np.mean(v)) for s, v in groups.items()
               if len(v) >= 3}
        for sym in g["sym"]:
            s = sector_map.get(sym.split("/")[0])
            sec[(date, sym)] = mom.get(s)
    panel["sector_mom"] = [sec.get((d, s))
                           for d, s in zip(panel["date"], panel["sym"])]
    return panel


def spearman(x, y):
    x = pd.Series(x).rank().to_numpy()
    y = pd.Series(y).rank().to_numpy()
    if len(x) < 8 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def eval_feature(panel, feat, h, rng):
    sub = panel[["date", feat, f"fwd{h}"]].dropna()
    xs, ys, days = [], [], []
    for date, g in sub.groupby("date"):
        if len(g) < 10:
            continue
        x = g[feat].to_numpy(float)
        y = g[f"fwd{h}"].to_numpy(float)
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        xr = pd.Series(x).rank().to_numpy()
        yr = pd.Series(y).rank().to_numpy()
        xs.append((xr - xr.mean()) / xr.std())
        ys.append((yr - yr.mean()) / yr.std())
        days.append(date)
    if len(days) < 10:
        return None
    ic = np.array([float(np.mean(x * y)) for x, y in zip(xs, ys)])
    mean_ic = float(ic.mean())
    t = mean_ic / (ic.std(ddof=1) / np.sqrt(len(ic)))
    # 日内置换 null: 每个置换迭代, 每天独立打乱标签后取平均 IC
    null = np.zeros(P["perm"])
    for x, y in zip(xs, ys):
        n = len(y)
        idx = rng.random((P["perm"], n)).argsort(axis=1)
        null += (y[idx] @ x) / n
    null /= len(xs)
    pval = float((np.abs(null) >= abs(mean_ic)).mean())
    # 五分位
    qs = []
    for i in range(5):
        vals = []
        for x, y in zip(xs, ys):
            n = len(x)
            lo, hi = i * n // 5, (i + 1) * n // 5
            order = np.argsort(x)
            if hi > lo:
                vals.append(y[order[lo:hi]].mean())
        qs.append(float(np.mean(vals)) if vals else np.nan)
    return {
        "feat": feat, "h": h, "days": len(ic), "ic": mean_ic, "t": float(t),
        "p": pval, "q": qs,
    }


def main():
    dev = "--dev" in sys.argv
    min_turnover = P["min_turnover"]
    for a in sys.argv:
        if a.startswith("--min-turnover="):
            min_turnover = float(a.split("=", 1)[1])
    okx = OKXClient()
    mk = okx.get_top_markets(P["limit"])
    syms = [s for s, v in mk if screener.asset_class(s) == "crypto"
            and v >= min_turnover]
    if dev:
        syms = syms[:P["dev_symbols"]]
    print(f"# C87 资金流预测力 {'DEV' if dev else 'FULL'} | 候选={len(syms)}"
          f" | 成交额≥{min_turnover/1e6:.0f}M", flush=True)
    data = {}
    for i, sym in enumerate(syms, 1):
        d = load_symbol(sym)
        if d is not None:
            data[sym] = d
        if i % 20 == 0:
            print(f"  loaded {i}/{len(syms)}", file=sys.stderr)
    print(f"# 有效标的={len(data)}")

    sector_map = sectors_mod.load_map()
    panel = build_panel(data, sector_map)
    if not panel.empty:
        panel = panel.replace([np.inf, -np.inf], np.nan)
    if panel.empty:
        print("no data")
        return
    print(f"# 面板行数={len(panel)} 日期={panel['date'].min().date()}"
          f"~{panel['date'].max().date()}")

    feats = [f for f in ("taker", "oi_chg", "trend_flow", "ls", "funding",
                         "sector_mom", "confirm_flow") if f in panel]
    rng = np.random.default_rng(42)
    print(f"\n{'feature':13s} {'h':>2s} {'days':>4s} {'IC':>7s} "
          f"{'t':>6s} {'p':>6s}  Q1      Q2      Q3      Q4      Q5    Q5-Q1")
    for feat in feats:
        for h in P["horizons"]:
            r = eval_feature(panel, feat, h, rng)
            if not r:
                print(f"{feat:13s} {h:2d}  n<10")
                continue
            q = r["q"]
            spread = q[4] - q[0]
            print(f"{feat:13s} {h:2d} {r['days']:4d} {r['ic']:+.3f} "
                  f"{r['t']:+6.2f} {r['p']:6.3f}  "
                  + "  ".join(f"{v:+.3f}" for v in q)
                  + f"  {spread:+.3f}")


if __name__ == "__main__":
    main()
