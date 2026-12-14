#!/usr/bin/env python3
"""资金流指标 (OKX 公开接口, 日频) — 选池展示 + 极端过滤

每个币取 4 项:
  - oi_chg   持仓量 1D 变化 %          (rubik open-interest-volume)
  - taker    主动买卖差 (买-卖)/(买+卖) (rubik taker-volume, 1D)
  - ls       多空账户比 (最新)          (rubik long-short-account-ratio)
  - funding  当前资金费率 %/8h          (public funding-rate)

rubik 限频约 5 req/2s, 用全局 0.55s 间隔串行; 失败返回 None, 不影响选池。
"""
import threading
import time

import requests

BASE = "https://www.okx.com/api/v5"
RUBIK_INTERVAL = 0.55

_RUBIK_LOCK = threading.Lock()
_RUBIK_LAST = [0.0]


def _rubik_get(path, params, retries=3):
    for _ in range(retries):
        with _RUBIK_LOCK:
            dt = time.time() - _RUBIK_LAST[0]
            if dt < RUBIK_INTERVAL:
                time.sleep(RUBIK_INTERVAL - dt)
            _RUBIK_LAST[0] = time.time()
        try:
            r = requests.get(BASE + path, params=params, timeout=15).json()
        except Exception:
            return None
        code = r.get("code")
        if code == "0":
            return r.get("data") or None
        if code == "50011":              # Too Many Requests
            time.sleep(1.0)
            continue
        return None
    return None


def _inst(sym):
    return sym.replace("/", "-").replace(":USDT", "-SWAP")


def oi_change(sym):
    """持仓量 1D 变化 % (正=增仓)"""
    ccy = sym.split("/")[0]
    d = _rubik_get("/rubik/stat/contracts/open-interest-volume",
                   {"ccy": ccy, "period": "1D"})
    if not d or len(d) < 2:
        return None
    try:
        a, b = float(d[0][1]), float(d[1][1])
        return (a / b - 1.0) * 100 if b > 0 else None
    except (TypeError, ValueError, IndexError):
        return None


def taker_bias(sym):
    """1D 主动买占比偏离: (买-卖)/(买+卖) × 100"""
    ccy = sym.split("/")[0]
    d = _rubik_get("/rubik/stat/taker-volume",
                   {"ccy": ccy, "instType": "CONTRACTS", "period": "1D"})
    if not d:
        return None
    try:
        b, s = float(d[0][1]), float(d[0][2])
        return (b - s) / (b + s) * 100 if b + s > 0 else None
    except (TypeError, ValueError, IndexError):
        return None


def ls_ratio(sym):
    """多空账户比 (最新日)"""
    ccy = sym.split("/")[0]
    d = _rubik_get("/rubik/stat/contracts/long-short-account-ratio",
                   {"ccy": ccy, "period": "1D"})
    if not d:
        return None
    try:
        return float(d[0][1])
    except (TypeError, ValueError, IndexError):
        return None


def funding_rate(sym):
    """当前资金费率 %/8h"""
    try:
        r = requests.get(BASE + "/public/funding-rate",
                         params={"instId": _inst(sym)}, timeout=15).json()
        d = r.get("data") or []
        return float(d[0]["fundingRate"]) * 100 if d else None
    except Exception:
        return None


def flow_tag(oi_chg, taker):
    """资金方向简写: 资+ 增量偏多 / 资- 增量偏空 / 资~ 其他"""
    if oi_chg is None or taker is None:
        return ""
    if oi_chg > 0 and taker > 0:
        return "资+"
    if oi_chg > 0 and taker < 0:
        return "资-"
    return "资~"


def collect(symbols, funding_min_interval=0.05):
    """逐个取 4 项 → {sym: {...}}; 单币失败只缺失对应字段"""
    out = {}
    for sym in symbols:
        out[sym] = {
            "oi_chg": oi_change(sym),
            "taker": taker_bias(sym),
            "ls": ls_ratio(sym),
        }
        time.sleep(funding_min_interval)
        out[sym]["funding"] = funding_rate(sym)
    for sym, v in out.items():
        v["flow_tag"] = flow_tag(v.get("oi_chg"), v.get("taker"))
    return out
