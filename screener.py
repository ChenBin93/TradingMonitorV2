#!/usr/bin/env python3
"""每日全市场 RS 选池 (OKX USDT 永续, 仅币)

流程:
  1. 取 OKX USDT 永续按 24h 成交额前 N (默认 250), 排除股票/金属代币,
     并剔除 24h 成交额 < min_turnover 的合约 (流动性差 → 分钟级跳空)
  2. 5m 空心 bar 占比 > max_5m_empty 剔除 (成交量稀薄 → 分钟级跳空)
  3. 每个标的拉 300 根 1H 收盘 (约 12 天), 1H 覆盖率 < min_bars_coverage 剔除
  4. 波动归一 RS: 对 BTC 超额 + 对同类等权篮子抗跌
  5. 选多头/空头各 20, 写入 data/universe.json (每天一次)

限速: OKX 行情接口约 20 次/秒, 内部节流 0.05s/次。
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

from relative_strength import compute_rs_groups, select_universe, asset_class
import flow as flow_mod
import sectors as sectors_mod

POOL_PATH = os.path.join("data", "universe.json")

_RATE_LOCK = threading.Lock()
_RATE_LAST = [0.0]


def _throttle(min_interval=0.05):
    with _RATE_LOCK:
        dt = time.time() - _RATE_LAST[0]
        if dt < min_interval:
            time.sleep(min_interval - dt)
        _RATE_LAST[0] = time.time()


def all_candidates(okx, n=250, min_turnover=0.0, stats=None):
    """按成交额取前 N 个 USDT 永续, 只留币; 低于 min_turnover 剔除"""
    if hasattr(okx, "get_top_markets"):
        markets = okx.get_top_markets(n)
    else:                                   # 兼容旧接口 (无成交额)
        markets = [(s, None) for s in okx.get_top_symbols(n)]
    out, illiquid, noncrypto = [], 0, 0
    for sym, vol in markets:
        if asset_class(sym) != "crypto":
            noncrypto += 1
            continue
        if min_turnover > 0 and vol is not None and vol < min_turnover:
            illiquid += 1
            continue
        out.append(sym)
    if "BTC/USDT:USDT" not in out:          # 基准必须保留
        out.append("BTC/USDT:USDT")
    if stats is not None:
        stats.update(top_n=len(markets), dropped_turnover=illiquid,
                     dropped_noncrypto=noncrypto)
    return out


def fetch_activity(okx, symbols, limit=300, workers=6):
    """5m 空心 bar 占比 (high==low 或 volume==0) → {symbol: ratio}

    OKX 对无成交的分钟也会补一根平盘 bar, 所以缺 bar 检查抓不到
    "分钟级跳空/不连续"; 空心 bar 占比才是流动性稀薄的直接代理。
    """
    out = {}

    def _one(sym):
        try:
            _throttle()
            bars = okx.fetch_ohlcv(sym, "5m", limit)
            if len(bars) < 100:
                return None
            empty = sum(1 for b in bars
                        if b["high"] == b["low"] or not b["volume"])
            return sym, empty / len(bars)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one, symbols):
            if r is not None:
                out[r[0]] = r[1]
    return out


def filter_active(okx, symbols, max_empty, workers=6):
    """剔除 5m 空心 bar 占比 > max_empty 的标的 → (keep, dropped)"""
    if max_empty <= 0:
        return list(symbols), 0
    act = fetch_activity(okx, symbols, 300, workers)
    keep = [s for s in symbols if act.get(s, 0.0) <= max_empty]
    return keep, len(symbols) - len(keep)


def _coverage(idx):
    """时间戳覆盖率 = 实际根数 / 按中位间隔应有的根数"""
    if len(idx) < 2:
        return 0.0
    step = pd.Series(idx).diff().median()
    if step is None or step <= pd.Timedelta(0):
        return 0.0
    expected = int(round((idx[-1] - idx[0]) / step)) + 1
    return len(idx) / expected if expected > 0 else 0.0


def fetch_closes(okx, symbols, limit=300, workers=6, min_coverage=0.0,
                 stats=None):
    """并发拉 1H 收盘 → {symbol: Series}; 覆盖率不足的标的剔除"""
    out = {}
    lock = threading.Lock()

    def _bump(key):
        if stats is not None:
            with lock:
                stats[key] = stats.get(key, 0) + 1

    def _one(sym):
        try:
            _throttle()
            bars = okx.fetch_ohlcv(sym, "1h", limit)
            if len(bars) < 200:
                _bump("too_short")
                return None
            idx = pd.DatetimeIndex([b["timestamp"] for b in bars])
            if min_coverage > 0 and _coverage(idx) < min_coverage:
                _bump("gap")
                return None
            return sym, pd.Series([b["close"] for b in bars], index=idx)
        except Exception:
            _bump("error")
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one, symbols):
            if r is not None:
                out[r[0]] = r[1]
    return out


REF_SYMBOLS = {"btc": "BTC/USDT:USDT", "spy": "SPY/USDT:USDT"}


def spot_bases(okx):
    """OKX 有 USDT 现货的币种 — 代币化股票/商品只有永续, 没有现货"""
    try:
        return okx.get_spot_bases()
    except Exception:
        return set()


def corr_to(closes, sym, ref_tag):
    r = closes.get(sym)
    b = closes.get(REF_SYMBOLS[ref_tag])
    if r is None or b is None:
        return None
    j = pd.concat([r.pct_change(), b.pct_change()], axis=1).dropna()
    if len(j) < 100:
        return None
    return float(j.corr().iloc[0, 1])


def classify_crypto(closes, sym, spots):
    """显式名单 → 现货存在 → 与 BTC 相关性

    代币化股票在 OKX 只有永续、没有 USDT 现货, 且与 BTC 相关性低。
    """
    base = sym.split("/")[0]
    if asset_class(sym) != "crypto":
        return "other"
    if base in spots:
        return "crypto"
    cb = corr_to(closes, sym, "btc")
    cs = corr_to(closes, sym, "spy")
    # 与 SPY 更同步 → 股票/ETF (即使 BTC 相关性也不低)
    if cs is not None and cs > (cb or 0.0) + 0.05:
        return "other"
    if cb is not None and cb >= 0.6:
        return "crypto"
    return "other"


def screen(okx, config):
    """执行一次全市场筛选, 返回池子 dict"""
    cfg = (config or {}).get("universe") or {}
    n = int(cfg.get("scan_n", 250))
    bench = cfg.get("bench", "BTC/USDT:USDT")
    min_turnover = float(cfg.get("min_turnover", 0) or 0)
    min_cov = float(cfg.get("min_bars_coverage", 0) or 0)
    max_empty = float(cfg.get("max_5m_empty", 0) or 0)
    stats = {}
    syms = all_candidates(okx, n, min_turnover, stats)
    extra = set(cfg.get("exclude") or [])
    syms = [s for s in syms if s not in extra]
    # 5m 空心 bar 过多 → 剔除
    syms, dropped_empty = filter_active(
        okx, syms, max_empty, int(cfg.get("workers", 6)))
    for ref in REF_SYMBOLS.values():
        if ref not in syms and ref != bench:
            syms.append(ref)
    cstats = {}
    closes = fetch_closes(okx, syms, int(cfg.get("bars", 300)),
                          int(cfg.get("workers", 6)),
                          min_coverage=min_cov, stats=cstats)
    if not closes:
        raise RuntimeError("screener: no closes fetched")
    # 只保留币: 显式名单 + 相关性分类
    spots = spot_bases(okx)
    crypto = {s: c for s, c in closes.items()
              if classify_crypto(closes, s, spots) == "crypto"}
    if bench in closes:
        crypto[bench] = closes[bench]
    # 板块共振 + 资金流 (阶段1: 展示; 阶段2: 极端值 veto)
    sec_cfg = (config or {}).get("sectors") or {}
    flw_cfg = (config or {}).get("flow") or {}
    sec_meta, flow_meta, veto = {}, {}, {"long": set(), "short": set()}
    if sec_cfg.get("enabled", True):
        try:
            sec_meta = sectors_mod.compute(
                crypto, sectors_mod.load_map(
                    sec_cfg.get("file", sectors_mod.DEFAULT_PATH)))
        except Exception as e:
            logger.warning(f"sectors: {e}")
    if flw_cfg.get("enabled", True):
        try:
            flow_meta = flow_mod.collect(list(crypto))
        except Exception as e:
            logger.warning(f"flow: {e}")
    max_f = float(flw_cfg.get("max_funding", 0.05))
    max_ls = float(flw_cfg.get("max_ls", 3.0))
    min_ls = float(flw_cfg.get("min_ls", 0.5))
    veto_z = float(flw_cfg.get("sector_veto_z", 1.0))
    for sym in crypto:
        f = flow_meta.get(sym) or {}
        sec = sec_meta.get(sym) or {}
        fr, ls = f.get("funding"), f.get("ls")
        if fr is not None:
            if fr > max_f:
                veto["long"].add(sym)
            if fr < -max_f:
                veto["short"].add(sym)
        if ls is not None:
            if ls > max_ls:
                veto["long"].add(sym)
            if ls < min_ls:
                veto["short"].add(sym)
        smom = sec.get("sector_mom")
        if smom is not None and int(sec.get("sector_n") or 0) >= 3:
            if smom < -veto_z:
                veto["long"].add(sym)
            if smom > veto_z:
                veto["short"].add(sym)
    min_n = int(cfg.get("min_crypto", 60))
    if len(crypto) < min_n:
        raise RuntimeError(
            f"screener: too few crypto ({len(crypto)} < {min_n}) "
            f"— 可能是接口限流, 保留旧池")
    rs = compute_rs_groups(crypto, benches={"crypto": bench})
    pools = select_universe(rs, int(cfg.get("long_n", 20)),
                            int(cfg.get("short_n", 20)),
                            exclude={bench, *extra}, veto=veto)
    selected = set(pools["long"]) | set(pools["short"])
    meta = {}
    for sym in selected:
        m = {**(sec_meta.get(sym) or {}), **(flow_meta.get(sym) or {})}
        if m:
            meta[sym] = m
    return {
        "date": datetime.utcnow().strftime("%Y-%m-%d"),
        "long": sorted(pools["long"]),
        "short": sorted(pools["short"]),
        "scanned": len(rs),
        "meta": meta,
        "filters": {
            "min_turnover": min_turnover,
            "min_bars_coverage": min_cov,
            "max_5m_empty": max_empty,
            "top_n": stats.get("top_n"),
            "dropped_turnover": stats.get("dropped_turnover", 0),
            "dropped_empty": dropped_empty,
            "dropped_noncrypto": stats.get("dropped_noncrypto", 0),
            "veto_long": len(veto["long"]),
            "veto_short": len(veto["short"]),
            "sectors": bool(sec_meta),
            "flow": bool(flow_meta),
            "dropped_gap": cstats.get("gap", 0),
            "dropped_short": cstats.get("too_short", 0),
            "dropped_error": cstats.get("error", 0),
        },
        "generated_at": datetime.utcnow().isoformat(timespec="seconds"),
    }


def save_pool(pool, path=POOL_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_pool(path=POOL_PATH):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def pool_symbols(pool):
    if not pool:
        return []
    return sorted(set(pool.get("long") or []) | set(pool.get("short") or []))
