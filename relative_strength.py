import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class RSResult:
    symbol: str
    rs_score: float       # -100 ~ +100, ATR归一化后的连续相对强弱评分
    rs_zscore: float      # 多窗口加权平均 z-score
    rs_rank: float        # 全币种百分位排名 (0~1)
    rs_level: str         # strong / mild_strong / neutral / mild_weak / weak


def compute_rs(
    sym_close_map: dict[str, float | None],
    sym_prev_maps: list[dict[str, float | None]],
    sym_atr_map: dict[str, float | None],
    btc_close: float | None,
    btc_prev_list: list[float | None],
    btc_atr: float | None,
    lookbacks: list[int] | None = None,
) -> dict[str, RSResult]:
    if not btc_close or btc_atr is None or btc_atr <= 0:
        return {}

    if lookbacks is None:
        lookbacks = [5]

    # 反比权重
    raw_weights = np.array([1.0 / w for w in lookbacks])
    weights = raw_weights / raw_weights.sum()

    btc_atr_pct = btc_atr / btc_close * 100 if btc_close > 0 else 1.0
    btc_roc = (btc_close - btc_prev_list[0]) / btc_prev_list[0] * 100 if btc_prev_list[0] and btc_prev_list[0] > 0 else 0
    btc_z = btc_roc / max(btc_atr_pct, 0.01)

    results = {}
    z_diffs_all = {}

    for sym, close in sym_close_map.items():
        atr = sym_atr_map.get(sym)
        if not close or not atr or atr <= 0:
            continue

        sym_atr_pct = atr / close * 100 if close > 0 else 1.0
        sym_zs = []
        for i, w in enumerate(lookbacks):
            prev_map = sym_prev_maps[i] if i < len(sym_prev_maps) else {}
            prev = prev_map.get(sym)
            if prev and prev > 0:
                sym_roc = (close - prev) / prev * 100
                sym_z = sym_roc / max(sym_atr_pct, 0.01)
                sym_zs.append(sym_z)

        if not sym_zs:
            continue

        sym_z_avg = sum(sym_zs[j] * weights[j] for j in range(min(len(sym_zs), len(weights))))
        z_diff = sym_z_avg - btc_z
        z_diffs_all[sym] = z_diff

        results[sym] = RSResult(
            symbol=sym,
            rs_score=0.0,
            rs_zscore=round(z_diff, 4),
            rs_rank=0.5,
            rs_level="neutral",
        )

    if len(z_diffs_all) < 2:
        return results

    z_vals = np.array(list(z_diffs_all.values()))

    for sym, z_diff in z_diffs_all.items():
        rank = (z_vals < z_diff).sum() / max(len(z_vals) - 1, 1)
        rank_dev = (rank - 0.5) * 2
        norm_z = np.clip(z_diff / 3.0, -1, 1)
        rs_score = round((norm_z * 0.5 + rank_dev * 0.5) * 100, 2)

        if rs_score >= 40:
            level = "strong"
        elif rs_score >= 15:
            level = "mild_strong"
        elif rs_score <= -40:
            level = "weak"
        elif rs_score <= -15:
            level = "mild_weak"
        else:
            level = "neutral"

        results[sym].rs_score = rs_score
        results[sym].rs_rank = round(float(rank), 4)
        results[sym].rs_level = level

    return results


# ── 标的层质量: 双基准相对强弱 (BTC + 等权篮子) ─────────────
DEFAULT_HORIZONS = (24, 72, 168, 336)      # 1D / 3D / 7D / 14D (1H bars)
DEFAULT_WEIGHTS = (0.4, 0.2, 0.2, 0.2)     # IBD 式: 最近一档权重翻倍


def divergence(mom_pct, asym_pct):
    """方向强度 vs 抗跌性: 区分“真强”与“只是跟涨”"""
    if mom_pct >= 60 and asym_pct >= 60:
        return "真强"
    if mom_pct >= 60 and asym_pct <= 40:
        return "跟涨"
    if asym_pct >= 60 and mom_pct <= 40:
        return "抗跌"
    if mom_pct <= 40 and asym_pct <= 40:
        return "双弱"
    return "中性"


def _hret(c, h):
    if len(c) <= h:
        return np.nan
    prev = c[-1 - h]
    if not np.isfinite(prev) or prev <= 0:
        return np.nan
    return float(c[-1] / prev - 1.0)


def _weighted_excess(c, bench_c, horizons, weights):
    """多周期加权超额收益; 缺失周期按剩余权重归一"""
    num = den = 0.0
    for h, w in zip(horizons, weights):
        rs, rb = _hret(c, h), _hret(bench_c, h)
        if not (np.isfinite(rs) and np.isfinite(rb)):
            continue
        num += w * (rs - rb)
        den += w
    if den <= 0:
        return np.nan
    return num / den


def _resid_and_capture(c, bench_c, window=168):
    """残差动量 (剥离 beta) + 上下捕获率"""
    n = min(len(c), len(bench_c), window + 1)
    if n < 40:
        return np.nan, np.nan, np.nan, np.nan
    cs = np.asarray(c[-n:], float)
    cb = np.asarray(bench_c[-n:], float)
    rs = np.diff(cs) / cs[:-1]
    rb = np.diff(cb) / cb[:-1]
    ok = np.isfinite(rs) & np.isfinite(rb)
    rs, rb = rs[ok], rb[ok]
    if len(rs) < 30:
        return np.nan, np.nan, np.nan, np.nan
    var = float(np.var(rb))
    beta = float(np.cov(rs, rb, bias=True)[0, 1] / var) if var > 0 else 1.0
    resid = rs - beta * rb
    sd = float(np.std(resid))
    # t 统计量式归一: 均值漂移相对残差波动的显著性
    resid_mom = (float(np.mean(resid) * np.sqrt(len(resid)) / sd)
                 if sd > 1e-12 else 0.0)
    up = rb > 0
    dn = rb < 0
    up_cap = (float(np.mean(rs[up]) / np.mean(rb[up]))
              if up.sum() >= 5 and abs(np.mean(rb[up])) > 1e-12 else np.nan)
    dn_cap = (float(np.mean(rs[dn]) / np.mean(rb[dn]))
              if dn.sum() >= 5 and abs(np.mean(rb[dn])) > 1e-12 else np.nan)
    return resid_mom, up_cap, dn_cap, beta


def compute_market_rs(closes, bench="BTC/USDT:USDT",
                      horizons=DEFAULT_HORIZONS, weights=DEFAULT_WEIGHTS,
                      resid_window=168, asym_window=168, vol_window=168,
                      min_cols=5):
    """波动归一的双基准相对强弱

    所有收益先除以标的自身波动 (z = 收益 / (σ·√h)), 再比较:
      - 对基准: 多周期加权超额 z              → mom_pct (方向强度)
      - 对同类等权篮子: 上下捕获率差 (z 计)   → asym_pct (抗跌性)
    这样同样跟随大盘时, 高波动标的不会仅因绝对涨幅大而排前。
    另附残差动量 resid_pct (不进 dir_score)。

    closes: {symbol: pd.Series(close, index=timestamp)}
    """
    if not closes:
        return {}
    mat = pd.DataFrame(closes).sort_index().tail(900).ffill(limit=2)
    mat = mat.dropna(axis=1, thresh=max(200, len(mat) // 2))
    if mat.shape[1] < min_cols or bench not in mat.columns:
        return {}
    rets = mat.pct_change()
    vol = rets.rolling(vol_window, min_periods=max(20, vol_window // 3)).std()
    vol = vol.replace(0, np.nan)
    btc = mat[bench]
    bvol = vol[bench]

    # ① 波动归一超额 (z 单位); 历史不足的周期按剩余权重归一
    num = None
    den = None
    for h, w in zip(horizons, weights):
        rz = (mat / mat.shift(h) - 1.0).div(vol * np.sqrt(h))
        bz = (btc / btc.shift(h) - 1.0) / (bvol * np.sqrt(h))
        e = rz.sub(bz, axis=0)
        valid = e.notna().astype(float) * w
        num = e.fillna(0.0) * w if num is None else num + e.fillna(0.0) * w
        den = valid if den is None else den + valid
    excess = num.div(den.replace(0, np.nan))
    mom_pct = excess.rank(axis=1, pct=True) * 100.0

    # ② 上下捕获 (自身波动单位): 高波动不会天然 up/down 都更高
    z = rets.div(vol)
    zb = z[bench]
    up = rets[bench] > 0
    dn = rets[bench] < 0
    up_cap = (z.where(up, 0.0).rolling(asym_window).sum()
              .div(zb.where(up, 0.0).rolling(asym_window).sum(), axis=0))
    dn_cap = (z.where(dn, 0.0).rolling(asym_window).sum()
              .div(zb.where(dn, 0.0).rolling(asym_window).sum(), axis=0))
    asym = up_cap - dn_cap
    asym_pct = asym.rank(axis=1, pct=True) * 100.0

    # ③ 残差动量 (剥离 beta, 仅展示/备用)
    btc_v = btc.to_numpy(float)
    raw = {}
    for sym in mat.columns:
        c = mat[sym].to_numpy(float)
        if np.isfinite(c).sum() < min(len(c), 400):
            continue
        resid, _up, _dn, beta = _resid_and_capture(c, btc_v, resid_window)
        raw[sym] = {"resid": resid, "beta": beta}
    if len(raw) < min_cols:
        return {}

    last_mom = mom_pct.iloc[-1]
    last_asym = asym_pct.iloc[-1]
    last_up = up_cap.iloc[-1]
    last_dn = dn_cap.iloc[-1]

    def _rank_last(series):
        vals = series.dropna()
        return {s: 100.0 * float((vals < vals[s]).sum())
                / max(len(vals) - 1, 1) for s in vals.index}

    p_mom = _rank_last(last_mom)
    p_asym = _rank_last(last_asym)
    p_res = {s: 100.0 * float((np.array([v["resid"] for v in raw.values()
                                         if np.isfinite(v["resid"])])
                               < v["resid"]).sum())
             / max(sum(1 for x in raw.values()
                       if np.isfinite(x["resid"])) - 1, 1)
             for s, v in raw.items() if np.isfinite(v["resid"])}

    out = {}
    for sym, v in raw.items():
        if sym not in p_mom or sym not in p_asym:
            continue
        out[sym] = {
            "mom_pct": round(p_mom[sym], 1),
            "resid_pct": round(p_res.get(sym, np.nan), 1)
            if sym in p_res else None,
            "asym_pct": round(p_asym[sym], 1),
            "excess": (round(float(excess.iloc[-1][sym]), 3)
                       if np.isfinite(excess.iloc[-1][sym]) else None),
            "resid": round(float(v["resid"]), 2)
            if np.isfinite(v["resid"]) else None,
            "beta": round(float(v["beta"]), 2)
            if np.isfinite(v["beta"]) else None,
            "up": round(float(last_up[sym]), 2)
            if np.isfinite(last_up[sym]) else None,
            "down": round(float(last_dn[sym]), 2)
            if np.isfinite(last_dn[sym]) else None,
            "asym": round(float(asym.iloc[-1][sym]), 3)
            if np.isfinite(asym.iloc[-1][sym]) else None,
            "div": divergence(p_mom[sym], p_asym[sym]),
        }
    return out


# 资产分类: 相对强弱只在同类内比较 (币 vs BTC, 股 vs SPY, 金属 vs XAU)
METAL_SYMBOLS = {"XAU", "XAG", "XPT", "XPD", "XCU"}
COMMODITY_SYMBOLS = {"CL", "BZ", "NG", "GC", "SI", "HG", "PL", "PA",
                     "ZC", "ZS", "ZW", "KC", "SB", "CT", "LE", "HE"}
EQUITY_SYMBOLS = {
    "NVDA", "TSLA", "QQQ", "SPY", "INTC", "MU", "AMD", "GOOGL", "RKLB",
    "ORCL", "WDC", "AAPL", "MRVL", "TSM", "HOOD", "PLTR", "META", "MSFT",
    "AMZN", "EWY", "NFLX", "COIN", "MSTR",
    # 代币化股票 / ETF (OKX 上以 USDT 永续形式出现)
    "ANTHROPIC", "SPCX", "KORU", "SKHYNIX", "SNDK", "SOXL", "SOXS",
    "TQQQ", "SQQQ", "IWM", "DIA", "ARKK", "OPENAI", "SPACEX",
    "MSTU", "MSTX", "BMNR", "CONL", "BITX", "ETHU", "ETHD", "SOLT", "SOLX",
}
DEFAULT_BENCH = {"crypto": "BTC/USDT:USDT",
                 "equity": "SPY/USDT:USDT",
                 "metal": "XAU/USDT:USDT"}


def asset_class(symbol):
    ticker = str(symbol).split("/")[0].split(":")[0].upper()
    if ticker in METAL_SYMBOLS:
        return "metal"
    if ticker in COMMODITY_SYMBOLS:
        return "commodity"
    if ticker in EQUITY_SYMBOLS:
        return "equity"
    return "crypto"


def compute_rs_groups(closes, benches=None, min_cols=3, **kwargs):
    """按资产类别分别计算相对强弱, 再合并"""
    groups = {}
    for sym in closes:
        groups.setdefault(asset_class(sym), []).append(sym)
    out = {}
    for grp, syms in groups.items():
        sub = {s: closes[s] for s in syms}
        bench = (benches or {}).get(grp) or DEFAULT_BENCH.get(grp)
        if bench not in sub:
            bench = next(iter(sub))
        out.update(compute_market_rs(
            sub, bench=bench, min_cols=min(min_cols, len(sub)), **kwargs))
    return out


def direction_score(rs, bias):
    """方向对齐的标的质量 (0-100)

    多头 = 0.5*mom + 0.5*asym          (比大盘强 + 抗跌)
    空头 = 0.35*(100-mom) + 0.65*(100-asym)  (比大盘弱 + 跌得更狠)
    """
    if not rs or bias not in ("long", "short"):
        return None
    mom = rs.get("mom_pct")
    asym = rs.get("asym_pct")
    if mom is None or asym is None:
        return None
    if bias == "long":
        return round(0.5 * float(mom) + 0.5 * float(asym), 1)
    return round(0.35 * (100.0 - float(mom))
                 + 0.65 * (100.0 - float(asym)), 1)


def verdict(score):
    if score is None:
        return ""
    if score >= 60:
        return "有利"
    if score <= 40:
        return "不利"
    return "中性"


def select_universe(rs_map, long_n=20, short_n=20, exclude=(), veto=None):
    """按方向质量选每日候选池

    多头池 = long_quality 前 N; 空头池 = short_quality 前 N。
    两侧重叠时归到分数更高的一侧, 再从排名补位。
    返回 {"long": set, "short": set}
    """
    items = []
    skip = set(exclude or ())
    veto = veto or {}
    vlong = set(veto.get("long") or ())
    vshort = set(veto.get("short") or ())
    for sym, rs in (rs_map or {}).items():
        if sym in skip:
            continue
        lq = direction_score(rs, "long")
        sq = direction_score(rs, "short")
        if sym in vlong:                 # 资金/板块对该方向不利
            lq = None
        if sym in vshort:
            sq = None
        if lq is None and sq is None:
            continue
        items.append((sym, lq, sq))
    if not items:
        return {"long": set(), "short": set()}
    long_rank = sorted([x for x in items if x[1] is not None],
                       key=lambda x: -x[1])
    short_rank = sorted([x for x in items if x[2] is not None],
                        key=lambda x: -x[2])
    lset = {x[0] for x in long_rank[:long_n]}
    sset = {x[0] for x in short_rank[:short_n]}
    scores = {s: (lq, sq) for s, lq, sq in items}
    for sym in list(lset & sset):
        lq, sq = scores[sym]
        if sq is None:
            sset.discard(sym)
        elif lq is None:
            lset.discard(sym)
        elif lq >= sq:
            sset.discard(sym)
        else:
            lset.discard(sym)
    for sym, lq, sq in long_rank:
        if len(lset) >= long_n:
            break
        if sym in lset or sym in sset:
            continue
        lset.add(sym)
    for sym, lq, sq in short_rank:
        if len(sset) >= short_n:
            break
        if sym in lset or sym in sset:
            continue
        sset.add(sym)
    return {"long": lset, "short": sset}
