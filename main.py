import asyncio
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import yaml
from loguru import logger

from okx import OKXClient, KlineCache, Candle
from indicators import compute as compute_indicators
from signals import SIGNALS, SignalState, get_direction, get_regime, is_compressing, check_warnings, check_brewing
from notify import Feishu
from chart import make_chart
from chart_ladder import make_ladder_panel, _collect_events, _px
from utils import setup_logging, start_health_server, fmt_price
from support_resistance import find_swing_levels, find_recent_extremes, get_nearest_levels
from volume_profile import compute_volume_profile, get_nearest_nodes, vp_events
from market_state import compute_market_state, scene_of, SCENE_WR, SCENE_BOOST
from relative_strength import (compute_rs, compute_rs_groups,
                               direction_score, select_universe,
                               verdict as rs_verdict)
from smc import analyze as smc_analyze
from level_model import (swing_levels, reaction_zones, time_levels,
                         merge_swing_ob)
from bias_model import background as compute_background
import fib as fib_mod
from setup_model import (from_levels as setup_levels,
                         from_smc as setup_smc,
                         select as select_setup,
                         filter_warns as filter_setup_warns,
                         score as score_setup,
                         rr_ratio)
import market_structure

BJ_TZ = timezone(timedelta(hours=8))

# 背景层显示映射 (图表/推送用)
_TREND_CN = {"up": "↑", "down": "↓", "range": "↔"}
_BIAS_CN = {"long": "多", "short": "空", "neutral": "中性"}
_DEC_CN = {"1H_continuation": "顺1H",
           "HTF_watch": "观察高周期",
           "HTF_aligned": "顺高周期(已同向)",
           "HTF_reversal_confirmed": "顺高周期(反转确认)",
           "HTF_zone_broken": "区域失效·回1H"}
_ZONE_STATE_CN = {"inside": "内", "approaching": "接近",
                  "broken": "破", "outside": "外"}
def _eta_bars(mz):
    """粗估到目标所需根数: 0.9×d²+1, d=距离/ATR (c72, 5M/1H/4H 同曲线)"""
    try:
        a = float(mz.get("eta_atr") or mz.get("atr") or 0)
        d = abs(float(mz["target"]) - float(mz["price"]))
    except (KeyError, TypeError, ValueError):
        return None
    if a <= 0:
        return None
    k = d / a
    return max(1, int(round(0.9 * k * k + 1.0)))


_TF_HOURS = {"5M": 1 / 12, "15M": 0.25, "1H": 1.0, "4H": 4.0, "日线": 24.0}
SWING_ATR = 2.5   # c74: 一个典型波段约 2.5 ATR


def _swings(mz):
    """目标距离相当于几个典型波段"""
    try:
        a = float(mz.get("eta_atr") or mz.get("atr") or 0)
        d = abs(float(mz["target"]) - float(mz["price"]))
    except (KeyError, TypeError, ValueError):
        return None
    if a <= 0:
        return None
    return round(d / a / SWING_ATR, 1)


def _eta_hours(mz):
    """预计耗时(小时) = 预计根数 × 目标周期长度"""
    bars = _eta_bars(mz)
    if not bars:
        return None
    tf = str(mz.get("eta_tf") or mz.get("tf") or "").upper()
    h = _TF_HOURS.get(tf)
    if not h:
        h = _TF_HOURS.get("15M" if "15M" in tf else "1H")
    return bars * h


def _action(main_z):
    """当前该做什么: 重点观察 / 接近准备 / 等待"""
    st = (main_z or {}).get("state")
    if st == "inside":
        return "重点观察"
    if st == "approaching":
        return "接近·准备"
    if st == "armed":
        return "等待"
    return "无机会"


_ACTION_STYLE = {"重点观察": ("#ff4d4f", "🔴"),
                 "接近·准备": ("#faad14", "🟠"),
                 "等待": ("#8c8c8c", "⚪"),
                 "无机会": ("#8c8c8c", "·")}

def _vol_tag(vol):
    """波动标签: 放=启动, 缩=压缩, 空=常态"""
    if not vol:
        return ""
    z = vol.get("z")
    if vol.get("start") or (z is not None and float(z) > 0.5):
        return "放"
    if vol.get("squeeze") or vol.get("state") == "低":
        return "缩"
    return ""


_DEC_SHORT = {"1H_continuation": "顺1H", "HTF_watch": "等1H反转",
              "HTF_aligned": "顺高周期", "HTF_reversal_confirmed": "反转确认",
              "HTF_zone_broken": "区域失效"}
_SETUP_STATE_CN = {"armed": "等待", "approaching": "接近",
                   "inside": "区内", "triggered": "触发"}
_ZONE_SIDE_CN = {"support": "支撑", "resistance": "阻力"}
_SMC_LAST_BAR: dict[tuple[str, str], object] = {}
# VP (HVN/LVN/POC) 事件独立去重
_VP_LAST_BAR: dict[tuple[str, str], object] = {}
# setup 主区域状态 (用于"进入区域"单次提醒)
_SETUP_STATE: dict[str, str | None] = {}
# 最近一次扫描的 setup 快照 (供等待区小时摘要)
_LAST_SETUP: dict[str, dict] = {}
# 推送去重: sym -> (签名, 上次推送时间)
_PUSH_STATE: dict[str, tuple] = {}
_L3_STATE: dict[tuple, float] = {}
# 每日 RS 候选池
_RS_UNIVERSE: dict = {"date": None, "long": set(), "short": set()}
# 等待区摘要上次发送时间
_LAST_DIGEST_TS = 0.0


def _send_watch_digest(feishu, config, now_ts, tag=""):
    """等待区 (armed) 每小时摘要: 只写方向/区域/距离, 不带图"""
    global _LAST_DIGEST_TS
    sf = (config.get("alerts") or {}).get("setup_filter") or {}
    if not sf.get("enabled", False):
        return
    every = float((config.get("alerts") or {}).get(
        "watch_digest_minutes", 60)) * 60.0
    if now_ts - _LAST_DIGEST_TS < every:
        return
    rows = []
    for sym, snap in _LAST_SETUP.items():
        if snap.get("bias") not in ("long", "short"):
            continue
        m = snap.get("main") or {}
        if m.get("state") != "armed":
            continue
        if ((config.get("universe") or {}).get("enabled", True)
                and snap.get("universe") not in (None, snap.get("bias"))):
            continue
        rows.append((float(m.get("dist_atr") or 99), snap, m))
    if not rows:
        _LAST_DIGEST_TS = now_ts
        return
    rows.sort(key=lambda r: r[0])
    lines = [f"⏳ {tag}等待区 (每小时摘要)"]
    for dist, snap, m in rows[:5]:
        side = "空" if snap["bias"] == "short" else "多"
        rs = snap.get("rs") or {}
        rs_s = ""
        if rs.get("dir_score") is not None:
            rs_s = f" · {side}质{rs['dir_score']:.0f}"
        lines.append(
            f"{snap.get('short', '')} {side}({snap.get('source', '')}) "
            f"{m.get('tf', '')} {_px(float(m['bottom']))}-"
            f"{_px(float(m['top']))} {dist:.1f}ATR "
            f"{m.get('label', '')} RR{(m.get('rr') or 0):.1f}{rs_s}")
    feishu.send("\n".join(lines))
    _LAST_DIGEST_TS = now_ts


def _bj_now() -> datetime:
    return datetime.now(timezone.utc).astimezone(BJ_TZ)


_US_STOCKS = {
    "AAPL/USDT:USDT", "MSFT/USDT:USDT", "GOOGL/USDT:USDT", "AMZN/USDT:USDT",
    "META/USDT:USDT", "NVDA/USDT:USDT", "TSLA/USDT:USDT", "AMD/USDT:USDT",
    "INTC/USDT:USDT", "MU/USDT:USDT", "ORCL/USDT:USDT", "PLTR/USDT:USDT",
    "MRVL/USDT:USDT", "TSM/USDT:USDT", "HOOD/USDT:USDT", "RKLB/USDT:USDT",
    "WDC/USDT:USDT", "QQQ/USDT:USDT", "SPY/USDT:USDT",
}

_METALS = {"XAU/USDT:USDT", "XAG/USDT:USDT", "XPT/USDT:USDT", "XPD/USDT:USDT", "XCU/USDT:USDT"}
_ETFS = {"EWY/USDT:USDT"}
_CAT_LABELS = {"stock": "美股", "metal": "贵金属", "etf": "ETF", "crypto": "Crypto"}


def _symbol_category(symbol: str) -> str:
    if symbol in _US_STOCKS:
        return "stock"
    if symbol in _METALS:
        return "metal"
    if symbol in _ETFS:
        return "etf"
    return "crypto"


def _deep_merge(base: dict, over: dict) -> dict:
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str = "config.yaml", overlay: str | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if overlay and os.path.exists(overlay):
        with open(overlay) as f:
            _deep_merge(cfg, yaml.safe_load(f) or {})
    try:
        with open("secrets.yaml") as f:
            secrets = yaml.safe_load(f)
    except FileNotFoundError:
        secrets = {}
    cfg["secrets"] = secrets
    return cfg


def load_secrets() -> dict:
    try:
        with open("secrets.yaml") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {"okx": {}, "feishu": {}}


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class Alert:
    symbol: str
    timeframe: str
    signal_type: str
    signal_name: str
    regime: str
    direction: str
    severity: str
    confidence: float
    evidence: str
    details: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    checklist: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def tag(self) -> str:
        tags = {
            "breakout": "突破", "fakeout": "假破", "retest": "回踩",
            "trend_pullback": "回调", "bb_reversal": "回归",
        }
        return tags.get(self.signal_type, self.signal_type[:4])

    @property
    def name(self) -> str:
        names = {
            "breakout": "防线突破", "fakeout": "假突破反转", "retest": "回踩确认",
            "trend_pullback": "趋势回调", "bb_reversal": "BB反转",
        }
        return names.get(self.signal_type, self.signal_type)

    @property
    def tf_role(self) -> str:
        return {"1h": "方向", "5m": "执行"}.get(self.timeframe, self.timeframe)


# =============================================================================
# 去重 + 置信度增强
# =============================================================================

class AlertFilter:
    def __init__(self, silence_minutes: int = 30, min_confidence: float = 0.65):
        self.silence_minutes = silence_minutes
        self.min_confidence = min_confidence
        self._last: dict[str, datetime] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _key(a: Alert) -> str:
        return f"{a.symbol}_{a.timeframe}_{a.signal_type}_{a.direction}"

    def _boost_confidence(self, a: Alert, ind: dict) -> float:
        conf = a.confidence
        d = a.details

        if a.signal_type == "breakout":
            vr = d.get("volume_ratio", 1)
            if vr >= 5: conf += 0.10
        elif a.signal_type == "fakeout":
            if d.get("touch_count", 0) >= 3: conf += 0.08

        return min(conf, 1.0)

    def filter(self, alerts: list[Alert]) -> list[Alert]:
        result = []
        with self._lock:
            for a in alerts:
                if a.confidence < self.min_confidence:
                    continue
                key = self._key(a)
                last = self._last.get(key)
                if last and (datetime.now() - last).total_seconds() < self.silence_minutes * 60:
                    continue
                self._last[key] = datetime.now()
                result.append(a)
        deduped: dict[str, Alert] = {}
        for a in result:
            k = f"{a.symbol}_{a.signal_type}"
            if k not in deduped or a.confidence > deduped[k].confidence:
                deduped[k] = a
        return sorted(deduped.values(), key=lambda x: x.confidence, reverse=True)


# =============================================================================
# 排序
# =============================================================================

@dataclass
class SymbolRank:
    symbol: str
    timeframe: str
    direction: str
    regime: str
    score: float
    confidence: float
    signal_tags: list[str]
    reasons: list[str]


def rank_symbols(alerts: list[Alert], all_ind: dict[str, dict[str, dict]]) -> list[SymbolRank]:
    scores: dict[str, dict] = {}

    for a in alerts:
        s = scores.setdefault(a.symbol, {
            "direction": a.direction, "regime": a.regime, "timeframe": a.timeframe,
            "tags": [], "conf": 0, "momentum": 0.0, "compression": 0.0, "volume": 0.0, "reasons": [],
        })
        s["tags"].append(a.tag)
        s["conf"] = max(s["conf"], a.confidence)

        tf_data = all_ind.get(a.symbol, {})
        ind_1h = tf_data.get("1h", {})
        adx_v = ind_1h.get("adx", 0) or 0
        s["momentum"] = max(s["momentum"], min(adx_v / 40, 1))

    result = []
    for sym, s in scores.items():
        total = s["conf"] * 0.35 + s["momentum"] * 0.25 + s["compression"] * 0.20 + s["volume"] * 0.20
        reasons = []
        if s["momentum"] > 0.6: reasons.append("动量强")
        if s["volume"] > 0.6: reasons.append("量能足")
        if s["conf"] > 0.8: reasons.append("信号强")
        if len(s["tags"]) >= 2: reasons.append("多信号")
        if not reasons: reasons.append("综合评估")
        result.append(SymbolRank(
            symbol=sym, timeframe=s["timeframe"], direction=s["direction"],
            regime=s["regime"], score=total, confidence=s["conf"],
            signal_tags=list(dict.fromkeys(s["tags"])), reasons=reasons,
        ))
    return sorted(result, key=lambda x: x.score, reverse=True)


def _is_us_stock(symbol: str) -> bool:
    return _US_STOCKS is not None and symbol in _US_STOCKS


_SESSION_LABELS = [
    (0, 5, "🌙", "美盘"),
    (5, 8, "🌃", "低流动"),
    (8, 15, "🌅", "亚洲"),
    (15, 21, "🌇", "欧洲"),
]

def _current_session() -> str:
    now = _bj_now()
    if now.weekday() >= 5:
        return "🌃周末"
    hour = now.hour + now.minute / 60.0
    if hour >= 21:
        return "🌙美盘"
    for start, end, icon, label in _SESSION_LABELS:
        if start <= hour < end:
            return f"{icon}{label}"
    return "🌃低流动"


def _symbol_bias(tf_ind: dict) -> str:
    """4H MA20/MA60+ADX 稳定趋势判定, 1H MA排列仅做动量确认"""
    ind_4h = tf_ind.get("4h", {})
    ind_1h = tf_ind.get("1h", {})
    if not ind_4h or not ind_1h:
        return "neutral"

    close_4h = ind_4h.get("close")
    ma20_4h = ind_4h.get("ma20")
    ma60_4h = ind_4h.get("ma60")
    adx_4h = ind_4h.get("adx", 0) or 0
    adx_1h = ind_1h.get("adx", 0) or 0
    ma_1h = ind_1h.get("ma_alignment", "neutral")

    if close_4h is None:
        return "neutral"
    above_ma20 = ma20_4h and close_4h > ma20_4h
    above_ma60 = ma60_4h and close_4h > ma60_4h

    if above_ma20 and above_ma60 and adx_4h >= 20 and ma_1h == "bullish":
        return "long"
    if not above_ma20 and not above_ma60 and adx_4h >= 20 and ma_1h == "bearish":
        return "short"
    if above_ma20 and above_ma60 and ma_1h == "bullish" and adx_1h >= 20:
        return "long"
    if not above_ma20 and not above_ma60 and ma_1h == "bearish" and adx_1h >= 20:
        return "short"
    if above_ma60 and adx_4h >= 18:
        return "long"
    if not above_ma60 and adx_4h >= 18:
        return "short"
    return "neutral"


def _is_us_market_hours() -> bool:
    try:
        now = datetime.now(timezone.utc)
        start = datetime(now.year, now.month, now.day, 13, 30, tzinfo=timezone.utc)
        end = datetime(now.year, now.month, now.day, 21, 0, tzinfo=timezone.utc)
        if now.weekday() >= 5:
            return False
        return start <= now <= end
    except Exception:
        return True


# =============================================================================
# 信号池 — 30min 持久化, 解决信号闪烁
# =============================================================================

# ═══════════════════════════════════════════════════════════════════════
# 信号池 — 入场窗口 + 持仓时限
# ═══════════════════════════════════════════════════════════════════════

ENTRY_WINDOWS: dict[str, int] = {
    "breakout": 30, "fakeout": 30,
    "retest": 60, "trend_pullback": 60,
}

POSITION_LIMITS: dict[str, int] = {
    "fakeout": 120, "breakout": 180,
    "retest": 180, "trend_pullback": 360,
}

DEFAULT_ENTRY = 30
DEFAULT_LIMIT = 180


class SignalPool:
    def __init__(self):
        self._pool: dict[str, Alert] = {}
        self._first_seen: dict[str, datetime] = {}
        self._fresh: set[str] = set()
        self._rs_prev: dict[str, float] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _key(a: Alert) -> str:
        return f"{a.symbol}|{a.signal_type}|{a.direction}"

    def update(self, alerts: list[Alert]):
        now = datetime.now()
        with self._lock:
            self._fresh = set()
            for a in alerts:
                k = self._key(a)
                if k not in self._first_seen:
                    self._first_seen[k] = now
                a.details["persist_since"] = now
                a.details["is_fresh"] = True
                self._pool[k] = a
                self._fresh.add(k)

            expired = []
            for k, a in self._pool.items():
                ttl_sec = ENTRY_WINDOWS.get(a.signal_type, DEFAULT_ENTRY) * 60
                age = (now - self._first_seen.get(k, a.details.get("persist_since", a.timestamp))).total_seconds()
                if age > ttl_sec:
                    expired.append(k)
            for k in expired:
                del self._pool[k]
                self._first_seen.pop(k, None)

    def get_active(self) -> list[Alert]:
        now = datetime.now()
        with self._lock:
            result = []
            for k, a in self._pool.items():
                a.details["is_fresh"] = k in self._fresh
                first = self._first_seen.get(k, a.timestamp)
                elapsed = (now - first).total_seconds() / 60.0
                entry_win = ENTRY_WINDOWS.get(a.signal_type, DEFAULT_ENTRY)
                pct = elapsed / entry_win * 100 if entry_win > 0 else 100
                a.details["elapsed_min"] = int(elapsed)
                a.details["entry_win_min"] = entry_win
                a.details["position_limit_min"] = POSITION_LIMITS.get(a.signal_type, DEFAULT_LIMIT)
                if pct <= 40:
                    a.details["entry_status"] = "🟢"
                elif pct <= 80:
                    a.details["entry_status"] = "🟡"
                else:
                    a.details["entry_status"] = "🔴"
                result.append(a)
            return sorted(result, key=lambda x: x.confidence, reverse=True)

    def get_rs_delta(self, symbol: str, current: float) -> float | None:
        with self._lock:
            prev = self._rs_prev.get(symbol, None)
            self._rs_prev[symbol] = current
            return round(current - prev, 1) if prev is not None else None

    def is_fresh(self, a: Alert) -> bool:
        return self._key(a) in self._fresh


# =============================================================================
# 飞书格式化
# =============================================================================

def fmt_short_alert(a: Alert) -> str:
    sym = a.symbol.replace("-USDT-SWAP", "/USDT").split(":")[0]
    dir_map = {"long": "多", "short": "空"}
    d = dir_map.get(a.direction, "")
    m = a.meta

    is_new = a.details.get("is_fresh", True)
    icon = "🔴" if is_new else "🟡"

    stars = "⭐⭐⭐" if a.confidence >= 0.80 else "⭐⭐" if a.confidence >= 0.70 else "⭐"

    elapsed = a.details.get("elapsed_min", 0)
    entry_win = a.details.get("entry_win_min", 30)
    pos_limit = a.details.get("position_limit_min", 180)
    entry_status = a.details.get("entry_status", "🟢") if elapsed > 0 else ""

    entry_timer = f" 🚪{entry_status}{elapsed}/{entry_win}m" if elapsed > 0 else ""
    pos_hint = f" ⏱{pos_limit}m" if pos_limit > 0 else ""

    rr = m.get("rr", "-")
    s = m.get("support", "-")
    r = m.get("resistance", "-")
    checks = " ".join([c for c in a.checklist if c.startswith("✓") or c.startswith("⚠")][:4])
    rs = m.get("rs", "")
    rs_delta = a.details.get("rs_delta")
    rs_d_str = f"↑{rs_delta:+.0f}" if rs_delta and rs_delta > 0 else f"↓{rs_delta:+.0f}" if rs_delta and rs_delta < 0 else ""
    rs_str = f" RS:{rs}{rs_d_str}" if rs else ""
    margin = m.get("margin", "")
    margin_str = f" 💰{margin}" if margin else ""
    persist = "" if is_new else " [持续中]"

    # ── 宏观趋势标记 (修复后真实 edge: bias一致 +1.9pp) ──
    bias = a.details.get("macro_bias", "")
    bias_icons = {"long": "📈4H多", "short": "📉4H空", "neutral": "➖无趋势"}
    bias_str = f" {bias_icons.get(bias, '')}" if bias else ""

    # ── 场景标记 (3年验证胜率) ──
    scene = m.get("scene", "")
    scene_str = f" {scene}" if scene else ""

    # ── 4大币 5M反转K执行状态 ──
    exec_str = f" [5M{m.get('exec', '')}]" if m.get("exec") else ""

    # ── 多空力量 (用户方法论: 机会前提) ──
    power_str = f" ⚔{m['power']}" if m.get("power") else ""

    line = f"▸ {icon} {sym} {d} {a.name}{persist}{bias_str}{scene_str}{exec_str}  RR:{rr}  {stars}{entry_timer}{pos_hint}{margin_str}{rs_str}{power_str}"
    line2 = f"    S:{s} R:{r}  |  {checks}"
    opt_entry = m.get("opt_entry", "")
    opt_rr = m.get("opt_rr", "")
    opt_dist = m.get("opt_dist", "")
    opt_line = f"\n   挂单: {opt_entry}→RR:{opt_rr}({opt_dist})" if opt_entry and opt_rr and opt_dist else ""
    vp_s = m.get("vp_support", "")
    vp_r = m.get("vp_resistance", "")
    vp_line = f"\n   量防线: S:{vp_s} R:{vp_r}" if vp_s or vp_r else ""
    tp_full = m.get("tp_full", "")
    tp_line = ""
    tp1 = m.get("tp1", "")
    tp2 = m.get("tp2", "")
    if tp1 and tp2:
        tp_line = f"\n   出场: TP1@{tp1} TP2@{tp2} Moon(30%)"
    elif tp_full:
        tp_line = f"\n   TP:{tp_full}"
    return f"{line}\n{line2}{opt_line}{vp_line}{tp_line}"


def format_warning_report(warnings: dict[str, list[dict]], scan_time: datetime) -> str | None:
    """格式化预警消息, 无预警返回 None"""
    if not warnings:
        return None

    time_str = scan_time.strftime("%H:%M")
    icon_map = {
        "near_sr": "🔵", "coiling": "⚡", "rsi_approaching": "🟠", "rs_moving": "🔵",
        "bb_explosion": "💥",
    }

    lines = [f"━━━ ⚡预警 {time_str} {_current_session()} ━━━"]
    count = 0
    for sym, items in warnings.items():
        sym_short = sym.replace("-USDT-SWAP", "/USDT").split(":")[0]
        parts = []
        for w in items:
            icon = icon_map.get(w.get("type", ""), "")
            parts.append(f"{icon}{w['evidence']}")
        if parts:
            lines.append(f"{sym_short}  {'  '.join(parts)}")
            count += 1
        if count >= 8:
            break

    return "\n".join(lines) if count > 0 else None


def format_consolidated_report(
    filtered: list[Alert],
    ranks: list[SymbolRank],
    total_alerts: int,
    symbol_count: int,
    scan_time: datetime,
    category_label: str = "",
) -> str:
    time_str = scan_time.strftime("%H:%M")
    cat_prefix = f"【{category_label}】" if category_label else ""

    quality = []
    for a in filtered:
        is_fresh = a.details.get("is_fresh", True)
        if is_fresh:
            rr_str = a.meta.get("rr", "0:1").split(":")[0]
            try:
                rr_val = float(rr_str)
            except ValueError:
                rr_val = 0
            if rr_val < 1.2:
                continue
            has_stale = any(c == "⚠数据陈旧" for c in a.checklist)
            if has_stale:
                continue
        if _is_us_stock(a.symbol) and not _is_us_market_hours():
            continue

        quality.append(a)

    rank_order = {r.symbol: i for i, r in enumerate(ranks)}
    merged: dict[str, list[Alert]] = {}
    for a in quality:
        key = f"{a.symbol}|{a.signal_type}|{a.direction}"
        merged.setdefault(key, []).append(a)

    merged_list = []
    for key, alerts_in_group in merged.items():
        best = max(alerts_in_group, key=lambda x: x.confidence)
        best._merged_tfs = sorted(set(a.timeframe for a in alerts_in_group))
        merged_list.append(best)
    merged_list.sort(key=lambda a: (rank_order.get(a.symbol, 999), -a.confidence))

    longs = sum(1 for a in quality if a.direction == "long")
    shorts = sum(1 for a in quality if a.direction == "short")

    # ── 场景统计 (3年验证: 顺日逆时最优/逆势低期望) ──
    from collections import Counter
    scene_cnt = Counter(a.details.get("scene", "") for a in quality)
    ep_cnt = scene_cnt.get("episode_long", 0) + scene_cnt.get("episode_short", 0)
    ct_cnt = scene_cnt.get("counter_long", 0) + scene_cnt.get("counter_short", 0)
    scene_line = ""
    if ep_cnt or ct_cnt:
        parts = []
        if ep_cnt:
            parts.append(f"顺日逆时{ep_cnt}")
        if scene_cnt.get("follow_long", 0) + scene_cnt.get("follow_short", 0):
            parts.append(f"顺势{scene_cnt.get('follow_long',0)+scene_cnt.get('follow_short',0)}")
        if ct_cnt:
            parts.append(f"逆势{ct_cnt}")
        scene_line = f"\n场景: " + " · ".join(parts)

    lines = [f"━━━ {cat_prefix}V2 扫描 {time_str} {_current_session()} ━━━",
             f"{symbol_count}币 · {total_alerts}信号 · 推送{len(merged_list)}条 · 多{longs}/空{shorts}{scene_line}"]

    if merged_list:
        lines.append("")
        shown = 0
        per_sym_count: dict[str, int] = {}
        for a in merged_list:
            sym_key = a.symbol
            if per_sym_count.get(sym_key, 0) >= 3:
                continue
            lines.append(fmt_short_alert(a))
            per_sym_count[sym_key] = per_sym_count.get(sym_key, 0) + 1
            shown += 1
            if shown >= 20:
                break

    if ranks:
        lines.append(f"\n━━━ TOP{min(10, len(ranks))} ━━━")
        for i, r in enumerate(ranks[:10], 1):
            sym = r.symbol.replace("-USDT-SWAP", "/USDT").split(":")[0]
            d = {"long": "多", "short": "空"}.get(r.direction, "")
            tags = "/".join(r.signal_tags[:3])
            reason = "/".join(r.reasons[:2])
            lines.append(f"  {i}. {sym} {d} {r.score:.0%}  {tags} · {reason}")

    return "\n".join(lines)


# =============================================================================
# 扫描逻辑
# =============================================================================

def get_symbols(okx: OKXClient, config: dict) -> list[str]:
    watchlist = config.get("watchlist", [])
    if watchlist:
        return watchlist
    return okx.get_top_symbols(config.get("top_n", 20))


def _send_warning_chart(cache: KlineCache, sym: str,
                        item: dict | None = None, tf: str = "1h",
                        config: dict | None = None, tag: str = ""):
    """为预警标的生成 K线图 → 返回 (sym, path); 失败返回 None (静默)

    图表内容: 顶部信息栏 (4H方向/日线一致性/统计状态/关键位距离/开仓比例)
             + 1h K线 + BB + MA60 + 1h/4h 关键位 + 预警标注 + 成交量
    """
    try:
        df = cache.get_df(sym, tf)
        if df is None or len(df) < 60:
            logger.warning(f"Chart {sym}: {tf} 数据不足")
            return
        from market_phase import _atr_series
        from key_levels import bollinger_bands
        d = df.copy()
        if "timestamp" in d.columns:
            d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _atr_series(d)
        price_now = float(d["close"].iloc[-1])
        atr_now = float(atr[-1]) or 1.0
        # 分类型关键位 (结构/反应/时间); 日线时间位需要日线 df
        daily_lv = None
        try:
            _df4e = cache.get_df(sym, "4h")
            if _df4e is not None and len(_df4e) >= 30:
                daily_lv = market_structure.resample_daily(
                    _df4e.copy().set_index("timestamp"))
        except Exception:
            daily_lv = None
        levels = ([x.as_dict() for x in swing_levels(d, atr)]
                  + [x.as_dict() for x in reaction_zones(d, atr)]
                  + [x.as_dict() for x in time_levels(daily_lv, price_now, atr)]
                  if daily_lv is not None else
                  [x.as_dict() for x in swing_levels(d, atr)]
                  + [x.as_dict() for x in reaction_zones(d, atr)])
        bb = bollinger_bands(d)
        ma60 = d["close"].rolling(60, min_periods=60).mean()

        # ── 15M 短线面板 (优先 cache 15m, 否则 5m 聚合) ──
        df15_raw = None
        levels_15m_chart = []
        atr15_now = atr_now
        try:
            df15_raw = cache.get_df(sym, "15m")
            if df15_raw is None or len(df15_raw) < 60:
                # 5m → 15m 聚合 (3根5m = 1根15m, 已收盘对齐)
                df5 = cache.get_df(sym, "5m")
                if df5 is not None and len(df5) >= 180:
                    d5 = df5.copy()
                    if "timestamp" in d5.columns:
                        d5 = d5.set_index("timestamp")
                    d5 = d5.sort_index()
                    df15_raw = d5.resample("15min").agg({
                        "open": "first", "high": "max", "low": "min",
                        "close": "last", "volume": "sum",
                    }).dropna(subset=["close"]).reset_index()
            if df15_raw is not None and len(df15_raw) >= 60:
                d15 = df15_raw.copy()
                if "timestamp" in d15.columns:
                    d15 = d15.sort_values("timestamp").reset_index(drop=True)
                atr15 = _atr_series(d15)
                atr15_now = float(atr15[-1]) or 1.0
                levels_15m_chart = ([x.as_dict() for x in swing_levels(d15, atr15)]
                                    + [x.as_dict() for x in reaction_zones(d15, atr15)])
                if daily_lv is not None:
                    levels_15m_chart += [x.as_dict() for x in
                                         time_levels(daily_lv, price_now, atr15)]
        except Exception:
            pass

        # ── 5M 执行面板 (15M 系统的第三行) ──
        df5_raw = None
        levels_5m_chart = []
        atr5_now = atr_now
        try:
            df5_raw = cache.get_df(sym, "5m")
            if df5_raw is not None and len(df5_raw) >= 60:
                d5 = df5_raw.copy()
                if "timestamp" in d5.columns:
                    d5 = d5.sort_values("timestamp").reset_index(drop=True)
                atr5 = _atr_series(d5)
                atr5_now = float(atr5[-1]) or 1.0
                levels_5m_chart = ([x.as_dict() for x in swing_levels(d5, atr5)]
                                   + [x.as_dict() for x in reaction_zones(d5, atr5)])
        except Exception:
            pass

        # ── 日线 (4h resample, 大周期面板) — 独立取 4h, 不依赖 df4_raw ──
        df1d_raw = None
        levels_1d_chart = []
        atr1d_now = atr_now
        try:
            _df4 = cache.get_df(sym, "4h")
            if _df4 is not None and len(_df4) >= 30:
                d4t = _df4.copy()
                if "timestamp" in d4t.columns:
                    d4t = d4t.set_index("timestamp")
                d4t = d4t.sort_index()
                import market_structure as _ms
                df1d_raw = _ms.resample_daily(d4t).reset_index()
                if df1d_raw is not None and len(df1d_raw) >= 30:
                    d1d = df1d_raw.copy()
                    if "timestamp" in d1d.columns:
                        d1d = d1d.sort_values("timestamp").reset_index(drop=True)
                    atr1d = _atr_series(d1d)
                    atr1d_now = float(atr1d[-1]) or 1.0
                    levels_1d_chart = ([x.as_dict() for x in swing_levels(d1d, atr1d)]
                                       + [x.as_dict() for x in reaction_zones(d1d, atr1d)])
        except Exception:
            pass

        # ── 4H 大周期 (辅助面板 + 关键位) ──
        df4_raw = None
        levels_4h_chart = []
        atr4_now = atr_now
        try:
            df4_raw = cache.get_df(sym, "4h")
            if df4_raw is not None and len(df4_raw) >= 60:
                d4 = df4_raw.copy()
                if "timestamp" in d4.columns:
                    d4 = d4.sort_values("timestamp").reset_index(drop=True)
                atr4 = _atr_series(d4)
                atr4_now = float(atr4[-1]) or 1.0
                levels_4h_chart = ([x.as_dict() for x in swing_levels(d4, atr4)]
                                   + [x.as_dict() for x in reaction_zones(d4, atr4)])
                if daily_lv is not None:
                    levels_4h_chart += [x.as_dict() for x in
                                        time_levels(daily_lv, price_now, atr4)]
        except Exception:
            pass

        # 图面同价合并 + 限条数 (报警侧已在 do_scan 合并)
        levels = _display_levels(levels, price_now, atr_now, 5)
        levels_15m_chart = _display_levels(levels_15m_chart, price_now,
                                           atr15_now, 4)
        levels_1d_chart = _display_levels(levels_1d_chart, price_now,
                                          atr1d_now, 2)
        levels_4h_chart = _display_levels(levels_4h_chart, price_now,
                                          atr4_now, 5)

        # ── 每面板附加"距当前价最近的大周期位" (虚线参考) ──
        # 规则: 每个面板只叠加比它大的周期里, 距当前价最近的一条位
        def _nearest_bigger(levels_pool: list[dict], cur_price: float) -> list[dict]:
            """从大周期位池中选距当前价最近的 1-2 条 (支撑/阻力各最近)"""
            if not levels_pool:
                return []
            cand = [lv for lv in levels_pool
                    if abs(lv.get("price", cur_price) - cur_price) < 0.10 * cur_price]
            if not cand:
                return []
            best = min(cand, key=lambda lv: abs(lv["price"] - cur_price))
            return [best]

        # 各面板的大周期参考位 (1H 位存在 levels)
        extra_15m = _nearest_bigger(levels + levels_4h_chart + levels_1d_chart, price_now)
        extra_1h = _nearest_bigger(levels_4h_chart + levels_1d_chart, price_now)
        extra_4h = _nearest_bigger(levels_1d_chart, price_now)
        extra_1d = []  # 日线无更大周期
        chart_cfg = (config or {}).get("chart", {})
        show_daily = bool(chart_cfg.get("show_daily_panel", True))
        daily_overlay = bool(chart_cfg.get("daily_overlay", True))
        clean_lower = bool(chart_cfg.get("clean_lower_panels", True))
        if not show_daily and daily_overlay:
            extra_4h = []  # 由日线叠加层负责, 避免重复

        # ── 顶部信息栏 (来自 do_scan 的 item) ──
        info = {}
        dow = (item or {}).get("dow") or {}
        dd = (item or {}).get("dow_daily") or {}
        stats = (item or {}).get("stats") or {}
        dists = (item or {}).get("dists") or {}
        info["dow4h"] = dow.get("seg_dir", "")
        info["dow4h_age"] = dow.get("seg_age")
        info["dow_daily"] = dd.get("seg_dir", "")
        info["cons"] = (item or {}).get("cons", "")
        st = stats.get("4h") or stats.get("1h") or {}
        info["stat"] = st.get("label", "") if isinstance(st, dict) else ""
        # dists 兼容 float (do_scan 存 ATR 距离数字) 和 dict (旧结构)
        def _dist_str(v):
            if isinstance(v, dict):
                return f"{v.get('sup_dist_atr', '')}/{v.get('res_dist_atr', '')}"
            return str(v) if v is not None else ""
        info["dist4h"] = _dist_str(dists.get("4h"))
        info["dist1h"] = _dist_str(dists.get("1h"))

        # ── SMC 最近区域 (FVG/OB) — 仅展示距离最近的一条/周期 ──
        smc_item = (item or {}).get("smc") or {}
        smc_parts = []
        for ztf, zname in (("日线", "D"), ("4h", "4H"), ("1h", "1H")):
            zl = (smc_item.get(ztf) or {}).get("zones") or []
            active = [z for z in zl
                      if z.get("status") in ("fresh", "touched")]
            cand = active or zl
            if not cand:
                continue
            n0 = cand[0]
            dist = float(n0.get("dist_atr") or 0)
            dist_s = "区内" if dist <= 0.01 else f"{dist:.2f}ATR"
            st = {"fresh": "新", "touched": "触"}.get(n0.get("status"), "")
            smc_parts.append(f"{zname} {n0.get('label', '')} {dist_s}{st}")
        if smc_parts:
            info["smc"] = " | ".join(smc_parts)

        # ── 机会分 (来自 do_scan 计算) ──
        sc = (item or {}).get("score") or {}
        if sc.get("score"):
            parts = sc.get("parts") or {}
            info["score"] = (
                f"{sc.get('grade', 'D')} {sc['score']:.0f} "
                f"(方向{parts.get('dir', 0):.0f}/区质{parts.get('quality', 0):.0f}/"
                f"就位{parts.get('loc', 0):.0f}/RR{parts.get('rr', 0):.0f}/"
                f"时效{parts.get('fresh', 0):.0f})")

        # ── 开仓比例 (ATR 自适应仓位): 本金开仓比例 = 价格×风险%/(ATR×杠杆) ──
        try:
            rp = (config or {}).get("account", {}).get("risk_pct", 1)
            lv = (config or {}).get("account", {}).get("leverage", 10)
            atr1_now = float(atr[-1]) or 0.0
            if atr1_now > 0 and price_now > 0:
                pos_pct = price_now * rp / (atr1_now * lv)
                info["pos_ref"] = (f"开仓比例参考 {pos_pct:.0f}% ({lv}x, 1.0ATR止损)"
                                   if pos_pct <= 100 else
                                   f"⚠波大 开仓比例参考 {pos_pct:.0f}%")
        except Exception:
            pass

        # 预警标注: 全部 warns 按 tf 分配, 标注带具体点位 + ATR 距离
        alerts = []
        warns = (item or {}).get("warns") or []
        # 预计算各周期 rel (支撑/阻力点位+距离) 和 bb (布林上下轨)
        tf_ctx = {}
        for w_tf, df_tf, _name in (("4h", df4_raw, "4H"),
                                   ("1h", df, "1H"),
                                   ("15m", df15_raw, "15M")):
            if df_tf is None or len(df_tf) < 60:
                continue
            dd = df_tf.copy()
            if "timestamp" in dd.columns:
                dd = dd.sort_values("timestamp").reset_index(drop=True)
            a_tf = _atr_series(dd)
            p_tf = float(dd["close"].iloc[-1])
            a_now = float(a_tf[-1]) or 1.0
            rel = {}
            try:
                from key_levels import level_relation, bollinger_bands
                lvls = detect_levels(dd, a_tf)
                rel = level_relation(p_tf, lvls, a_now, len(dd) - 1)
                bb_arr = bollinger_bands(dd)
                rel["bb_up"] = float(bb_arr[1][-1])
                rel["bb_low"] = float(bb_arr[2][-1])
                rel["_atr"] = a_now
                rel["_price"] = p_tf
            except Exception:
                pass
            tf_ctx[w_tf] = rel

        for w in warns:
            w_tf = w.get("tf", tf)
            ctx = tf_ctx.get(w_tf, {})
            w_price = w.get("price")
            w_side = w.get("side", "")
            cur_px = ctx.get("_price", float(d["close"].iloc[-1]))
            atr_px = ctx.get("_atr", 1.0)
            # 目标位价格: 优先 w.price, 否则从 rel/bb 取
            target = None
            if w_price is not None:
                target = float(w_price)
            elif w_side in ("支撑", "support") and ctx.get("support"):
                target = float(ctx["support"]["price"])
            elif w_side in ("阻力", "resistance") and ctx.get("resistance"):
                target = float(ctx["resistance"]["price"])
            elif w_side == "上轨" and ctx.get("bb_up"):
                target = float(ctx["bb_up"])
            elif w_side == "下轨" and ctx.get("bb_low"):
                target = float(ctx["bb_low"])
            # 距离 (ATR)
            dist_atr = abs(cur_px - target) / atr_px if target else None
            desc = w.get("desc", "")
            alerts.append({
                "price": target if target is not None else cur_px,
                "level": w.get("level", "L2"),
                "tf": w_tf, "text": desc,
                "target": target, "cur": cur_px, "atr": atr_px,
                "dist_atr": dist_atr,
            })

        # 道氏段高低点标记 (各周期)
        dow_marks = {}
        for mk_tf, mk_df in (("1d", df1d_raw), ("4h", df4_raw),
                             ("1h", d), ("15m", df15_raw)):
            if mk_df is not None and len(mk_df) >= 20:
                mks = _dow_marks_for(mk_df)
                if mks:
                    dow_marks[mk_tf] = mks

        # 关键位标注: 本周期位 + 最近大周期位 (虚线)
        # ── SMC 区域坐标 (绝对 bar 索引 → 面板尾部 x 坐标) ──
        zones_chart = {}
        fib_chart = {}
        try:
            from smc import analyze as _smc_analyze
            smc_cfg = (config or {}).get("smc", {})
            _fib_cfg = (config or {}).get("fib", {}) or {}
            _fib_on = bool(_fib_cfg.get("enabled", True))
            _fib_k = int(_fib_cfg.get("k", 2))
            _fib_min = float(_fib_cfg.get("min_leg_atr", 1.5))
            n_show = 48
            for ztf, zdf in (("1d", df1d_raw), ("4h", df4_raw),
                             ("1h", d), ("15m", df15_raw)):
                if zdf is None or len(zdf) < 30:
                    continue
                zout = _smc_analyze(zdf, cfg=smc_cfg, tf=ztf,
                                    price=float(zdf["close"].iloc[-1]),
                                    with_events=False)["zones"]
                _tl_map = {"1h": levels, "4h": levels_4h_chart,
                           "15m": levels_15m_chart, "1d": levels_1d_chart}
                _tl = [lv for lv in (_tl_map.get(ztf) or [])
                       if lv.get("kind") == "time"]
                _tag_zone_confluence(
                    zout, zdf, _atr_series(zdf), _tl,
                    (config or {}).get("volume_profile", {}))
                if _fib_on and ztf == "1h":
                    _fb = fib_mod.active_leg(zdf, _atr_series(zdf),
                                             k=_fib_k, min_leg_atr=_fib_min)
                    if _fb:
                        fib_chart[ztf] = _fb
                off = max(0, len(zdf) - n_show)
                lo = float(zdf["low"].tail(n_show).min())
                hi = float(zdf["high"].tail(n_show).max())
                max_dist = float(smc_cfg.get("max_dist_atr", 4.0))
                lst = []
                for z in zout:
                    # 只画当前价附近的区域 (远区域在日线小面板里是噪音)
                    if float(z["bottom"]) > hi or float(z["top"]) < lo:
                        continue
                    if z.get("dist_atr") is not None and z["dist_atr"] > max_dist:
                        continue
                    x0 = max(0, int(z["created_at"]) - off)
                    if x0 >= n_show:
                        continue
                    if z.get("status") in ("fresh", "touched"):
                        x1 = n_show - 1
                    else:
                        end = z.get("end_at")
                        x1 = (int(end) - off) if end is not None else n_show - 1
                    x1 = max(x0, min(n_show - 1, x1))
                    lst.append({**z, "x0": x0, "x1": x1})
                if lst:
                    zones_chart[ztf] = lst
        except Exception as e:
            logger.debug(f"SMC chart {sym}: {e}")

        # 给与结构位重合的 OB/FVG 标签补 +swing
        _tag_zone_swing(zones_chart.get("1h"), levels, atr_now)
        _tag_zone_swing(zones_chart.get("4h"), levels_4h_chart, atr4_now)
        _tag_zone_swing(zones_chart.get("15m"), levels_15m_chart, atr15_now)
        _tag_zone_swing(zones_chart.get("1d"), levels_1d_chart, atr1d_now)

        # ── 成交量分布 (HVN/LVN/POC) — 可独立关闭 ──
        vp_chart = {}
        vp_cfg = (config or {}).get("volume_profile", {})
        if vp_cfg.get("enabled", True):
            try:
                vp_item = (item or {}).get("vp") or {}
                for ztf, zdf, vkey in (("1d", df1d_raw, "日线"),
                                       ("4h", df4_raw, "4h"),
                                       ("1h", d, "1h"),
                                       ("15m", df15_raw, "15m")):
                    if zdf is None or len(zdf) < 20:
                        continue
                    prof = vp_item.get(vkey)
                    if prof is None:
                        prof = compute_volume_profile(
                            zdf,
                            lookback=int(vp_cfg.get("lookback", 200)),
                            n_bins=int(vp_cfg.get("bins", 40)),
                            hvn_pct=float(vp_cfg.get("hvn_pct", 70)),
                            lvn_pct=float(vp_cfg.get("lvn_pct", 30)))
                    if prof:
                        vp_chart[ztf] = prof
            except Exception as e:
                logger.debug(f"VP chart {sym}: {e}")

        path = ""
        style = (chart_cfg or {}).get("style", "ladder")
        if style == "ladder":
            # ── 新形态: 一图三行 (左大纲 + 右K线) ──
            def _lvl(src, label):
                return [{"price": x["price"], "side": x.get("side", ""),
                         "tf": ("日线" if x.get("kind") == "time" else label),
                         "label": x.get("label")
                         or ("支撑" if x.get("side") == "support" else "阻力"),
                         "band": x.get("band", 0.0),
                         "kind": x.get("kind", "")}
                        for x in (src or [])]

            def _zns(src, label, n=2):
                out = []
                seen = set()
                for z in (src or []):
                    if z.get("status") not in ("fresh", "touched"):
                        continue
                    key = (z.get("label"), z.get("side"))
                    if key in seen:
                        continue
                    seen.add(key)
                    zz = {**z, "tf": label}
                    meta = z.get("meta") or {}
                    if meta.get("bb_overlap"):
                        zz["label"] = f"{zz.get('label', '')}+BB"
                    if meta.get("hvn_overlap"):
                        zz["label"] = f"{zz.get('label', '')}+HVN"
                    if meta.get("time_overlap"):
                        zz["label"] = f"{zz.get('label', '')}+前日"
                    out.append(zz)
                    if len(out) >= n:
                        break
                return out

            atr4 = (float(_atr_series(df4_raw)[-1])
                    if df4_raw is not None and len(df4_raw) > 1 else 0.0)
            atr15 = (float(_atr_series(df15_raw)[-1])
                     if df15_raw is not None and len(df15_raw) > 1 else 0.0)
            smc_item = (item or {}).get("smc") or {}
            st = (item or {}).get("setup") or {}
            main_z = st.get("main")
            alt_z = st.get("alternate")

            def _refine_zns(z, tag):
                r = (z or {}).get("refine")
                if not r:
                    return []
                return [{
                    "top": float(r["top"]), "bottom": float(r["bottom"]),
                    "side": ("bullish" if z.get("side") == "support"
                             else "bearish"),
                    "label": "",
                    "kind": r.get("kind", "OB"), "role": "refine",
                    "status": "", "tf": r.get("tf", "15M"),
                    "created_at": 0,
                }]

            def _setup_zns(z, tag):
                """setup 主/备选区域 -> 图表区域 (贯穿可见窗口)"""
                if not z:
                    return []
                lab = f"{tag} {z.get('label', '区域')}"
                r = z.get("refine")
                if r:
                    lab += f"·细{r.get('tf', '15M')}"
                return [{
                    "top": float(z["top"]), "bottom": float(z["bottom"]),
                    "side": ("bullish" if z.get("side") == "support"
                             else "bearish"),
                    "label": lab,
                    "kind": z.get("kind", "OB"),
                    "status": "", "tf": "15M",
                    "created_at": 0,
                }]

            zones_setup = (_setup_zns(main_z, "主")
                           + _setup_zns(alt_z, "备")
                           + _refine_zns(main_z, "主")
                           + _refine_zns(alt_z, "备"))
            lv15 = [x for x in _lvl(levels_15m_chart, "15M")
                    if x.get("kind") != "time"]
            lv5 = [x for x in _lvl(levels_5m_chart, "5M")
                   if x.get("kind") != "time"]
            rows = ((config or {}).get("profile") or {}).get(
                "chart_rows") or ["4H", "1H", "15M"]
            panels = []
            for row in rows:
                if row == "4H" and df4_raw is not None and len(df4_raw) >= 20:
                    panels.append({
                        "tf": "4H", "df": df4_raw, "atr": atr4,
                        "levels": _lvl(levels_4h_chart, "4H"),
                        "zones": _zns(zones_chart.get("4h"), "4H"),
                        "context_levels": _lvl(levels_1d_chart, "日线"),
                        "context_zones": _zns(zones_chart.get("1d"), "日线", 1),
                        "events": _collect_events(smc_item.get("4h"), "4H"),
                    })
                elif row == "1H" and d is not None and len(d) >= 20:
                    panels.append({
                        "tf": "1H", "df": d, "atr": float(atr[-1]),
                        "levels": _lvl(levels, "1H"),
                        "zones": _zns(zones_chart.get("1h"), "1H"),
                        "context_levels": _lvl(levels_4h_chart, "4H"),
                        "context_zones": _zns(zones_chart.get("4h"), "4H", 1),
                        "events": _collect_events(smc_item.get("1h"), "1H"),
                        "fib": fib_chart.get("1h"),
                    })
                elif row == "15M" and df15_raw is not None and len(df15_raw) >= 20:
                    # 执行面板: setup 主/备 + 细化子区 + 本周期结构位
                    panels.append({
                        "tf": "15M", "df": df15_raw, "atr": atr15,
                        "levels": lv15,
                        "zones": (zones_setup
                                  or _zns(zones_chart.get("15m"), "15M")),
                        "context_levels": [],
                        "context_zones": [],
                        "max_levels": 2,
                        "events": _collect_events(smc_item.get("15m"), "15M"),
                    })
                elif row == "5M" and df5_raw is not None and len(df5_raw) >= 20:
                    panels.append({
                        "tf": "5M", "df": df5_raw, "atr": atr5_now,
                        "levels": lv5,
                        "zones": zones_setup,
                        "context_levels": [],
                        "context_zones": [],
                        "max_levels": 2,
                        "events": [],
                    })
            dow_item = (item or {}).get("dow") or {}
            seg = {"up": "↑", "down": "↓"}.get(dow_item.get("seg_dir"), "—")
            if dow_item.get("seg_age") is not None:
                seg += f"{dow_item['seg_age']}根"
            stat1 = ((item or {}).get("stats") or {}).get("1h") or {}
            short = sym.replace("-USDT-SWAP", "/USDT").split(":")[0]
            # 现价用最细周期的最新收盘, 避免三行/顶部价格不一致
            hdr_price = price_now
            for _df in (df5_raw, df15_raw, d, df4_raw):
                if _df is not None and len(_df):
                    hdr_price = float(_df["close"].iloc[-1])
                    break
            bg = (item or {}).get("background") or {}
            b1 = (bg.get("1h_trend") or {}).get("direction", "—")
            b4 = (bg.get("4h_trend") or {}).get("direction", "—")
            bd = (bg.get("1d_trend") or {}).get("direction", "—")
            z = bg.get("zone") or {}
            if z.get("state") in (None, "outside"):
                zdesc = "无HTF区"
            else:
                zdesc = (f"{z.get('tf', '')}"
                         f"{_ZONE_SIDE_CN.get(z.get('side'), '')}"
                         f"·{_ZONE_STATE_CN.get(z.get('state'), '')}")
            bias_cn = _BIAS_CN.get(bg.get("bias"), bg.get("bias", "—"))
            dec_cn = _DEC_CN.get(bg.get("decision"), bg.get("decision", "—"))

            def _zone_s(tag, z):
                if not z:
                    return f"{tag} | 无"
                side_cn = _BIAS_CN.get("long" if z.get("side") == "support"
                                       else "short", "")
                return (f"{tag} | {z.get('tf', '')} | {side_cn} | "
                        f"{z.get('label', '')} | "
                        f"{_px(z['bottom'])}–{_px(z['top'])} "
                        f"({z.get('dist_atr', 0):.1f}ATR·"
                        f"{_SETUP_STATE_CN.get(z.get('state'), z.get('state', ''))})")

            setup_s = _zone_s("主", main_z)
            if alt_z:
                setup_s += f"  |  {_zone_s('备', alt_z)}"
            rs = (item or {}).get("rs") or {}
            rs_s = (f" · RS{rs['mom_pct']:.0f}"
                    if rs.get("mom_pct") is not None else "")
            fb1 = ((item or {}).get("fib") or {}).get("1h")
            if fb1:
                rs_s += (f" · 斐回调{fb1['retrace'] * 100:.1f}%"
                         + ("·带内" if fb1.get("in_band") else ""))
            vt = _vol_tag((item or {}).get("vol"))
            if vt:
                rs_s += f" · {vt}"
            st = (item or {}).get("setup") or {}
            mz = st.get("main")
            sc = (item or {}).get("score") or {}
            grade = sc.get("grade", "")
            score_v = sc.get("score") or 0
            side_cn = {"long": "多", "short": "空"}.get(
                bg.get("bias"), "—")
            dec_s = _DEC_SHORT.get(bg.get("decision"), bg.get("decision", "—"))
            trend_s = (f"1D{_TREND_CN.get(bd, bd)} "
                       f"4H{_TREND_CN.get(b4, b4)} "
                       f"1H{_TREND_CN.get(b1, b1)}")
            header = (f"{tag}{short} {_px(hdr_price)} · {side_cn}"
                      f"({bg.get('bias_source', '—')}) · {trend_s} · {dec_s}"
                      f"{rs_s}\n")
            if mz:
                eta = _eta_bars(mz)
                eh = _eta_hours(mz)
                eta_s = (f" · 约{eta}根({mz.get('eta_tf') or mz.get('tf', '')})"
                         if eta else "")
                if eh is not None:
                    eta_s += f"≈{eh:g}h"
                    bgt = float((config.get("alerts") or {}).get(
                        "holding_budget_hours", 0) or 0)
                    if bgt and eh > bgt:
                        eta_s += " 超"
                lv_s = ""
                if mz.get("stop") is not None and mz.get("target") is not None:
                    ttf = mz.get("target_tf") or ""
                    sw = _swings(mz)
                    sw_s = f"≈{sw:.1f}段" if sw is not None else ""
                    lv_s = (f" · 入{_px(float(mz['price']))}"
                            f" 止{_px(float(mz['stop']))}"
                            f" 标{_px(float(mz['target']))}"
                            f"{f'({ttf})' if ttf else ''}{sw_s}")
                    if mz.get("ext_target") is not None:
                        lv_s += (f" 延{_px(float(mz['ext_target']))}"
                                 f"({mz.get('ext_tf', '')})")
                    if mz.get("refine"):
                        lv_s += (f" · 细化{mz['refine'].get('tf', '15M')}"
                                 f"{mz['refine'].get('kind', '')}")
                header += (f"主 {mz.get('tf', '')} {mz.get('label', '')} "
                           f"{_px(float(mz['bottom']))}-"
                           f"{_px(float(mz['top']))} "
                           f"{_SETUP_STATE_CN.get(mz.get('state'), '')}"
                           f"{lv_s}"
                           f" · RR{(mz.get('rr') or 0):.1f}{eta_s}"
                           f" · {grade}{score_v:.0f}")
            else:
                header += "无 setup"
            act = _action(mz)
            act_color = _ACTION_STYLE.get(act, ("#8c8c8c",))[0]
            if mz and mz.get("stop") is not None and mz.get("target") is not None:
                tfz = str(mz.get("tf", ""))
                want = ("1H" if "1H" in tfz else
                        "15M" if "15M" in tfz else
                        "4H" if "4H" in tfz else None)
                trade = [(float(mz["price"]), "入", "#e6e6e6"),
                         (float(mz["stop"]), "止", "#ff4d4f"),
                         (float(mz["target"]),
                          f"标{mz.get('target_tf', '')}", "#52c41a")]
                if mz.get("ext_target") is not None:
                    trade.append((float(mz["ext_target"]),
                                  f"延{mz.get('ext_tf', '')}", "#95de64"))
                for p in panels:
                    if p.get("tf") == want:
                        p["trade"] = trade
            all_ev = []
            for p in panels:
                all_ev += p.get("events") or []
            all_ev.sort(key=lambda e: {"L3": 0, "L2": 1, "L1": 2}.get(
                e.get("level"), 9))
            footer = ("  |  ".join(f"{e['level']} {e['desc'][:36]}"
                                   for e in all_ev[:3])
                      or "无活跃 SMC 事件（结构图）")
            _cdir = ((config or {}).get("profile") or {}).get(
                "chart_dir", "/tmp/charts")
            out_path = os.path.join(
                _cdir,
                f"{sym.replace('/', '_').replace(':', '_')}_ladder.png")
            path = make_ladder_panel(panels, sym, out_path,
                                     header=header, footer=footer,
                                     ref_price=hdr_price,
                                     badge=act, badge_color=act_color)
        else:
            path = make_chart(d, sym, tf, levels=levels,
                              alerts=alerts, bb=bb, ma60=ma60, info=info,
                              df_1d=df1d_raw, levels_1d_chart=levels_1d_chart,
                              extra_1d=extra_1d,
                              df_15m=df15_raw, levels_15m_chart=levels_15m_chart,
                              extra_15m=extra_15m,
                              df_4h=df4_raw, levels_4h_chart=levels_4h_chart,
                              extra_4h=extra_4h,
                              extra_1h=extra_1h,
                              dow_marks=dow_marks, zones=zones_chart,
                              vp=vp_chart, show_daily=show_daily,
                              daily_overlay=daily_overlay,
                              clean_lower=clean_lower)
        if path:
            return sym, path
    except Exception as e:
        logger.warning(f"Chart {sym} failed: {e}")
    return None


def _dow_marks_for(df, max_marks: int = 10) -> list:
    """从 DataFrame 提取道氏 HH/HL 序列标记 [(idx, price, 'HH'/'HL'), ...]

    道氏: 上升趋势 = 高点持续抬升 (HH) + 低点持续抬升 (HL)。
    用 confirmed_pivots 拿全部 pivot, 遍历判断:
      - pivot high 高于前一个确认 pivot high → HH (更高高点)
      - pivot low 高于前一个确认 pivot low → HL (更高低点)
      - (下跌趋势对应 LL/LH, 但统一标 HH/HL 颜色区分: 高点黄 / 低点蓝)
    只标窗口内可见的, idx 为窗口内根数坐标 (0=最老)。
    """
    from research.structures import confirmed_pivots
    try:
        dd = df.copy()
        if "timestamp" in dd.columns:
            dd = dd.set_index("timestamp")
        dd = dd.sort_index()
        if len(dd) < 20:
            return []
        n = len(dd)
        win = 48
        hi = dd["high"].values
        lo = dd["low"].values
        pivot_hi, pivot_lo = confirmed_pivots(dd)
        marks = []
        last_hi = None
        last_lo = None
        # 只看窗口内 (尾部 win 根)
        start = max(0, n - win - 10)  # 往前多取 10 根做参考 (前一个 pivot)
        for j in range(start, n):
            if pivot_hi[j]:
                if last_hi is None or hi[j] > last_hi:
                    marks.append((j, hi[j], "HH"))  # 更高高点
                last_hi = hi[j]
            if pivot_lo[j]:
                if last_lo is None or lo[j] > last_lo:
                    marks.append((j, lo[j], "HL"))  # 更高低点
                last_lo = lo[j]
        # 转窗口坐标 + 过滤
        out = []
        for j, px, k in marks:
            x = j - (n - win)
            if 0 <= x < win:
                out.append((x, px, k))
        return out[-max_marks:]
    except Exception:
        return []


def _opportunity_score(item: dict) -> dict:
    """机会分 (0-100) — 五维: 方向/区质/就位/RR/时效 (见 setup_model.score)"""
    return score_setup(item.get("background") or {},
                       item.get("setup") or {})


def _compute_rs_map(symbols, cache, config):
    """双基准相对强弱 (BTC + 等权篮子), 每轮扫描算一次"""
    cfg = (config or {}).get("relative_strength") or {}
    if not cfg.get("enabled", True):
        return {}
    closes = {}
    for sym in symbols:
        df = cache.get_df(sym, "1h")
        if df is None or len(df) < 200:
            continue
        d = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        closes[sym] = d.set_index("timestamp")["close"]
    if len(closes) < 5:
        return {}
    return compute_rs_groups(closes, benches=cfg.get("benches"))


def _refresh_universe(symbols, cache, config, rs_map=None):
    """每日按 RS 选多头/空头候选池 (UTC 日期变更时刷新)"""
    cfg = (config or {}).get("universe") or {}
    if not cfg.get("enabled", True):
        return None
    today = datetime.utcnow().date()
    if _RS_UNIVERSE.get("date") == today and _RS_UNIVERSE.get("long"):
        return _RS_UNIVERSE
    # 优先用每日全市场筛选结果 (data/universe.json)
    try:
        import screener as _scr
        p = _scr.load_pool()
        if (p and p.get("date") == today.strftime("%Y-%m-%d")
                and len(p.get("long") or []) >= 10
                and len(p.get("short") or []) >= 10):
            _RS_UNIVERSE.update({"date": today,
                                 "long": set(p["long"]),
                                 "short": set(p["short"])})
            return _RS_UNIVERSE
    except Exception:
        pass
    if rs_map is None:
        rs_map = _compute_rs_map(symbols, cache, config)
    if not rs_map:
        return None
    pools = select_universe(rs_map, int(cfg.get("long_n", 20)),
                            int(cfg.get("short_n", 20)))
    _RS_UNIVERSE.update({"date": today, "long": pools["long"],
                         "short": pools["short"]})
    logger.info(f"[universe] {today} long={len(pools['long'])} "
                f"short={len(pools['short'])}")
    return _RS_UNIVERSE


def _rs_with_dir(rs, bg):
    """给 RS 补方向对齐分 (按 bias 取符号)"""
    out = dict(rs or {})
    if not out:
        return out
    bias = (bg or {}).get("bias")
    d = direction_score(out, bias)
    out["dir_score"] = d
    out["dir_bias"] = bias
    out["dir_verdict"] = rs_verdict(d)
    return out


def _push_signature(r):
    """推送内容签名: 等级/区域(0.1ATR 桶)/状态/主预警

    不含分数与精确价格 — 它们每轮都会小幅变化, 否则去重失效。
    """
    m = r.get("main") or {}
    a = max(float(m.get("atr") or 1.0), 1e-9)
    top = max(r["item"].get("warns") or [{"level": "L1"}],
              key=lambda x: x.get("level", "L1"))
    return (r.get("grade"), m.get("tf"),
            round(float(m.get("bottom") or 0) / a, 1),
            round(float(m.get("top") or 0) / a, 1),
            m.get("state"), top.get("level"), top.get("type"),
            round(float(top.get("price") or 0) / a, 1))


def _pa_for(r):
    """与方向一致、且价格已在区域附近的 5M PA"""
    pa = r.get("pa") or {}
    if not pa or pa.get("dir") != r.get("bias"):
        return {}
    if (r.get("main") or {}).get("state") not in ("inside", "approaching"):
        return {}
    return pa


def _push_reason(r, prev):
    """推送理由: 首推 / 变化点 / 定期更新"""
    if not prev:
        return "首推"
    ps, sig = prev.get("sig"), r.get("_sig")
    if not ps or not sig:
        return "首推"
    if sig[0] != ps[0]:
        return f"等级 {ps[0]}→{sig[0]}"
    if sig[4] != ps[4]:
        a = _SETUP_STATE_CN.get(ps[4], ps[4] or "—")
        b = _SETUP_STATE_CN.get(sig[4], sig[4] or "—")
        return f"状态 {a}→{b}"
    if sig[1] != ps[1] or (sig[2], sig[3]) != (ps[2], ps[3]):
        return "区域更新"
    if sig[5:] != ps[5:]:
        return "新事件"
    return "定期更新"


def _filter_repeats(rows, state, now_ts, cooldown=0, pa_cooldown=900):
    """内容未变 → 不推; 新 PA 或内容变化 → 推并给出理由

    cooldown: >0 时允许隔多久重推一次同样内容 (0=不重推)
    """
    out = []
    for r in rows:
        sig = _push_signature(r)
        r["_sig"] = sig
        pa = _pa_for(r)
        pa_ts = pa.get("bar_ts")
        prev = state.get(r["sym"])
        same = bool(prev and prev.get("sig") == sig)
        pa_new = (bool(pa_ts) and (not prev or prev.get("pa_ts") != pa_ts)
                  and pa.get("dir") == r.get("bias")
                  and now_ts - (prev or {}).get("pa_push_ts", 0) >= pa_cooldown)
        if same and not pa_new:
            if cooldown <= 0 or now_ts - prev.get("ts", 0) < cooldown:
                continue
        r["reason"] = (f"PA {pa.get('name', '')}" if pa_new
                       else _push_reason(r, prev))
        state[r["sym"]] = {
            "sig": sig, "ts": now_ts,
            "pa_ts": pa_ts or (prev or {}).get("pa_ts", 0),
            "pa_push_ts": (now_ts if pa_new
                           else (prev or {}).get("pa_push_ts", 0))}
        out.append(r)
    return out


def _position_ref(cache, config, one_sym):
    """仓位参考: 本金开仓比例 = 价格×风险%/(ATR_1h×杠杆)"""
    try:
        from market_phase import _atr_series
        df1 = cache.get_df(one_sym, "1h")
        if df1 is None or len(df1) < 60:
            return ""
        atr1 = float(_atr_series(df1)[-1]) or 0.0
        p1 = float(df1["close"].values[-1]) or 0.0
        if atr1 <= 0 or p1 <= 0:
            return ""
        rp = (config or {}).get("account", {}).get("risk_pct", 1)
        lv = (config or {}).get("account", {}).get("leverage", 10)
        pos_pct = p1 * rp / (atr1 * lv)
        return (f" · 仓{pos_pct:.0f}%"
                if pos_pct <= 100 else f" · 仓⚠{pos_pct:.0f}%")
    except Exception:
        return ""


def _select_pushes(warnings, max_per_side=5, require_universe=False):
    """评级排序: A 全推; B 仅区内; 多空各最多 N 个"""
    gord = {"A": 3, "B": 2, "C": 1, "D": 0}
    rows = []
    for sym, item in warnings.items():
        item["_short"] = sym.replace("-USDT-SWAP", "/USDT").split(":")[0]
        sc = item.get("score") or {}
        grade = sc.get("grade") or "D"
        if grade not in ("A", "B"):
            continue
        main_z = (item.get("setup") or {}).get("main") or {}
        bias = (item.get("background") or {}).get("bias")
        if bias not in ("long", "short"):
            continue
        # 每日候选池: 池外或方向不匹配不进推荐
        if require_universe and item.get("universe") != bias:
            continue
        # B 级只在价格已进入主区域时推送
        if grade == "B" and main_z.get("state") != "inside":
            continue
        rows.append({"sym": sym, "item": item, "grade": grade,
                     "score": float(sc.get("score") or 0),
                     "bias": bias, "main": main_z,
                     "pa": item.get("pa") or {}})
    rows.sort(key=lambda r: (gord[r["grade"]], r["score"]), reverse=True)
    per_side = {"long": 0, "short": 0}
    out = []
    for r in rows:
        if per_side[r["bias"]] >= max_per_side:
            continue
        per_side[r["bias"]] += 1
        out.append(r)
    return out


STOP_ATR_MULT = 0.5   # 止损缓冲: 区域远端 + N × 15M ATR
_TF_ORDER = ["15M", "1H", "4H", "日线"]


def _zone_targets(pool, short, bottom, top, a):
    """同一周期池里的反向目标价 (关键位 + 活跃 SMC 前沿)"""
    out = []
    for lv in (pool or {}).get("levels") or []:
        try:
            p = float(lv.price)
        except (AttributeError, TypeError, ValueError):
            continue
        if (short and p < bottom - 0.1 * a) or (
                (not short) and p > top + 0.1 * a):
            out.append(p)
    for z in (pool or {}).get("zones") or []:
        if z.get("status") not in ("fresh", "touched"):
            continue
        try:
            p = float(z["top"]) if short else float(z["bottom"])
        except (KeyError, TypeError, ValueError):
            continue
        if (short and p < bottom - 0.1 * a) or (
                (not short) and p > top + 0.1 * a):
            out.append(p)
    return out


def _attach_rr(setup, tfs, atr, atr_buf=None, pools=None,
               atr_by_tf=None):
    """给 setup 主/备选补 stop/target/rr

    目标按周期匹配: 优先同周期关键位/SMC, 没有才向更大周期找;
    更大周期的更远目标记为 ext_target (只展示, 不参与 RR)。
    止损 = 区域远端 + STOP_ATR_MULT × 15M ATR。
    """
    if not setup:
        return
    if pools is None:
        pools = {}
        for tf, key in (("1H", "1h"), ("4H", "4h"), ("日线", "日线")):
            info = tfs.get(key) or {}
            pools[tf] = {
                "levels": info.get("levels") or [],
                "zones": (info.get("smc") or {}).get("zones") or []}
    for key in ("main", "alternate"):
        z = setup.get(key)
        if not z:
            continue
        a = float(z.get("atr") or atr or 0) or 1.0
        short = z.get("side") == "resistance"
        try:
            entry = float(z["price"])
            bottom, top = float(z["bottom"]), float(z["top"])
        except (KeyError, TypeError, ValueError):
            continue
        tfz = str(z.get("tf") or "")
        primary_tf = next((t for t in ("1H", "15M", "4H", "日线")
                           if t in tfz), "1H")
        # 缓冲用主周期 ATR (1H 区域→ATR1H, 15M→ATR15)
        buf = float((atr_by_tf or {}).get(primary_tf) or atr_buf or a) or 1.0
        stop = (top + STOP_ATR_MULT * buf if short
                else bottom - STOP_ATR_MULT * buf)
        cands = _zone_targets(pools.get(primary_tf), short,
                              bottom, top, a)
        target_tf = primary_tf
        if not cands:
            idx = (_TF_ORDER.index(primary_tf)
                   if primary_tf in _TF_ORDER else 1)
            for t in _TF_ORDER[idx + 1:]:
                cands = _zone_targets(pools.get(t), short, bottom, top, a)
                if cands:
                    target_tf = t
                    break
        if cands:
            target = max(cands) if short else min(cands)
        else:
            target = entry - 1.5 * a if short else entry + 1.5 * a
            target_tf = ""
        z["stop"] = round(stop, 6)
        z["target"] = round(target, 6)
        z["target_tf"] = target_tf
        z["eta_tf"] = target_tf
        z["eta_atr"] = float((atr_by_tf or {}).get(target_tf) or a)
        z["rr"] = rr_ratio(entry, stop, target)

        # 延伸目标: 更大周期、且比主目标更远 (只展示)
        ext, ext_tf = None, ""
        idx = (_TF_ORDER.index(target_tf)
               if target_tf in _TF_ORDER else -1)
        if idx >= 0:
            for t in _TF_ORDER[idx + 1:]:
                c2 = _zone_targets(pools.get(t), short, bottom, top, a)
                if not c2:
                    continue
                v = max(c2) if short else min(c2)
                if ((short and v < target - 1e-12)
                        or ((not short) and v > target + 1e-12)):
                    ext, ext_tf = v, t
                    break
        z["ext_target"] = round(ext, 6) if ext is not None else None
        z["ext_tf"] = ext_tf


def _rel_from_levels(levels, price, atr):
    """从分类型 Level 里取最近支撑/阻力 (供 early_warning.compose)"""
    sup = res = None
    for lv in levels:
        if lv.side == "support" and lv.price <= price:
            if sup is None or lv.price > sup.price:
                sup = lv
        elif lv.side == "resistance" and lv.price > price:
            if res is None or lv.price < res.price:
                res = lv
    out = {}
    for name, lv in (("support", sup), ("resistance", res)):
        if lv is None:
            continue
        out[name] = {
            "price": float(lv.price), "side": lv.side,
            "touch": int(lv.touch), "band": float((lv.top - lv.bottom) / 2),
            "dist_atr": abs(price - lv.price) / max(atr, 1e-9),
            "kind": lv.kind, "label": lv.label,
        }
    return out


def _touches_from_levels(levels, high, low, last_bar, lookback=3):
    """最近 lookback 根内触碰的分类型位 (intrabar)"""
    out = []
    t0 = max(0, last_bar - lookback + 1)
    for lv in levels:
        for t in range(t0, last_bar + 1):
            if low[t] <= lv.top and high[t] >= lv.bottom:
                out.append({
                    "price": float(lv.price), "side": lv.side,
                    "touch": int(lv.touch),
                    "band": float((lv.top - lv.bottom) / 2),
                    "kind": lv.kind, "label": lv.label, "bar": t,
                })
                break
    out.sort(key=lambda x: (x["bar"], x["price"]))
    return out[:4]


def _breaks_from_levels(levels, close, atr, last_bar, depth=0.5):
    """收盘突破分类型位 (所有位, 不只最近一个)"""
    c = float(close[last_bar])
    a = float(atr[last_bar]) or 1.0
    out = []
    for lv in levels:
        if lv.side == "support" and c < lv.bottom - depth * a:
            out.append({
                "price": float(lv.price), "side": "support",
                "type": "支撑破", "depth": (lv.bottom - c) / a,
                "kind": lv.kind, "label": lv.label,
            })
        elif lv.side == "resistance" and c > lv.top + depth * a:
            out.append({
                "price": float(lv.price), "side": "resistance",
                "type": "阻力破", "depth": (c - lv.top) / a,
                "kind": lv.kind, "label": lv.label,
            })
    return out


def _merge_warnings(warns, tfs):
    """同一价格/方向的预警合并 (跨周期 + 结构/反应 + 关键位/SMC)

    合并后保留: 最高级别、最高周期为主; sources/also_tf 记录来源。
    """
    if not warns:
        return []
    atr = max(float((tfs.get("4h") or {}).get("atr") or 0),
              float((tfs.get("1h") or {}).get("atr") or 0), 1e-9)
    tol = 0.2 * atr

    def _side(w):
        s = str(w.get("side", "")).lower()
        if s in ("support", "支撑", "bullish"):
            return "support"
        if s in ("resistance", "阻力", "bearish"):
            return "resistance"
        return ""

    def _tf_pri(tf):
        return {"日线": 0, "4h": 1, "1h": 2, "15m": 3}.get(tf, 9)

    def _sev(w):
        base = {"L3": 3, "L2": 2, "L1": 1}.get(w.get("level", "L1"), 0)
        typ = w.get("type", "")
        if "穿透" in typ:
            base += 0.2
        elif "拒绝" in typ or "回补" in typ:
            base += 0.1
        return base

    def _src(w):
        if w.get("src") == "smc":
            return 2
        if w.get("kind") == "swing+OB":
            return 2
        return 1

    with_px, without = [], []
    for w in warns:
        side = _side(w)
        price = w.get("price")
        if not side or price is None:
            without.append(w)
        else:
            with_px.append(w)

    with_px.sort(key=lambda w: (_side(w), float(w["price"])))
    clusters = []
    for w in with_px:
        side = _side(w)
        price = float(w["price"])
        if (clusters and _side(clusters[-1][-1]) == side
                and abs(price - float(clusters[-1][-1]["price"])) <= tol):
            clusters[-1].append(w)
        else:
            clusters.append([w])

    merged = []
    for g in clusters:
        if len(g) == 1:
            out = dict(g[0])
            out.setdefault("sources", [out.get("kind") or out.get("src") or "level"])
            out.setdefault("also_tf", [out.get("tf", "")])
            merged.append(out)
            continue
        primary = max(g, key=lambda w: (-_tf_pri(w.get("tf", "")),
                                        _sev(w), _src(w)))
        out = dict(primary)
        srcs = []
        for w in g:
            s = w.get("kind") or w.get("src") or "level"
            if s not in srcs:
                srcs.append(s)
        out["sources"] = srcs
        out["also_tf"] = sorted({w.get("tf", "") for w in g
                                 if w.get("tf")})
        out["level"] = max((w.get("level", "L1") for w in g),
                           key=lambda x: {"L3": 3, "L2": 2, "L1": 1}.get(x, 0))
        # 合并后把“共振来源”写进描述, 避免只看到主来源
        src_cn = {"swing": "结构位", "reaction": "反应位",
                  "time": "时间位", "OB": "OB", "FVG": "FVG",
                  "swing+OB": "结构+OB"}
        own = primary.get("kind") or primary.get("src") or "level"
        extras = [src_cn[s] for s in srcs if s != own and s in src_cn]
        if extras:
            out["desc"] = out.get("desc", "") + " ·共振" + "/".join(
                dict.fromkeys(extras))
        merged.append(out)
    return merged + without


def _display_levels(levels, price, atr, max_total=5, max_each_side=2):
    """图面用: 同价同向的多类型条目合并成一条, 再按距离取最近几条"""
    if not levels:
        return []
    tol = 0.2 * atr
    items = sorted(levels, key=lambda x: (x.get("side", ""),
                                          float(x.get("price", 0))))
    groups = []
    for lv in items:
        p = float(lv.get("price", 0))
        side = lv.get("side", "")
        if (groups and groups[-1][-1].get("side") == side
                and abs(p - float(groups[-1][-1].get("price", 0))) <= tol):
            groups[-1].append(lv)
        else:
            groups.append([lv])
    pri = {"swing+OB": 5, "swing": 4, "reaction": 3, "time": 2}
    out = []
    for g in groups:
        primary = max(g, key=lambda x: (pri.get(x.get("kind"), 0),
                                        -abs(float(x.get("price", 0)) - price)))
        labels = []
        for x in g:
            lab = x.get("label") or x.get("kind") or "位"
            if lab not in labels:
                labels.append(lab)
        d = dict(primary)
        d["label"] = "+".join(labels)
        d["top"] = max(float(x.get("top", x.get("price", 0))) for x in g)
        d["bottom"] = min(float(x.get("bottom", x.get("price", 0))) for x in g)
        d["band"] = (d["top"] - d["bottom"]) / 2.0
        out.append(d)
    final = []
    for side in ("support", "resistance"):
        cand = [x for x in out if x.get("side") == side]
        cand.sort(key=lambda x: abs(float(x.get("price", 0)) - price))
        final += cand[:max_each_side]
    final.sort(key=lambda x: abs(float(x.get("price", 0)) - price))
    return final[:max_total]


def _tag_zone_swing(zones, levels, atr, tol_atr=0.2):
    """给与结构位重合的 OB/FVG 标签补 +swing (图面可读)"""
    if not zones:
        return
    tol = tol_atr * atr
    for z in zones:
        zside = "support" if z.get("side") == "bullish" else "resistance"
        try:
            top, bottom = float(z["top"]), float(z["bottom"])
        except (KeyError, TypeError, ValueError):
            continue
        for lv in levels or []:
            if lv.get("kind") not in ("swing", "swing+OB"):
                continue
            if lv.get("side") != zside:
                continue
            p = float(lv.get("price", 0))
            if bottom - tol <= p <= top + tol:
                if "+swing" not in z.get("label", ""):
                    z["label"] = z.get("label", "OB") + "+swing"
                break


def _price_of(x):
    try:
        return float(x["price"]) if isinstance(x, dict) else float(x.price)
    except (KeyError, TypeError, ValueError):
        return None


def _tag_zone_confluence(zones, df, atr, time_levels=None, vp_cfg=None):
    """区域叠加标签: HVN 覆盖 / 前日高低覆盖 (仅展示)"""
    if not zones or df is None or len(df) < 30 or atr is None or not len(atr):
        return
    prof = None
    try:
        prof = compute_volume_profile(
            df, lookback=int((vp_cfg or {}).get("lookback", 200)),
            n_bins=int((vp_cfg or {}).get("bins", 40)))
    except Exception:
        prof = None
    hvns = (prof or {}).get("hvns") or []
    tls = [p for p in (_price_of(x) for x in (time_levels or []))
           if p is not None]
    for z in zones:
        try:
            i = min(max(int(z.get("created_at", len(atr) - 1)), 0),
                    len(atr) - 1)
            a = float(atr[i])
            bottom, top = float(z["bottom"]), float(z["top"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(a) or a <= 0:
            continue
        tol = 0.2 * a
        meta = z.setdefault("meta", {})
        meta["hvn_overlap"] = any(
            bottom - tol <= float(h["price"]) <= top + tol for h in hvns)
        meta["time_overlap"] = any(bottom - tol <= p <= top + tol
                                   for p in tls)


def _zones_from_tfs(info):
    """把某周期的 levels + 活跃 SMC 转成 HTF 区域列表 (时间位不参与)"""
    if not info:
        return []
    out = []
    for lv in info.get("levels") or []:
        try:
            if getattr(lv, "kind", "") == "time":
                continue
            out.append({"top": float(lv.top), "bottom": float(lv.bottom),
                        "side": lv.side, "kind": lv.kind})
        except Exception:
            continue
    for z in (info.get("smc") or {}).get("zones") or []:
        if z.get("status") not in ("fresh", "touched"):
            continue
        out.append({"top": float(z["top"]), "bottom": float(z["bottom"]),
                    "side": "support" if z.get("side") == "bullish"
                    else "resistance",
                    "kind": z.get("kind", "")})
    return out


def _df15_of(cache, sym):
    """15M K线: 优先原生 15m, 否则用 5m 聚合 (只取完整 3 根一组的桶)"""
    df = cache.get_df(sym, "15m")
    if df is not None and len(df) >= 60:
        return df
    df5 = cache.get_df(sym, "5m")
    if df5 is None or len(df5) < 45:
        return None
    d = df5.copy()
    if "timestamp" in d.columns:
        d = d.sort_values("timestamp").set_index("timestamp")
    d = d.sort_index()
    try:
        agg = d.resample("15min").agg(
            {"open": "first", "high": "max", "low": "min",
             "close": "last", "volume": "sum"})
        cnt = d["close"].resample("15min").count()
    except Exception:
        return None
    agg = agg[cnt >= 3].dropna()
    if len(agg) < 60:
        return None
    return agg.reset_index()


def _keeps_context_events(profile) -> bool:
    """15M 系统只推 15M setup, 不推 1H/4H/日线的通用事件"""
    return str((profile or {}).get("name", "")).upper() != "15M"


def _attach_refine(zone, ob15, tf="15M"):
    """区域内同向的更小周期 OB/FVG → zone["refine"] (只用于执行细化)"""
    if not zone or not ob15:
        return
    want = "bullish" if zone.get("side") == "support" else "bearish"
    try:
        zt, zb = float(zone["top"]), float(zone["bottom"])
    except (KeyError, TypeError, ValueError):
        return
    best = None
    for z in ob15:
        if z.get("side") != want:
            continue
        try:
            top, bottom = float(z["top"]), float(z["bottom"])
        except (KeyError, TypeError, ValueError):
            continue
        inter = min(zt, top) - max(zb, bottom)
        if inter <= 0:
            continue
        cover = inter / max(1e-9, top - bottom)
        if cover < 0.5:
            continue
        score = (cover, -abs((top + bottom) / 2 - (zt + zb) / 2))
        if best is None or score > best[0]:
            best = (score, z)
    if best:
        z = best[1]
        zone["refine"] = {
            "tf": tf, "kind": z.get("kind", "OB"),
            "label": z.get("label", z.get("kind", "OB")),
            "top": float(z["top"]), "bottom": float(z["bottom"]),
        }


def do_scan(
    symbols: list[str],
    cache: KlineCache,
    config: dict,
    profile: dict | None = None,
) -> dict[str, dict]:
    """新版扫描 (2026-08-04 大改造): 三柱 (关键位/波动/趋势状态) → 预警

    无方向预测 (用户确认): 系统只描述"价格 vs 关键位 / 波动状态 /
    趋势段状态", 方向由人判断。
    """
    from market_phase import _atr_series
    from key_levels import (detect_levels, bollinger_bands, level_relation,
                            recent_touches, break_nearest)
    from volatility_state import vol_z, vol_state, squeeze, vol_start
    from early_warning import compose as compose_warns
    import market_structure as ms_mod

    warnings: dict[str, dict] = {}
    smc_cfg = config.get("smc", {}) or {}
    smc_on = bool(smc_cfg.get("enabled", True))
    smc_tfs = set(smc_cfg.get("timeframes", ["1h", "4h", "日线"]))
    smc_alert_tfs = set(smc_cfg.get("alert_timeframes", ["1h", "4h"]))
    base_alert_tfs = set((config.get("alerts", {}) or {}).get(
        "timeframes", ["1h", "4h"]))
    vp_cfg = config.get("volume_profile", {}) or {}
    vp_on = bool(vp_cfg.get("enabled", True))
    fib_cfg = config.get("fib", {}) or {}
    fib_on = bool(fib_cfg.get("enabled", True))
    fib_k = int(fib_cfg.get("k", 2))
    fib_min = float(fib_cfg.get("min_leg_atr", 1.5))
    vp_tfs = set(vp_cfg.get("timeframes", ["1h", "4h", "日线"]))

    # 标的层质量: 双基准相对强弱 (每轮一次)
    rs_map = {}
    try:
        rs_map = _compute_rs_map(symbols, cache, config)
    except Exception as e:
        logger.debug(f"rs map: {e}")
    # 每日 RS 候选池
    univ = None
    try:
        univ = _refresh_universe(symbols, cache, config, rs_map)
    except Exception as e:
        logger.debug(f"universe: {e}")

    def _clean_df(df):
        """防御: 时间戳排序 + 去重 (KlineCache 曾有乱序/重复污染) — 返回 (df, dup_count, last_ts)"""
        if df is None or len(df) == 0:
            return df, 0, None
        d = df.copy()
        if "timestamp" in d.columns:
            d = d.sort_values("timestamp")
            dup = int(d["timestamp"].duplicated().sum())
            d = d.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        else:
            dup = 0
        return d, dup, (d["timestamp"].iloc[-1] if len(d) and "timestamp" in d.columns else None)

    for sym in symbols:
        try:
            df_1h = cache.get_df(sym, "1h")
            df_4h = cache.get_df(sym, "4h")
            tfs: dict[str, dict] = {}
            diag: dict[str, str] = {}
            dow4h = ms_mod.compute_dow_info(df_4h)
            daily = None
            if df_4h is not None and len(df_4h) >= 60:
                try:
                    daily = ms_mod.resample_daily(df_4h)
                except Exception:
                    daily = None
            for tf, df in (("1h", df_1h), ("4h", df_4h)):
                df, dup, last_ts = _clean_df(df)
                if df is None or len(df) < 60:
                    continue
                atr = _atr_series(df)
                price = float(df["close"].values[-1])
                atr_now = float(atr[-1]) or 1.0
                n = len(df)
                # 分类型关键位: 结构位 + 反应位 + 时间位 (1H/4H)
                sw = swing_levels(df, atr)
                rz = reaction_zones(df, atr)
                tl = (time_levels(daily, price, atr)
                      if daily is not None else [])
                levels_pre = sw + rz + tl
                ma, up, lo_ = bollinger_bands(df)
                z = vol_z(atr)
                vstate = vol_state(z)
                bbw = np.abs(up - lo_) / np.maximum(np.abs(ma), 1e-9)
                rel = _rel_from_levels(levels_pre, price, atr_now)
                prev_close = float(df["close"].values[-2]) if n >= 2 else price
                tfs[tf] = {
                    "price": price,
                    "prev_close": prev_close,
                    "atr": atr_now,
                    "last_ts": last_ts,
                    "levels": levels_pre,
                    "rel": rel,
                    "touches": [],
                    "breaks": [],
                    "bb": (float(ma[-1]), float(up[-1]), float(lo_[-1])),
                    "vol_z": z,
                    "vol_state": vstate,
                    "squeeze": bool(squeeze(bbw)),
                    "vol_start": bool(vol_start(atr)),
                }
                vpt = None
                if vp_on and tf in vp_tfs:
                    try:
                        vpt = compute_volume_profile(
                            df,
                            lookback=int(vp_cfg.get("lookback", 200)),
                            n_bins=int(vp_cfg.get("bins", 40)),
                            hvn_pct=float(vp_cfg.get("hvn_pct", 70)),
                            lvn_pct=float(vp_cfg.get("lvn_pct", 30)))
                        if vpt:
                            tfs[tf]["vp"] = vpt
                    except Exception as e:
                        logger.debug(f"vp {sym} {tf}: {e}")
                if smc_on and tf in smc_tfs:
                    try:
                        si = smc_analyze(
                            df, cfg=smc_cfg, tf=tf, price=price, rel=rel,
                            dow_dir=dow4h.get("seg_dir"), vp=vpt)
                        if si["zones"]:
                            tfs[tf]["smc"] = si
                    except Exception as e:
                        logger.debug(f"smc {sym} {tf}: {e}")
                # 斐波回调: 统一以 1H 波段为基础, 纯展示回调程度
                if fib_on and tf == "1h":
                    try:
                        tfs[tf]["fib"] = fib_mod.active_leg(
                            df, atr, k=fib_k, min_leg_atr=fib_min)
                    except Exception as e:
                        logger.debug(f"fib {sym}: {e}")
                # SMC 完成后: 结构位与活跃 OB 合并, 再生成最终 touches/breaks
                ob = ((tfs[tf].get("smc") or {}).get("zones") or [])
                standalone, merged = merge_swing_ob(sw, ob, atr)
                levels_all = standalone + merged + rz + tl
                tfs[tf]["levels"] = levels_all
                tfs[tf]["rel"] = _rel_from_levels(levels_all, price, atr_now)
                tfs[tf]["touches"] = _touches_from_levels(
                    levels_all, df["high"].values, df["low"].values, n - 1)
                tfs[tf]["breaks"] = _breaks_from_levels(
                    levels_all, df["close"].values, atr, n - 1)
                diag[tf] = (f"p{price:.5g} bb({float(ma[-1]):.5g},{float(up[-1]):.5g},"
                            f"{float(lo_[-1]):.5g}) len{len(df)} dup{dup} "
                            f"sw{len(sw)} rz{len(rz)} tl{len(tl)} "
                            f"last{str(last_ts)[:19]}")
            if daily is not None and len(daily) >= 30:
                try:
                    datr = _atr_series(daily)
                    dprice = float(daily["close"].values[-1])
                    datr_now = float(datr[-1]) or 1.0
                    dn = len(daily)
                    _dma, _dup, _dlo = bollinger_bands(daily)
                    swd = swing_levels(daily, datr)
                    rzd = reaction_zones(daily, datr)
                    levels_d = swd + rzd
                    rel_d = _rel_from_levels(levels_d, dprice, datr_now)
                    tfs["日线"] = {
                        "price": dprice,
                        "prev_close": (float(daily["close"].iloc[-2])
                                       if len(daily) >= 2 else dprice),
                        "atr": datr_now,
                        "last_ts": daily.index[-1],
                        "levels": levels_d,
                        "rel": rel_d,
                        "touches": [],
                        "breaks": [],
                        "bb": (float(_dma[-1]), float(_dup[-1]), float(_dlo[-1])),
                        "vol_state": vol_state(vol_z(datr)),
                        "squeeze": False,
                        "vol_start": False,
                    }
                    vpt = None
                    if vp_on and "日线" in vp_tfs:
                        try:
                            vpt = compute_volume_profile(
                                daily,
                                lookback=int(vp_cfg.get("lookback", 200)),
                                n_bins=int(vp_cfg.get("bins", 40)),
                                hvn_pct=float(vp_cfg.get("hvn_pct", 70)),
                                lvn_pct=float(vp_cfg.get("lvn_pct", 30)))
                            if vpt:
                                tfs["日线"]["vp"] = vpt
                        except Exception as e:
                            logger.debug(f"vp {sym} 日线: {e}")
                    if smc_on and "日线" in smc_tfs:
                        try:
                            si = smc_analyze(
                                daily, cfg=smc_cfg, tf="日线", price=dprice,
                                rel=rel_d, dow_dir=dow4h.get("daily_dir"),
                                vp=vpt)
                            if si["zones"]:
                                tfs["日线"]["smc"] = si
                        except Exception as e:
                            logger.debug(f"smc {sym} 日线: {e}")
                    obd = ((tfs["日线"].get("smc") or {}).get("zones") or [])
                    standalone, merged = merge_swing_ob(swd, obd, datr)
                    levels_d = standalone + merged + rzd
                    tfs["日线"]["levels"] = levels_d
                    tfs["日线"]["rel"] = _rel_from_levels(
                        levels_d, dprice, datr_now)
                except Exception:
                    pass
            if not tfs:
                continue
            # 区域叠加标签: HVN / 前日高低
            for _tf, _dfx in (("1h", df_1h), ("4h", df_4h), ("日线", daily)):
                _info = tfs.get(_tf) or {}
                if not _info or _dfx is None or len(_dfx) < 30:
                    continue
                _tl = [lv for lv in (_info.get("levels") or [])
                       if getattr(lv, "kind", "") == "time"]
                _tag_zone_confluence(
                    (_info.get("smc") or {}).get("zones"), _dfx,
                    _atr_series(_dfx), _tl, vp_cfg)
            # ── 背景层: 1H 主导 + 4H/1D 区域切换 ──
            bg = {}
            try:
                if tfs.get("1h") and tfs.get("4h"):
                    bg = compute_background(
                        df_1h, df_4h, daily,
                        _zones_from_tfs(tfs.get("4h")),
                        _zones_from_tfs(tfs.get("日线")),
                        tfs["1h"]["atr"], tfs["4h"]["atr"],
                        (tfs.get("日线") or {}).get("atr"))
            except Exception as e:
                logger.debug(f"background {sym}: {e}")

            # ── 区域选择层: profile 固定一个区域主周期 ──
            setup = {}
            try:
                if bg and bg.get("bias") in ("long", "short"):
                    zone_tf = str((profile or {}).get("zone_tf", "1h")).lower()
                    price1 = float(df_1h["close"].iloc[-1])
                    atr1 = tfs["1h"]["atr"]
                    lv1 = tfs["1h"].get("levels") or []
                    tl1 = (time_levels(daily, price1, atr1)
                           if daily is not None else [])
                    a15, p15, lv15, ob15, tl15 = 0.0, price1, [], [], []
                    df15 = _df15_of(cache, sym)
                    if df15 is not None and len(df15) >= 60:
                        d15 = df15.copy()
                        if "timestamp" in d15.columns:
                            d15 = d15.sort_values("timestamp").reset_index(drop=True)
                        atr15 = _atr_series(d15)
                        a15 = float(atr15[-1])
                        p15 = float(d15["close"].iloc[-1])
                        sw15 = swing_levels(d15, atr15)
                        rz15 = reaction_zones(d15, atr15)
                        lv15_pre = sw15 + rz15
                        rel15 = _rel_from_levels(lv15_pre, p15, a15)
                        smc15 = {}
                        if smc_on:
                            try:
                                smc15 = smc_analyze(
                                    d15, cfg=smc_cfg, tf="15m", price=p15,
                                    rel=rel15, with_events=False)
                            except Exception:
                                smc15 = {}
                        ob15 = smc15.get("zones") or []
                        if daily is not None:
                            tl15 = time_levels(daily, p15, atr15)
                        _tag_zone_confluence(ob15, d15, atr15, tl15, vp_cfg)
                        stand15, merged15 = merge_swing_ob(sw15, ob15, atr15)
                        lv15 = stand15 + merged15 + rz15

                    # profile 决定区域主周期: 1H 系统 / 15M 系统
                    ob5 = []
                    if zone_tf == "15m":
                        df5 = cache.get_df(sym, "5m")
                        if df5 is not None and len(df5) >= 60:
                            d5 = df5.copy()
                            if "timestamp" in d5.columns:
                                d5 = d5.sort_values("timestamp").reset_index(drop=True)
                            a5 = _atr_series(d5)
                            p5 = float(d5["close"].iloc[-1])
                            try:
                                smc5 = smc_analyze(
                                    d5, cfg=smc_cfg, tf="5m", price=p5,
                                    with_events=False)
                            except Exception:
                                smc5 = {}
                            ob5 = smc5.get("zones") or []
                    use15 = (zone_tf == "15m" and a15 > 0
                             and bool(lv15 or ob15))
                    if use15:
                        zones = setup_levels(lv15, "15M", a15, p15)
                        zones += setup_smc(ob15, "15M", a15, p15,
                                           levels=lv15)
                        sel_price, sel_tl = p15, (tl15 or tl1)
                    else:
                        zones = setup_levels(lv1, "1H", atr1, price1)
                        zones += setup_smc(
                            (tfs["1h"].get("smc") or {}).get("zones"), "1H",
                            atr1, price1, levels=lv1)
                        sel_price, sel_tl = price1, tl1
                    setup = select_setup(zones, sel_tl, bg["bias"],
                                         sel_price, max_dist=4.0)
                    if use15:
                        # 15M 区域内的同向 5M OB/FVG
                        for _k in ("main", "alternate"):
                            _attach_refine(setup.get(_k), ob5, "5M")
                    else:
                        # 15M 只做细化: 1H 区域内的同向 15M OB/FVG
                        for _k in ("main", "alternate"):
                            _attach_refine(setup.get(_k), ob15, "15M")
                    pools = {
                        "15M": {"levels": lv15, "zones": ob15},
                        "1H": {"levels": lv1,
                               "zones": ((tfs.get("1h") or {}).get("smc")
                                         or {}).get("zones") or []},
                        "4H": {"levels": (tfs.get("4h") or {}).get("levels") or [],
                               "zones": ((tfs.get("4h") or {}).get("smc")
                                         or {}).get("zones") or []},
                        "日线": {"levels": (tfs.get("日线") or {}).get("levels") or [],
                                 "zones": ((tfs.get("日线") or {}).get("smc")
                                           or {}).get("zones") or []},
                    }
                    atr_by_tf = {"1H": atr1, "15M": a15,
                                 "4H": float((tfs.get("4h") or {}).get("atr") or 0),
                                 "日线": float((tfs.get("日线") or {}).get("atr") or 0)}
                    _attach_rr(setup, tfs, atr1, a15 or atr1, pools,
                               atr_by_tf)
            except Exception as e:
                logger.debug(f"setup {sym}: {e}")
            # 5M PA: 只用于推送时机
            pa = None
            try:
                from pa import detect as pa_detect
                df5 = cache.get_df(sym, "5m")
                if df5 is not None and len(df5) >= 20:
                    pa = pa_detect(df5, _atr_series(df5))
            except Exception as e:
                logger.debug(f"pa {sym}: {e}")
            # 日线只作为 4H 叠加背景, 不单独产生基础预警
            warn_tfs = ({tf: info for tf, info in tfs.items()
                         if tf in base_alert_tfs}
                        if _keeps_context_events(profile) else {})
            warns = compose_warns(sym, warn_tfs)
            # SMC (FVG/OB) 区域事件 — 只描述价格行为, 不预测方向
            smc_warns = []
            for tf, info in (tfs.items()
                             if _keeps_context_events(profile) else ()):
                si = info.get("smc")
                if not si:
                    continue
                if tf not in smc_alert_tfs:
                    continue
                # 同一周期同一根 bar 只推一次 (扫描 5m 一轮, 1h/4h/日线 bar 不变)
                bar_ts = info.get("last_ts")
                _key = (sym, tf)
                if _SMC_LAST_BAR.get(_key) == bar_ts:
                    continue
                _SMC_LAST_BAR[_key] = bar_ts
                for ev in si.get("events") or []:
                    smc_warns.append({
                        "level": ev["level"], "type": ev["type"], "tf": tf,
                        "side": ev.get("side", ""), "price": ev.get("price"),
                        "desc": ev.get("desc", ""), "src": "smc",
                        "kind": ev.get("kind", ""),
                    })
            if smc_warns:
                warns = (warns or []) + smc_warns
            # Volume Profile (HVN/LVN/POC) 行为事件
            vp_warns = []
            for tf, info in (tfs.items()
                             if _keeps_context_events(profile) else ()):
                vpt = info.get("vp")
                if not vpt:
                    continue
                bar_ts = info.get("last_ts")
                _key = (sym, tf)
                if _VP_LAST_BAR.get(_key) == bar_ts:
                    continue
                _VP_LAST_BAR[_key] = bar_ts
                for ev in vp_events(
                        vpt, price=info["price"], atr=info["atr"],
                        prev_price=info.get("prev_close"), cfg=vp_cfg):
                    vp_warns.append({
                        "level": ev["level"], "type": ev["type"], "tf": tf,
                        "side": ev.get("side", ""), "price": ev.get("price"),
                        "desc": ev.get("desc", ""), "src": "vp",
                        "kind": ev.get("kind", ""),
                    })
            if vp_warns:
                warns = (warns or []) + vp_warns
            warns = _merge_warnings(warns or [], tfs)
            # 每日候选池归属 (多/空/池外)
            univ_side = None
            if univ:
                univ_side = ("long" if sym in univ["long"]
                             else "short" if sym in univ["short"] else None)
            # ── 背景/setup 过滤: 只推与 bias 同向且区域就位的预警 ──
            sf_cfg = (config.get("alerts") or {}).get("setup_filter") or {}
            bg_bias = (bg or {}).get("bias")
            if sf_cfg.get("enabled", False) and (bg or {}).get("bias") is not None:
                atr_f = float((tfs.get("1h") or {}).get("atr") or 1.0)
                warns, n_drop = filter_setup_warns(
                    warns or [], bg_bias, setup, atr_f, sf_cfg)
                diag["filter"] = f"bias{bg_bias} drop{n_drop}"
                main_z = (setup or {}).get("main") or {}
                prev_st = _SETUP_STATE.get(sym)
                st_now = main_z.get("state")
                _SETUP_STATE[sym] = st_now
                # 池外方向不推方向性预警 (仍记录, 供对比)
                if univ:
                    if bg_bias in ("long", "short") and univ_side != bg_bias:
                        warns = [w for w in (warns or [])
                                 if w.get("level") == "L3"
                                 or "穿透" in str(w.get("type", ""))]
                        logger.debug(f"[shadow] {sym} bias={bg_bias} "
                                     f"pool={univ_side} (not pushed)")
                # 状态变化才推: 等待→接近 (L1), 接近→区内 (L2)
                if (sf_cfg.get("push_zone_entry", True) and main_z
                        and st_now != prev_st
                        and st_now in ("approaching", "inside")
                        and (univ is None or univ_side == bg_bias)):
                    side_cn = ("多" if main_z.get("side") == "support"
                               else "空")
                    if st_now == "inside":
                        lvl, typ, verb = "L2", "进入区域", "进入"
                    else:
                        lvl, typ, verb = "L1", "接近区域", "接近"
                    dist_s = (f"{float(main_z.get('dist_atr') or 0):.1f}ATR"
                              if st_now == "approaching" else "区内")
                    warns = (warns or []) + [{
                        "level": lvl, "type": typ,
                        "tf": main_z.get("tf", ""),
                        "side": main_z.get("side"),
                        "price": (float(main_z["bottom"])
                                  + float(main_z["top"])) / 2,
                        "desc": (f"{side_cn}单{verb}{main_z.get('tf', '')}"
                                 f"主区域 {_px(float(main_z['bottom']))}-"
                                 f"{_px(float(main_z['top']))} ({dist_s})"),
                        "src": "setup", "kind": "setup"}]
            # 等待区小时摘要用快照 (所有标的)
            try:
                _LAST_SETUP[sym] = {
                    "short": sym.replace("-USDT-SWAP", "/USDT").split(":")[0],
                    "bias": (bg or {}).get("bias"),
                    "source": (bg or {}).get("bias_source"),
                    "decision": (bg or {}).get("decision"),
                    "main": (setup or {}).get("main"),
                    "rs": _rs_with_dir(rs_map.get(sym), bg),
                    "universe": univ_side,
                    "pa": pa,
                    "price": float((tfs.get("1h") or {}).get("price") or 0),
                }
            except Exception:
                pass
            if warns:
                # 推荐标的多周期状态 (仅对预警标的计算 — 性能)
                dow_h1 = ms_mod.compute_dow_info(df_1h)
                daily_df = None
                if df_4h is not None and len(df_4h) >= 60:
                    try:
                        daily_df = ms_mod.resample_daily(df_4h)
                    except Exception:
                        daily_df = None
                dow_daily = (ms_mod.compute_dow_info(daily_df)
                             if daily_df is not None and len(daily_df) >= 30 else {})
                stats = {}
                for tf, dfx in (("日线", daily_df), ("4h", df_4h), ("1h", df_1h)):
                    st = ms_mod.stat_state(dfx)
                    if st:
                        stats[tf] = st
                # 每周期最近位带距离 (ATR 归一, 取最近一侧)
                dists = {}
                for tf, info in tfs.items():
                    rel = info.get("rel") or {}
                    dmin = None
                    for side in ("support", "resistance"):
                        lv = rel.get(side)
                        if lv and (dmin is None or lv["dist_atr"] < dmin):
                            dmin = lv["dist_atr"]
                    if dmin is not None:
                        dists[tf] = round(float(dmin), 2)
                # 一致性 (A6d): 日线段方向 vs 4H 段方向
                cons = ""
                dd = dow_daily.get("seg_dir")
                d4 = dow4h.get("seg_dir")
                if dd in ("up", "down") and d4 in ("up", "down"):
                    cons = "顺风" if dd == d4 else "逆风"
                elif dd in ("up", "down") or d4 in ("up", "down"):
                    cons = "单边"
                diag["日线"] = (f"daily_len={len(daily_df) if daily_df is not None else 0} "
                               f"dow={dow_daily.get('seg_dir', '?') if dow_daily else 'EMPTY'}")
                item = {"warns": warns, "dow": dow4h,
                        "dow_daily": dow_daily, "dow_h1": dow_h1,
                        "stats": stats, "dists": dists, "cons": cons,
                        "smc": {tf: info["smc"] for tf, info in tfs.items()
                                if info.get("smc")},
                        "vp": {tf: info["vp"] for tf, info in tfs.items()
                               if info.get("vp")},
                        "fib": {tf: info["fib"] for tf, info in tfs.items()
                                if info.get("fib")},
                        "background": bg,
                        "setup": setup,
                        "rs": _rs_with_dir(rs_map.get(sym), bg),
                        "universe": univ_side,
                        "pa": pa,
                        "vol": {"z": (tfs.get("1h") or {}).get("vol_z"),
                                "state": (tfs.get("1h") or {}).get("vol_state"),
                                "squeeze": (tfs.get("1h") or {}).get("squeeze"),
                                "start": (tfs.get("1h") or {}).get("vol_start")},
                        "diag": diag}
                item["score"] = _opportunity_score(item)
                warnings[sym] = item
        except Exception as e:
            logger.debug(f"scan warn error {sym}: {e}")
    return warnings

def _level_quality(lvl, overlap4h: bool) -> str:
    """关键位质量分 (研究: age 200-400最优 + touch≥3 + 4H重叠 → 单调 53.8→62.1%)"""
    sc = 0
    if 200 <= lvl.age_bars < 400:
        sc += 2
    elif lvl.age_bars >= 100:
        sc += 1
    if lvl.touch_count >= 5:
        sc += 1
    elif lvl.touch_count >= 3:
        sc += 0.5
    if overlap4h:
        sc += 1.5
    return "高" if sc >= 3 else "中" if sc >= 1.5 else "低"


def _enrich_alert(alert: Alert, tf_ind: dict, sym: str,
                  sym_alerts: list[Alert] | None = None,
                  dow_info: dict | None = None):
    check = []

    # ── 信号共振 ──
    if sym_alerts:
        same_tf_dir = [a for a in sym_alerts
                       if a.timeframe == alert.timeframe
                       and a.direction == alert.direction
                       and a.signal_type != alert.signal_type]
        if len(same_tf_dir) >= 2:
            alert.confidence = min(alert.confidence * 1.15, 1.0)
            check.append(f"✓共振{len(same_tf_dir)+1}信")
        elif len(same_tf_dir) >= 1:
            alert.confidence = min(alert.confidence * 1.08, 1.0)

    # ── 1H 方向 ──
    ind_1h = tf_ind.get("1h", {})
    dir_1h = ind_1h.get("ma_alignment", "neutral") if ind_1h else "neutral"
    if ind_1h:
        alert.meta["1h_ma"] = "多头排列" if dir_1h == "bullish" else "空头排列" if dir_1h == "bearish" else "均线交叉"
        alert.meta["1h_adx"] = f"{ind_1h.get('adx', 0) or 0:.0f}"
        alert.meta["1h_bb"] = ind_1h.get("bb_state", "unknown")

    # ── 数据新鲜度 ──
    ind_5m = tf_ind.get("5m", {})
    df_5m = ind_5m.get("df")
    is_stale = False
    if df_5m is not None and len(df_5m) > 0:
        latest_ts = df_5m["timestamp"].iloc[-1]
        age_min = (datetime.now() - latest_ts).total_seconds() / 60
        if age_min > 15:
            is_stale = True
    if is_stale:
        alert.meta["stale_data"] = True
        check.append("⚠数据陈旧")

    # ── 1H 方向确认 (回测: 1H 方向在 4H bias 下无增量, 仅作展示不过滤) ──
    sig_dir = alert.direction
    if dir_1h in ("bullish", "bearish"):
        if (dir_1h == "bullish" and sig_dir == "long") or (dir_1h == "bearish" and sig_dir == "short"):
            check.append("✓方向")
        else:
            check.append("?方向(1H逆)")
    else:
        check.append("?方向")

    # ── 4H 大结构边界 (提前检测, 供趋势判断参考) ──
    ind_4h = tf_ind.get("4h", {})
    current_price = (ind_1h or tf_ind.get("5m", {})).get("close") if ind_1h else None
    atr_4h = ind_4h.get("atr") or 1
    has_4h_boundary = False
    df_4h = ind_4h.get("df")
    if df_4h is not None and len(df_4h) >= 20 and current_price:
        levels_4h = find_swing_levels(df_4h, lookback=50)
        for lvl in levels_4h:
            if lvl.touch_count >= 2 and abs(current_price - lvl.price) <= atr_4h * 1.0:
                alert.meta["4h_boundary"] = f"4H{lvl.side}{lvl.price:.5g}"
                has_4h_boundary = True
                check.append("⚠4H边界")
                break

    # ── 宏观趋势: 4H bias (修复未来函数后: 真实 edge +1.9pp, 弱但方向正确) ──
    bias = _symbol_bias(tf_ind)
    alert.details["macro_bias"] = bias
    counter = (bias == "long" and sig_dir == "short") or (bias == "short" and sig_dir == "long")
    if bias != "neutral" and not counter:
        check.append("✓趋势")
    elif bias == "neutral":
        check.append("?无趋势")
    else:
        # bias 相反 — 修复后 49.2% 略负, 监控保留但标记 (不做硬过滤)
        check.append("⚠逆趋势")

    # ── 场景引擎 (3年1094天平衡数据验证: 顺大逆小是唯一稳定edge) ──
    # episode=日线顺势+4H逆向(最优) | follow=全顺势 | counter=逆日线(低期望)
    scene = scene_of(alert.direction, ind_4h, bias)
    alert.details["scene"] = scene
    if scene in SCENE_WR:
        label, wr = SCENE_WR[scene]
        alert.meta["scene"] = f"{label} {wr}"
        boost = SCENE_BOOST.get(scene, 1.0)
        alert.confidence = min(alert.confidence * boost, 1.0)
        if scene.startswith("episode"):
            check.append(f"✓{label} {wr}")
        elif scene.startswith("follow"):
            check.append(f"✓{label} {wr}")
        else:
            check.append(f"⚠{label} {wr}")

    # ── BB 反转环境补充 (3年: 日线空/中性 + 上轨破轨 = 68% 稳定, 中性也成立) ──
    if alert.signal_type == "bb_reversal":
        if bias == "neutral" and scene == "neutral":
            alert.meta["scene"] = "回归 68%"
            check.append("✓回归 68%")
        elif bias == "short":
            alert.confidence = min(alert.confidence * 1.05, 1.0)

    # ── 真实确认的毒药组合 (修复后回测 1:1 胜率, 监控标记+轻度降权) ──
    # fakeout/long 45.1% | 1H空头+做多 46.1%
    if alert.signal_type == "fakeout" and sig_dir == "long":
        check.append("⚠fakeout多")
        alert.confidence = min(alert.confidence * 0.85, 1.0)
    if dir_1h == "bearish" and sig_dir == "long":
        check.append("⚠逆1H抄底")
        alert.confidence = min(alert.confidence * 0.90, 1.0)

    # ── S/R + SL/TP/RR ──
    ind_base = ind_1h or tf_ind.get("5m", {})
    current_price = ind_base.get("close")
    atr_1h = ind_base.get("atr") or 1
    atr_5m = (tf_ind.get("5m") or {}).get("atr") or 1

    sr_info = {}
    df_1h = (ind_1h or {}).get("df")
    if df_1h is not None and current_price:
        # lookback=600: 质量分年龄维度需要 200-400 根历史 (研究结论)
        levels = find_swing_levels(df_1h, lookback=600)
        support, resistance = get_nearest_levels(levels, current_price)

        if support:
            p = support.price
            dist_a = abs(current_price - p) / max(atr_1h, 1e-9)
            dist_lbl = "近" if dist_a <= 0.5 else "远" if dist_a >= 1.5 else ""
            q = _level_quality(support, has_4h_boundary)
            alert.meta["support"] = f"{fmt_price(p, atr_1h)}({support.strength},{support.touch_count}触{dist_lbl}质{q})"
            sr_info["support"] = support
        if resistance:
            p = resistance.price
            dist_a = abs(current_price - p) / max(atr_1h, 1e-9)
            dist_lbl = "近" if dist_a <= 0.5 else "远" if dist_a >= 1.5 else ""
            q = _level_quality(resistance, has_4h_boundary)
            alert.meta["resistance"] = f"{fmt_price(p, atr_1h)}({resistance.strength},{resistance.touch_count}触{dist_lbl}质{q})"
            sr_info["resistance"] = resistance

        # ── 类型A: 最近极值贴位 (研究: 贴而未破 63.7-67.1% vs 刚跌破 31-40%) ──
        rec = find_recent_extremes(df_1h, lookback=600)
        touch_type = None
        touch_dist = None
        if alert.direction == "long" and rec["low"] is not None:
            d = (current_price - rec["low"][1]) / max(atr_1h, 1e-9)
            if -0.5 <= d <= 0.5:
                touch_dist = d
                touch_type = "A_贴位未破" if d >= 0 else "A_位已破"
        elif alert.direction == "short" and rec["high"] is not None:
            d = (rec["high"][1] - current_price) / max(atr_1h, 1e-9)
            if -0.5 <= d <= 0.5:
                touch_dist = d
                touch_type = "A_贴位未破" if d >= 0 else "A_位已破"
        if touch_type is not None and touch_dist is not None:
            alert.meta["touch_type"] = touch_type
            if touch_type == "A_贴位未破":
                check.append(f"✓贴位{touch_dist:.1f}ATR")
                if scene.startswith("episode"):
                    alert.confidence = min(alert.confidence * 1.05, 1.0)
                    base_scene = alert.meta.get("scene", "")
                    alert.meta["scene"] = f"{base_scene}·贴位65-67%"
            else:
                check.append(f"⚠位已破{touch_dist:.1f}ATR")
                alert.confidence = min(alert.confidence * 0.90, 1.0)

        pos_in_range = None
        if support and resistance and resistance.price > support.price:
            pos_in_range = (current_price - support.price) / (resistance.price - support.price)
        if alert.direction == "long" and support:
            if pos_in_range is not None and pos_in_range >= 0.7:
                check.append("?远S/R")
            elif pos_in_range is not None and pos_in_range <= 0.3:
                check.append("✓近支撑")
            elif support.touch_count >= 2:
                check.append("✓有支撑")
            else:
                check.append("?无支撑")
        elif alert.direction == "short" and resistance:
            if pos_in_range is not None and pos_in_range <= 0.3:
                check.append("?远S/R")
            elif pos_in_range is not None and pos_in_range >= 0.7:
                check.append("✓近阻力")
            elif resistance.touch_count >= 2:
                check.append("✓有阻力")
            else:
                check.append("?无阻力")
        else:
            check.append("?边界")

        # ── 第一批: 市场结构标签 (A6 道氏段 + B 关键位, 2026-08-04, 描述性) ──
        if dow_info:
            seg_dir = dow_info.get("seg_dir", "")
            age = dow_info.get("seg_age")
            if seg_dir in ("up", "down") and age is not None:
                surv = dow_info.get("seg_surv", 1.0)
                seg_lbl = "上升" if seg_dir == "up" else "下降"
                alert.meta["4h_seg"] = f"{seg_lbl}段{age}根(存活{surv:.0%})"
                check.append(f"4H段{age}根")
                if age > 25:
                    check.append("⚠4H段老")
                pos = dow_info.get("seg_pos")
                if pos is not None:
                    pos_lbl = "早" if pos < 0.33 else ("晚" if pos > 0.67 else "中")
                    alert.meta["seg_pos"] = pos_lbl
                    if pos_lbl == "晚":
                        check.append("?段晚期")
            cons = dow_info.get("daily_cons", "")
            if cons:
                alert.meta["daily_cons"] = cons
                check.append(f"{'✓' if cons == '顺风' else '?'}{cons}")
        # B1 区间内 (简化: 成对位带间距 ≤2.5×ATR) / B2 触碰释放
        if market_structure.check_range_bounds(levels, current_price, atr_1h):
            alert.meta["in_range"] = "区间"
            check.append("✓区间")
        touch = market_structure.check_recent_touch(levels, df_1h)
        if touch is not None:
            alert.meta["recent_touch"] = f"{touch.side}触"
            check.append("⚡触位")

    # ── SL/TP/RR (3年1094天验证参数: 按场景给可达目标, SL下限1×1H ATR防RR虚高) ──
    entry_price = current_price or ind_base.get("close") or 0
    sl = tp = 0
    atr_sl_buffer = 0.1
    scene = alert.details.get("scene", "neutral")
    if alert.signal_type == "bb_reversal":
        # BB反转 (3年68%稳定): 高胜率小目标 1:1 — TP=0.5×1H ATR, SL=0.5×1H ATR
        atr_tp_mult = 0.5
        sl_min = atr_1h * 0.5
    elif scene.startswith("episode"):
        # 顺日逆时: TP=2×1H ATR 吃完整波段 (3年57-61%), SL≥1×1H ATR 保RR真实
        atr_tp_mult = 2.0
        sl_min = atr_1h * 1.0
    elif scene.startswith("follow"):
        atr_tp_mult = 1.5
        sl_min = atr_1h * 1.0
    else:
        # 逆势/中性: 保守小目标 (低期望场景)
        atr_tp_mult = 1.0
        sl_min = atr_1h * 1.0

    if alert.direction == "long":
        sl = sr_info["support"].price - atr_1h * atr_sl_buffer if "support" in sr_info else entry_price - atr_5m * 1.5
        tp = entry_price + atr_1h * atr_tp_mult
        # SL 距离下限: 按场景 (bb_reversal 0.5 / 其余 1.0) — SL太近→RR虚高→实盘被噪声打掉
        if entry_price - sl < sl_min:
            sl = entry_price - sl_min
        if tp <= sl or tp <= entry_price:
            tp = entry_price + atr_1h * atr_tp_mult
    elif alert.direction == "short":
        sl = sr_info["resistance"].price + atr_1h * atr_sl_buffer if "resistance" in sr_info else entry_price + atr_5m * 1.5
        tp = entry_price - atr_1h * atr_tp_mult
        if sl - entry_price < sl_min:
            sl = entry_price + sl_min
        if tp >= sl or tp >= entry_price:
            tp = entry_price - atr_1h * atr_tp_mult
    else:
        sl = entry_price - atr_5m * 1.5
        tp = entry_price + atr_1h * 1.5

    alert.meta["sl"] = fmt_price(sl, atr_1h)
    alert.meta["tp"] = fmt_price(tp, atr_1h)
    sl_dist = abs(entry_price - sl)
    tp_dist = abs(tp - entry_price)
    rr = tp_dist / sl_dist if sl_dist > 0 else 0
    # RR 上限标注: 超3 提示低胜率 (RR虚高不可达)
    if rr > 3.0:
        alert.meta["rr"] = f"3.0+:1(低胜率)"
    else:
        alert.meta["rr"] = f"{rr:.1f}:1"

    # ── 最优入场 ──
    opt_entry_price = None
    opt_rr_val = 0
    touches = 0
    if entry_price > 0 and atr_1h > 0:
        if alert.direction == "long" and "support" in sr_info:
            support_lvl = sr_info["support"]
            touches = support_lvl.touch_count
            opt_entry_price = support_lvl.price
            if opt_entry_price < entry_price:
                opt_sl = opt_entry_price - atr_1h * atr_sl_buffer
                opt_tp = opt_entry_price + atr_1h * atr_tp_mult
                if opt_tp > opt_entry_price and opt_sl < opt_entry_price:
                    opt_rr_val = (opt_tp - opt_entry_price) / (opt_entry_price - opt_sl)
        elif alert.direction == "short" and "resistance" in sr_info:
            resistance_lvl = sr_info["resistance"]
            touches = resistance_lvl.touch_count
            opt_entry_price = resistance_lvl.price
            if opt_entry_price > entry_price:
                opt_sl = opt_entry_price + atr_1h * atr_sl_buffer
                opt_tp = opt_entry_price - atr_1h * atr_tp_mult
                if opt_tp < opt_entry_price and opt_sl > opt_entry_price:
                    opt_rr_val = (opt_entry_price - opt_tp) / (opt_sl - opt_entry_price)

        opt_dist_atr = abs(opt_entry_price - entry_price) / max(atr_1h, 1e-9) if opt_entry_price else 99
        # 只建议近防线挂单 (≤0.5×1H ATR 等得到) — 远防线不显示挂单 (现价入场即可)
        if (opt_entry_price and opt_dist_atr <= 0.5
                and opt_rr_val > rr and opt_rr_val >= 1.2):
            alert.meta["opt_entry"] = fmt_price(opt_entry_price, atr_1h)
            alert.meta["opt_rr"] = f"{opt_rr_val:.1f}:1"
            alert.meta["opt_dist"] = f"{opt_dist_atr:.1f}ATR"
            if touches >= 3:
                check.append("🔵左侧挂单(近)")
            elif touches >= 2:
                check.append("🟡右侧等K@防线(近)")
            else:
                check.append("⚠防线弱·RR高")

    # ── 成交量分布防线 ──
    if df_1h is not None and current_price:
        try:
            vp = compute_volume_profile(df_1h)
            if vp:
                vp_nodes = get_nearest_nodes(vp, current_price)
                if vp_nodes["support"]:
                    p = vp_nodes["support"]["price"]
                    alert.meta["vp_support"] = f"{fmt_price(p, atr_1h)}(量节点)"
                if vp_nodes["resistance"]:
                    p = vp_nodes["resistance"]["price"]
                    alert.meta["vp_resistance"] = f"{fmt_price(p, atr_1h)}(量节点)"

                if touches == 2 and opt_entry_price:
                    upgraded = False
                    if alert.direction == "long" and "support" in sr_info:
                        if vp_nodes["support"]:
                            dist = abs(vp_nodes["support"]["price"] - sr_info["support"].price)
                            if dist <= atr_1h * 0.5:
                                if "🟡右侧等K@防线" in check:
                                    check.remove("🟡右侧等K@防线")
                                check.append("🔵左侧挂单(量升级)")
                                upgraded = True
                    elif alert.direction == "short" and "resistance" in sr_info:
                        if vp_nodes["resistance"]:
                            dist = abs(vp_nodes["resistance"]["price"] - sr_info["resistance"].price)
                            if dist <= atr_1h * 0.5:
                                if "🟡右侧等K@防线" in check:
                                    check.remove("🟡右侧等K@防线")
                                check.append("🔵左侧挂单(量升级)")
                                upgraded = True
                    if upgraded:
                        alert.details["vp_upgrade"] = True
        except Exception:
            pass

    # ── 仓位参考: 1%本金风险 / 实际止损距离 (3年: 与SL匹配, 小目标仓位自动放大) ──
    try:
        risk_pct = 1
        leverage = 10
        risk_dist = sl_dist if sl_dist > 0 else atr_1h * 1.0
        if entry_price > 0 and risk_dist > 0:
            pos_pct = entry_price * risk_pct / (risk_dist * leverage)
            alert.meta["margin"] = f"参考{pos_pct:.0f}%({leverage}x {risk_dist/atr_1h:.1f}ATR)" if pos_pct <= 100 else f"⚠波大参考{pos_pct:.0f}%"
    except Exception:
        pass

    if rr >= 1.5:
        check.append("✓盈亏比")
    elif rr >= 1.2:
        check.append("⚠盈亏比")
    else:
        check.append("✗盈亏比")

    # ── 压缩 ──
    comp_bars = ind_base.get("compression_bars", 0)
    if comp_bars >= 6:
        check.append(f"✓压缩{comp_bars}根")
    elif comp_bars >= 3:
        check.append(f"⚠压缩{comp_bars}根")

    # ── 压缩蓄力增强 ──
    if is_compressing(ind_base):
        alert.confidence = min(alert.confidence * 1.10, 1.0)
        alert.details["compression_boost"] = True
        check.append("⚡蓄力中")

    vr_5m = ind_base.get("volume_ratio") or 1
    if vr_5m >= 1.5:
        check.append(f"✓放量{vr_5m:.1f}x")

    # ── Pinbar 成型 ──
    pinbar_5m = ind_5m.get("pinbar")
    atr_5m = ind_5m.get("atr") or 1
    if pinbar_5m and current_price and atr_5m and vr_5m:
        near_sr = False
        if alert.direction == "long" and pinbar_5m == "bullish" and "support" in sr_info:
            dist = current_price - sr_info["support"].price
            near_sr = 0 <= dist <= atr_5m
        elif alert.direction == "short" and pinbar_5m == "bearish" and "resistance" in sr_info:
            dist = sr_info["resistance"].price - current_price
            near_sr = 0 <= dist <= atr_5m
        if near_sr and vr_5m >= 1.2:
            alert.severity = "critical"
            alert.details["setup"] = True
            check.append("✅成型·Pinbar")

    # ── 波动状态 × 插曲 (3年20标的验证: 高波动插曲 62.7% / 常态 56.3% / 低波动 53.4%) ──
    # atr_ratio = 当前1H ATR / 过去90根均值
    try:
        df_1h_v = (ind_1h or {}).get("df")
        scene_now = alert.details.get("scene", "neutral")
        if scene_now in ("episode_long", "episode_short") and df_1h_v is not None and len(df_1h_v) >= 95:
            from market_phase import _atr_series as _atr_s
            atr_v = _atr_s(df_1h_v.tail(95).reset_index(drop=True))
            if len(atr_v) > 90 and atr_v[-1] > 0:
                atr_ma_v = float(np.mean(atr_v[-91:-1]))
                atr_ratio = atr_v[-1] / atr_ma_v if atr_ma_v > 0 else 1.0
                if atr_ratio >= 1.3:
                    check.append(f"✓高波动插曲 {atr_ratio:.1f}x")
                    alert.confidence = min(alert.confidence * 1.05, 1.0)
                elif atr_ratio < 0.7:
                    check.append(f"⚠低波动插曲 {atr_ratio:.1f}x")
                    alert.confidence = min(alert.confidence * 0.95, 1.0)
    except Exception:
        pass

    # ── 深回调提示 (3年验证: 4H深度>2ATR 的插曲做多更优 55.2% vs 浅回调 54.2%) ──
    try:
        close_4h_v = ind_4h.get("close")
        ma20_4h_v = ind_4h.get("ma20")
        atr_4h_v = ind_4h.get("atr") or 1
        scene_now = alert.details.get("scene", "neutral")
        if scene_now in ("episode_long", "episode_short") and close_4h_v and ma20_4h_v and atr_4h_v > 0:
            dev_4h = abs(close_4h_v - ma20_4h_v) / atr_4h_v
            if dev_4h >= 1.5:
                check.append(f"✓深回调{dev_4h:.1f}ATR")
                alert.confidence = min(alert.confidence * 1.03, 1.0)
    except Exception:
        pass

    # ── 4大币 5M反转K执行确认 (3年5M验证: 仅BTC/ETH/SOL/BNB +2.4pp, 其余币无效) ──
    if sym in ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT"):
        body_dir_5m = ind_5m.get("body_dir")
        body_pct_5m = ind_5m.get("body_pct", 0)
        pinbar_5m = ind_5m.get("pinbar")
        want_bear = alert.direction == "short"
        rev_ok = False
        if want_bear:
            rev_ok = (pinbar_5m == "bearish") or (body_dir_5m == "bearish" and body_pct_5m >= 0.6)
        else:
            rev_ok = (pinbar_5m == "bullish") or (body_dir_5m == "bullish" and body_pct_5m >= 0.6)
        if rev_ok:
            check.append("✅5M反转K确认")
            alert.meta["exec"] = "5M已确认"
            alert.confidence = min(alert.confidence * 1.04, 1.0)
        else:
            check.append("⏳等5M反转K")
            alert.meta["exec"] = "等5M反转K"

    # ── 多周期 RS 独立评分 ──
    rs_dict = alert.details.get("rs_scores", {})
    if rs_dict:
        level_label = {"strong": "🟢", "mild_strong": "🔵", "neutral": "⚪", "mild_weak": "🟠", "weak": "🔴"}
        parts = []
        marks = []
        for tf_display, tf_key in [("5m", "5m"), ("1H", "1h"), ("4H", "4h")]:
            d = rs_dict.get(tf_key, {})
            if not d:
                continue
            score = d.get("score", 0)
            icon = level_label.get(d.get("level", ""), "")
            parts.append(f"{icon}{tf_display}{score:+.0f}")
            marks.append(score)

        alert.meta["rs"] = " ".join(parts) if parts else ""

        # ── RS 方向一致性 (416天回测: 全顺势组合下 RS与方向相反是危险信号) ──
        # bull×bull×bull 顺RS 52.6% vs 逆RS 46.5% | bear×bull×bull 顺RS 67.6% vs 逆RS 62.5%
        rs_4h_score = (rs_dict.get("4h") or {}).get("score", 0)
        rs_dir_ok = (alert.direction == "long" and rs_4h_score > 0) or \
                    (alert.direction == "short" and rs_4h_score < 0)
        bias_ok = alert.details.get("macro_bias") == alert.direction
        h1_ok = (dir_1h == "bullish" and alert.direction == "long") or \
                (dir_1h == "bearish" and alert.direction == "short")
        if bias_ok and h1_ok and not rs_dir_ok:
            check.append("⚠RS逆势")
            alert.confidence = min(alert.confidence * 0.90, 1.0)
        elif bias_ok and h1_ok and rs_dir_ok:
            check.append("✓RS同向")

        # ── RS 位置依赖 (3年验证: RS价值取决于所处场景) ──
        # 顺日逆时(回调)中 RS强 = 抗跌性好 → 做多加分 (57.1%)
        # 全顺势中   RS强 = 过冲高潮   → 做多减分 (52.8%)
        # 日线空 + RS<-60 (极端弱势) → 做空加分 (58.3%)
        scene = alert.details.get("scene", "neutral")
        rs_4h_val = (rs_dict.get("4h") or {}).get("score", 0)
        if scene == "episode_long" and rs_4h_val > 60:
            check.append("✓抗跌")
            alert.confidence = min(alert.confidence * 1.05, 1.0)
        elif scene == "follow_long" and rs_4h_val > 60:
            check.append("⚠过冲")
            alert.confidence = min(alert.confidence * 0.93, 1.0)
        elif scene == "follow_short" and rs_4h_val < -60:
            check.append("✓弱势延续")
            alert.confidence = min(alert.confidence * 1.04, 1.0)
        elif scene == "episode_short" and rs_4h_val < -60:
            check.append("✓极弱")
            alert.confidence = min(alert.confidence * 1.05, 1.0)

        # 每周期独立增强: 方向与信号匹配的 TF 越多, 置信度越高
        agree_count = 0
        for s in marks:
            if (alert.direction == "long" and s > 0) or (alert.direction == "short" and s < 0):
                agree_count += 1
        if agree_count >= 3:
            alert.confidence = min(alert.confidence * 1.05, 1.0)
            check.append("✓RS三重")
        elif agree_count >= 2:
            alert.confidence = min(alert.confidence * 1.03, 1.0)
            check.append("✓RS双周期")

    # ── 量能耗尽 ──
    body_pct_5m = ind_5m.get("body_pct", 1)
    vr_5m_val = ind_5m.get("volume_ratio") or 1
    if body_pct_5m < 0.3 and vr_5m_val >= 2.5:
        check.append("⚠量能耗尽")

    # ── ATR 移动止损 ──
    if entry_price > 0 and atr_1h > 0:
        if alert.direction == "long":
            move_price = entry_price + atr_1h * 2
            if tp > entry_price and move_price < tp:
                alert.meta["trailing"] = f"移损@{fmt_price(entry_price+atr_1h*0.5, atr_1h)}(+2ATR移保本)"
        elif alert.direction == "short":
            move_price = entry_price - atr_1h * 2
            if tp < entry_price and move_price > tp:
                alert.meta["trailing"] = f"移损@{fmt_price(entry_price-atr_1h*0.5, atr_1h)}(+2ATR移保本)"

    # ── 分批止盈 ──
    if entry_price > 0 and atr_1h > 0 and tp != 0:
        if alert.direction == "long" and tp > entry_price:
            tp1 = entry_price + atr_5m * 0.8
            if tp1 < tp:
                alert.meta["tp1"] = f"{fmt_price(tp1, atr_1h)}(40%)"
                alert.meta["tp2"] = f"{fmt_price(tp, atr_1h)}(30%)"
            else:
                alert.meta["tp_full"] = f"{fmt_price(tp, atr_1h)}(70%)"
        elif alert.direction == "short" and tp < entry_price:
            tp1 = entry_price - atr_5m * 0.8
            if tp1 > tp:
                alert.meta["tp1"] = f"{fmt_price(tp1, atr_1h)}(40%)"
                alert.meta["tp2"] = f"{fmt_price(tp, atr_1h)}(30%)"
            else:
                alert.meta["tp_full"] = f"{fmt_price(tp, atr_1h)}(70%)"

    # ── 多空力量识别 (3年验证: 插曲环境+力量同向极端 = +2.5pp 59.6%) ──
    # 用户方法论: 观察近期多空力量对比及优势方变化, 为机会点提前准备
    try:
        from power_balance import analyze_power as _pw
        df_1h_pw = (ind_1h or {}).get("df")
        if df_1h_pw is not None and len(df_1h_pw) >= 60:
            pw = _pw(df_1h_pw.tail(60).reset_index(drop=True))
            pw_score = pw.get("score", 0)
            alert.meta["power"] = pw.get("reason", "")
            scene_now = alert.details.get("scene", "neutral")
            # 插曲 + 力量同向极端 → 回调结束确认 (59.6% 3年)
            if scene_now == "episode_long" and pw_score > 40:
                check.append("✓力量转多")
                alert.confidence = min(alert.confidence * 1.05, 1.0)
            elif scene_now == "episode_short" and pw_score < -40:
                check.append("✓力量转空")
                alert.confidence = min(alert.confidence * 1.05, 1.0)
            # 力量反向极端: 优势方拐点提示 (展示辅助, 不加降权)
            elif scene_now == "episode_long" and pw_score < -60:
                check.append("⚠力量仍空")
            elif scene_now == "episode_short" and pw_score > 60:
                check.append("⚠力量仍多")
            # 趋势末期提示 (反转风险预警)
            try:
                from market_phase import analyze_market_state as _phase, HISTORY
                ms_1h_p = _phase(df_1h_pw.tail(HISTORY).reset_index(drop=True))
                if ms_1h_p.get("stage") == "late" and ms_1h_p.get("state", "").startswith("trend"):
                    check.append("⚠1H趋势末期")
                    alert.meta["phase"] = ms_1h_p.get("reason", "")
            except Exception:
                pass
    except Exception:
        pass

    # ── 拥挤度 ──
    funding = alert.details.get("btc_funding")
    if funding is not None:
        if funding > 0.05 and alert.direction == "long":
            check.append("⚠拥挤")
            alert.confidence = min(alert.confidence * 0.85, 1.0)
        elif funding < -0.03 and alert.direction == "short":
            check.append("⚠拥挤")
            alert.confidence = min(alert.confidence * 0.85, 1.0)
        elif funding < -0.03 and alert.direction == "long":
            check.append("✓反向")
            alert.confidence = min(alert.confidence * 1.10, 1.0)
        elif funding > 0.05 and alert.direction == "short":
            check.append("✓反向")
            alert.confidence = min(alert.confidence * 1.10, 1.0)

    # ── RS 分布 ──
    dispersion = alert.details.get("rs_dispersion", 0)
    if dispersion > 15:
        check.append("✓分化")
    elif 0 < dispersion < 8:
        alert.confidence = min(alert.confidence * 0.92, 1.0)

    # ── 波动率结构: 5m ATR(14) / 1H ATR(14) ──
    atr_5m_val = (tf_ind.get("5m") or {}).get("atr", 0) or 1
    atr_1h_val = (ind_1h or {}).get("atr", 0) or 1
    if atr_1h_val > 0 and atr_5m_val > 0:
        vol_ratio = atr_5m_val / atr_1h_val
        if vol_ratio > 0.6:
            check.append("⚡波动加速")

    # ── 震荡判定 ──
    adx_5m_val = (tf_ind.get("5m") or {}).get("adx", 0) or 0
    adx_1h_val = (ind_1h or {}).get("adx", 0) or 0
    if adx_5m_val < 18 and adx_1h_val < 18:
        check.append("📦震荡")

    # ── BB 带区域 ──
    ma20_1h = (ind_1h or {}).get("ma20")
    bbw_1h = (ind_1h or {}).get("bb_width")
    if ma20_1h and bbw_1h and current_price and bbw_1h > 0:
        bb_upper = ma20_1h * (1 + bbw_1h / 200)
        bb_lower = ma20_1h * (1 - bbw_1h / 200)
        if current_price > bb_upper:
            check.append("📈BB上轨")
        elif current_price > ma20_1h:
            check.append("📈BB偏上")
        elif current_price < bb_lower:
            check.append("📉BB下轨")
        elif current_price < ma20_1h:
            check.append("📉BB偏下")

    alert.checklist = check


def apply_mtf_boost(alerts: list[Alert]):
    grouped: dict[str, list[Alert]] = {}
    for a in alerts:
        key = f"{a.symbol}_{a.signal_type}"
        grouped.setdefault(key, []).append(a)

    for key, group in grouped.items():
        tfs = set(a.timeframe for a in group)
        if len(tfs) >= 2:
            dirs = set(a.direction for a in group if a.direction != "neutral")
            if len(dirs) <= 1:
                boost = 1.10 if len(tfs) == 2 else 1.20
                for a in group:
                    a.confidence = min(a.confidence * boost, 1.0)
                    a.details["mtf_boost"] = True
                    a.details["mtf_timeframes"] = list(tfs)


def _active_symbols(all_symbols: list[str]) -> list[str]:
    if _is_us_market_hours():
        return all_symbols
    return [s for s in all_symbols if not _is_us_stock(s)]


# =============================================================================
# 异步主入口
# =============================================================================

async def async_main(profile_name: str = "1h"):
    overlay = (f"config_{profile_name}.yaml"
               if profile_name != "1h" else None)
    config = load_config(overlay=overlay)
    profile = config.get("profile") or {}
    profile.setdefault("name", "1H" if profile_name == "1h" else "15M")
    profile.setdefault("zone_tf", "1h" if profile_name == "1h" else "15m")
    profile.setdefault("chart_dir", "/tmp/charts")
    tag_s = f"[{profile['name']}] "
    secrets = load_secrets()
    setup_logging(
        level=config.get("logging", {}).get("level", "INFO"),
        log_file=config.get("logging", {}).get("file", "logs/main.log"),
    )

    okx_cfg = secrets.get("okx", {})
    okx = OKXClient(
        api_key=okx_cfg.get("api_key", ""),
        api_secret=okx_cfg.get("api_secret", ""),
        passphrase=okx_cfg.get("passphrase", ""),
        testnet=okx_cfg.get("testnet", False),
    )
    cache = KlineCache(max_candles=500)

    feishu_cfg = secrets.get("feishu", secrets.get("feishu_signal", {}))
    feishu = Feishu(
        app_id=feishu_cfg.get("app_id", ""),
        app_secret=feishu_cfg.get("app_secret", ""),
        chat_id=feishu_cfg.get("chat_id", ""),
        webhook_url=feishu_cfg.get("webhook_url", ""),
    )

    pos_cfg = secrets.get("feishu_position", {})
    feishu_position = Feishu(
        app_id=pos_cfg.get("app_id", ""),
        app_secret=pos_cfg.get("app_secret", ""),
        chat_id=pos_cfg.get("chat_id", ""),
        webhook_url=pos_cfg.get("webhook_url", ""),
    )

    symbols = get_symbols(okx, config)
    pool_date = None
    pool_retry_ts = 0.0
    uni_cfg = config.get("universe") or {}
    if uni_cfg.get("enabled", True):
        try:
            import screener as _scr
            pool = _scr.load_pool()
            today_s = datetime.utcnow().strftime("%Y-%m-%d")
            partial = (not pool
                       or len(pool.get("long") or []) < 10
                       or len(pool.get("short") or []) < 10)
            if partial or pool.get("date") != today_s:
                pool = await asyncio.get_event_loop().run_in_executor(
                    None, _scr.rebuild_pool, okx, config)
            pool_syms = _scr.pool_symbols(pool)
            if pool_syms:
                symbols = pool_syms
                pool_date = pool.get("date")
                _flt = pool.get("filters") or {}
                _ft = (f" · 门槛≥{_flt['min_turnover'] / 1e6:.0f}M"
                       f" 剔除 {_flt.get('dropped_turnover', 0)} 低流动"
                       f"/{_flt.get('dropped_empty', 0)} 空心"
                       f"/{_flt.get('dropped_gap', 0)} 缺口"
                       if _flt.get("min_turnover") else "")
                logger.info(f"Universe pool {pool.get('date')}: "
                            f"{len(pool.get('long') or [])} long / "
                            f"{len(pool.get('short') or [])} short, "
                            f"{pool.get('scanned', 0)} scanned{_ft}")
        except Exception as e:
            pool_retry_ts = time.time() + 1800
            logger.warning(f"Universe screen failed, fallback watchlist: {e}")
    active_symbols = _active_symbols(symbols)
    timeframes = config["timeframes"]
    logger.info(f"Monitoring {len(symbols)} symbols x {len(timeframes)} timeframes")

    if config.get("health", {}).get("enabled", True):
        start_health_server(config["health"]["port"])

    # ── 并行预填 ──
    async def _parallel_prefill(okx_client, syms, tfs, kcache, limit=200):
        sem = asyncio.Semaphore(5)
        async def _fetch(s, t):
            async with sem:
                try:
                    bars = await asyncio.get_event_loop().run_in_executor(
                        None, okx_client.fetch_ohlcv, s, t, limit)
                    for bar in bars:
                        kcache.update(s, t, Candle(
                            timestamp=bar["timestamp"], open=bar["open"],
                            high=bar["high"], low=bar["low"],
                            close=bar["close"], volume=bar["volume"]))
                except Exception as e:
                    logger.warning(f"Prefill {s} {t}: {e}")
        await asyncio.gather(*[_fetch(s, t) for s in syms for t in tfs])

    await _parallel_prefill(okx, symbols, timeframes, cache, limit=500)
    logger.info("Cache prefill done")

    def on_kline(sym: str, tf: str, candle: Candle):
        cache.update(sym, tf, candle)

    rebuild_flag = {"need": False}

    def _on_ws_reconnect():
        rebuild_flag["need"] = True
        logger.warning("WS reconnected: cache rebuild queued")

    okx.set_on_reconnect(_on_ws_reconnect)

    try:
        await okx.ws_connect(symbols, timeframes, on_kline)
    except Exception as e:
        logger.error(f"WebSocket connection failed: {e}")
        return

    def history_thread():
        from history import download_and_compute
        download_and_compute(okx, symbols, timeframes, config.get("history", {}))

    threading.Thread(target=history_thread, daemon=True, name="history").start()

    pos_thread = None
    pos_cfg = config.get("position", {})
    if pos_cfg.get("enabled", True) and okx_cfg.get("api_key"):
        from position import PositionMonitor
        pm = PositionMonitor(config, feishu_position, secrets)
        pos_thread = threading.Thread(target=pm.run, daemon=True, name="position")
        pos_thread.start()

    scan_count = 0
    first_scan = True
    last_shown_syms: set = set()  # 上轮已展示图表的标的 (轮换, 避免固定品类)

    def _wait_next_5m():
        nonlocal first_scan
        if first_scan:
            first_scan = False
            return 2.0
        now = datetime.utcnow()
        s = (now.minute % 5) * 60 + now.second + now.microsecond / 1e6
        return max(300 - s, 0.1)

    async def _refresh_cache_if_stale():
        sem = asyncio.Semaphore(5)
        refreshed = 0
        async def _fetch(s, t):
            nonlocal refreshed
            async with sem:
                try:
                    bars = await asyncio.get_event_loop().run_in_executor(
                        None, okx.fetch_ohlcv, s, t, 5)
                    for bar in bars:
                        cache.update(s, t, Candle(
                            timestamp=bar["timestamp"], open=bar["open"],
                            high=bar["high"], low=bar["low"],
                            close=bar["close"], volume=bar["volume"]))
                    if bars:
                        refreshed += 1
                except Exception:
                    pass
        await asyncio.gather(*[_fetch(s, t) for s in active_symbols for t in timeframes])
        if refreshed > 0:
            logger.debug(f"REST cache refresh: {refreshed} bars")

    while True:
        await asyncio.sleep(_wait_next_5m())
        scan_count += 1
        scan_start = _bj_now()
        try:
            # 每日 UTC 00:00 后重新选池
            if uni_cfg.get("enabled", True):
                today_s = datetime.utcnow().strftime("%Y-%m-%d")
                if today_s != pool_date and time.time() >= pool_retry_ts:
                    try:
                        import screener as _scr
                        new_pool = await asyncio.get_event_loop().run_in_executor(
                            None, _scr.rebuild_pool, okx, config)
                        new_syms = _scr.pool_symbols(new_pool)
                        if set(new_syms) != set(symbols):
                            symbols = new_syms
                            cache.retain(set(symbols))
                            await _parallel_prefill(okx, symbols, timeframes,
                                                    cache, limit=500)
                            await okx.resubscribe(symbols)
                            logger.info(f"Universe switched: {len(symbols)} symbols")
                        pool_date = new_pool.get("date")
                    except Exception as e:
                        pool_retry_ts = time.time() + 1800
                        logger.warning(f"Daily screen failed: {e}")
            active_symbols = _active_symbols(symbols)
            if len(active_symbols) < len(symbols):
                logger.debug(f"Off-market hours: {len(symbols) - len(active_symbols)} US stocks skipped")
            if rebuild_flag["need"]:
                # WS 重连后: REST 全量重建缓存 (清空再填充, 消除断线缺口/污染)
                sem = asyncio.Semaphore(8)
                async def _rebuild(s, t):
                    async with sem:
                        try:
                            bars = await asyncio.get_event_loop().run_in_executor(
                                None, okx.fetch_ohlcv, s, t, 500)
                            cache.reset(s, t)
                            for bar in bars:
                                cache.update(s, t, Candle(
                                    timestamp=bar["timestamp"], open=bar["open"],
                                    high=bar["high"], low=bar["low"],
                                    close=bar["close"], volume=bar["volume"]))
                        except Exception:
                            pass
                await asyncio.gather(*[_rebuild(s, t)
                                      for s in active_symbols for t in timeframes])
                rebuild_flag["need"] = False
                logger.info(f"Cache rebuilt after WS reconnect ({len(active_symbols)} symbols)")
            await _refresh_cache_if_stale()

            # ── 三柱扫描 → 预警 (无方向预测) ──
            warnings = do_scan(active_symbols, cache, config, profile)

            if warnings:
                lines_out = [f"━━━ ⚡预警 {tag_s}{scan_start.strftime('%H:%M')} 北京时间 {_current_session()} ━━━"]

                def _seg_str(sd):
                    # 段位置早/中/晚不可标注: 进行中段被 close_seg(n-1) 截断,
                    # seg_pos 几乎恒为"晚" (误导) — 用段龄+存活率表达
                    d = sd.get("seg_dir")
                    age = sd.get("seg_age")
                    surv = sd.get("seg_surv")
                    if d in ("up", "down") and age is not None:
                        arrow = "↑" if d == "up" else "↓"
                        return f"{arrow}{age}根({surv:.0%})"
                    return "—"

                def _stat_line(item):
                    """推荐标的多周期状态行: 日线/4H/1H 段 + A2 统计 + 位距 + 一致性"""
                    stats = item.get("stats") or {}
                    parts = []
                    for tf, tfname, sd in (("日线", "日线", item.get("dow_daily") or {}),
                                           ("4h", "4H", item.get("dow") or {}),
                                           ("1h", "1H", item.get("dow_h1") or {})):
                        seg_s = _seg_str(sd)
                        st = stats.get(tf)
                        if st:
                            seg_s += f"·{st['label']}(dev{st['dev']:+.1f},adx{st['adx']:.0f})"
                        parts.append(f"{tfname}:{seg_s}")
                    dists = item.get("dists") or {}
                    dparts = []
                    for tf, tfname in (("日线", "D"), ("4h", "4H"), ("1h", "1H")):
                        v = dists.get(tf)
                        if v is not None:
                            dparts.append(f"{tfname}{v}")
                    line = " | ".join(parts)
                    if dparts:
                        line += f" | 距" + "/".join(dparts) + "ATR"
                    cons = item.get("cons")
                    if cons:
                        line += f" | {cons}"
                    bg = item.get("background") or {}
                    if bg:
                        bias_cn = _BIAS_CN.get(bg.get("bias"),
                                               bg.get("bias", "—"))
                        dec_cn = _DEC_CN.get(bg.get("decision"),
                                             bg.get("decision", "—"))
                        line += (f" | 方向{bias_cn}"
                                 f"({bg.get('bias_source', '—')}) {dec_cn}")
                    return line

                # ── 评级排序: A 全推; B 仅区内; 多空各最多 max_per_side 个 ──
                img_cfg = config.get("feishu_image", {})
                max_side = int(img_cfg.get("max_per_side", 5))
                picked = _select_pushes(
                    warnings, max_side,
                    require_universe=bool(
                        (config.get("universe") or {}).get("enabled", True)))
                count = len(picked)

                dedup_min = float((config.get("alerts") or {}).get(
                    "push_dedup_minutes", 30))
                now_ts = time.time()
                pa_dedup_min = float((config.get("alerts") or {}).get(
                    "pa_cooldown_minutes", 15))
                picked = _filter_repeats(picked, _PUSH_STATE, now_ts,
                                         dedup_min * 60, pa_dedup_min * 60)
                for sym in list(_PUSH_STATE):
                    if sym not in warnings:
                        _PUSH_STATE.pop(sym, None)
                count = len(picked)

                def _row_parts(r):
                    m = r["main"]
                    act = _action(m)
                    side_cn = "空" if r["bias"] == "short" else "多"
                    rs = r["item"].get("rs") or {}
                    rs_s = (f" · RS{rs['mom_pct']:.0f}"
                            if rs.get("mom_pct") is not None else "")
                    vt = _vol_tag(r["item"].get("vol"))
                    vt_s = f" · {vt}" if vt else ""
                    if m.get("bb_overlap"):
                        vt_s += " · 叠BB"
                    if m.get("hvn_overlap"):
                        vt_s += " · 叠HVN"
                    if m.get("time_overlap"):
                        vt_s += " · 叠前日"
                    if m.get("refine"):
                        vt_s += (f" · 细化{m['refine'].get('tf', '15M')}"
                                 f"{m['refine'].get('kind', '')}")
                    eta = _eta_bars(m)
                    eh = _eta_hours(m)
                    eta_s = (f" · 约{eta}根({m.get('eta_tf') or m.get('tf', '')})"
                             if eta else "")
                    if eh is not None:
                        eta_s += f"≈{eh:g}h"
                        bgt = float((config.get("alerts") or {}).get(
                            "holding_budget_hours", 0) or 0)
                        if bgt and eh > bgt:
                            eta_s += " 超"
                    lv_s = ""
                    if m.get("stop") is not None and m.get("target") is not None:
                        ttf = m.get("target_tf") or ""
                        sw = _swings(m)
                        sw_s = f"≈{sw:.1f}段" if sw is not None else ""
                        lv_s = (f" · 入{_px(float(m['price']))}"
                                f" 止{_px(float(m['stop']))}"
                                f" 标{_px(float(m['target']))}"
                                f"{f'({ttf})' if ttf else ''}{sw_s}")
                        if m.get("ext_target") is not None:
                            lv_s += (f" 延{_px(float(m['ext_target']))}"
                                     f"({m.get('ext_tf', '')})")
                    rest = (f"{r['item']['_short']} {side_cn} "
                            f"{r['grade']}{r['score']:.0f} · "
                            f"{m.get('tf', '')} "
                            f"{_px(float(m['bottom']))}-{_px(float(m['top']))} "
                            f"{_SETUP_STATE_CN.get(m.get('state'), '')}"
                            f"{lv_s}"
                            f" · RR{(m.get('rr') or 0):.1f}{eta_s}"
                            f"{rs_s}{vt_s}"
                            f" · {r.get('reason', '')}"
                            f"{_position_ref(cache, config, r['sym'])}")
                    emoji = _ACTION_STYLE.get(act, ("", "" ))[1]
                    return [{"text": f"{emoji} {act}  ", "bold": True},
                            {"text": rest}]

                def _row_line(r):
                    return "".join(p["text"] for p in _row_parts(r))

                for r in picked:
                    lines_out.append(_row_line(r))
                # 结构穿透 (L3) 文本附注: 不占图, 不进多空名额
                l3_lines = []
                picked_syms = {r["sym"] for r in picked}
                for sym, item in warnings.items():
                    if sym in picked_syms:
                        continue
                    for w in item.get("warns") or []:
                        if (w.get("level") == "L3"
                                or "穿透" in str(w.get("type", ""))):
                            key = (sym, w.get("tf"), w.get("type"),
                                   round(float(w.get("price") or 0), 6))
                            if now_ts - _L3_STATE.get(key, 0) < dedup_min * 60:
                                continue
                            _L3_STATE[key] = now_ts
                            l3_lines.append(
                                f"⚠ {item['_short']} {w.get('tf', '')} "
                                f"{w.get('desc', '')}")
                l3_lines = l3_lines[:5]
                if l3_lines:
                    lines_out.extend(l3_lines)
                push_text = "\n".join(lines_out)

                # ── 富文本推送: 每标的标题行 + 图 ──
                blocks: list[dict] = []
                chart_syms: list[str] = []
                try:
                    for r in picked:
                        full = r["sym"]
                        res = _send_warning_chart(
                            cache, full, r["item"], config=config, tag=tag_s)
                        if not res:
                            continue
                        chart_syms.append(full)
                        blocks.append({"parts": _row_parts(r)})
                        blocks.append({"image": res[1]})
                    if l3_lines and picked:
                        blocks.append({"text": "结构穿透\n" + "\n".join(
                            l3_lines)})
                    last_shown_syms = set(chart_syms)
                except Exception as e:
                    logger.warning(f"Chart push failed: {e}")

                if picked or l3_lines:
                    if blocks:
                        feishu.send_rich(
                            f"⚡ 预警 {tag_s}{scan_start.strftime('%H:%M')} 北京时间 {_current_session()}",
                            blocks)
                    else:
                        feishu.send(push_text)
                else:
                    logger.info(f"Scan #{scan_count}: no A/B setups "
                                f"({len(warnings)} raw)")
                diag_lines = []
                for sym, item in warnings.items():
                    d = item.get("diag") or {}
                    if d:
                        sym_short = sym.replace("-USDT-SWAP", "/USDT").split(":")[0]
                        diag_lines.append(f"[diag] {sym_short}: "
                                          + " | ".join(f"{tf}:{v}" for tf, v in d.items()))
                logger.info(f"Scan #{scan_count}: {len(warnings)} symbols with warnings, {count} pushed\n"
                            + push_text + ("\n" + "\n".join(diag_lines) if diag_lines else ""))
            else:
                logger.info(f"Scan #{scan_count}: no warnings")
            # ── 等待区小时摘要 (armed 区域, 低频) ──
            try:
                _send_watch_digest(feishu, config, time.time(), tag=tag_s)
            except Exception as e:
                logger.debug(f"watch digest: {e}")

        except Exception as e:
            logger.error(f"Scan #{scan_count} error: {e}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="1h", choices=["1h", "15m"])
    args = ap.parse_args()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(sig, frame):
        logger.info(f"Signal {sig} received, shutting down...")
        for task in asyncio.all_tasks(loop):
            task.cancel()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        loop.run_until_complete(async_main(args.profile))
    except asyncio.CancelledError:
        pass
    finally:
        loop.close()
        logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
