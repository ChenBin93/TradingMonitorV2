#!/usr/bin/env python3
"""价格阶梯 + K线细节图 (mock/新图表形态)

每个周期一张图:
  左: 价格大纲 (关键位 / SMC 区域 / 现价 / 距离 / 状态)
  右: 该周期 K 线 (最近 n_bars 根, 不画成交量)
  两侧共用同一价格轴; 最多标 3 条事件; 放量 K 线用黄点标注
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager

from chart import (C_UP, C_DOWN, C_SUP, C_RES, C_GRID, C_BG, C_TEXT,
                   C_DIM, C_DAILY, C_MA60)

VOL_MARK = "#f2c94c"
EV_COLOR = {"L1": "#5a9cf8", "L2": "#e6a23c", "L3": "#e15241"}


def _setup_font():
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    for f in ("Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def _px(p):
    ap = abs(p)
    if ap >= 1000:
        return f"{p / 1000:.1f}k"
    if ap >= 100:
        return f"{p:.0f}"
    if ap >= 1:
        return f"{p:.2f}"
    return f"{p:.4g}"


def _act_cn(typ):
    if "触碰" in typ:
        return "触"
    if "拒绝" in typ:
        return "拒"
    if "回补" in typ:
        return "补"
    if "穿透" in typ:
        return "穿"
    if "接近" in typ:
        return "近"
    return "事"


def _collect_events(smc_info, tf):
    """把 SMC 事件映射到 bar 位置 (仅当前可见事件)"""
    out = []
    if not smc_info:
        return out
    for ev in smc_info.get("events") or []:
        z = ev.get("zone") or {}
        typ = ev.get("type", "")
        bar = None
        if "触碰" in typ:
            bar = z.get("first_touch_at")
        elif "拒绝" in typ:
            bar = z.get("reject_at")
        elif "回补" in typ:
            bar = z.get("filled_at")
        elif "穿透" in typ:
            bar = z.get("break_at")
        out.append({
            "bar": bar, "level": ev.get("level", "L2"),
            "type": typ, "desc": ev.get("desc", ""), "tf": tf,
            "short": f"{z.get('label', 'SMC')} {_act_cn(typ)}",
        })
    return out


def make_ladder_chart(df, symbol, tf, atr, out_path, n_bars=48,
                      levels=None, zones=None, context_levels=None,
                      context_zones=None, events=None,
                      header="", footer="", vol_mult=2.0):
    """左大纲 + 右K线; 两者共用价格轴"""
    _setup_font()
    if df is None or len(df) < 20:
        return ""
    d0 = df.copy()
    if "timestamp" in d0.columns:
        d0 = d0.set_index("timestamp")
    d0 = d0.sort_index()
    d = d0.tail(n_bars)
    if len(d) < 10:
        return ""
    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    c = d["close"].to_numpy(float)
    v = d["volume"].to_numpy(float) if "volume" in d.columns else np.ones(len(d))
    x = np.arange(len(d))
    price = float(c[-1])

    # ── 价格范围: K线 + 附近的大纲元素 ──
    lo, hi = float(np.nanmin(l)), float(np.nanmax(h))
    near = 2.5 * atr if atr > 0 else (hi - lo) * 2

    def _near(p):
        return abs(p - price) <= near

    for lv in (levels or []) + (context_levels or []):
        p = float(lv["price"])
        if _near(p):
            lo, hi = min(lo, p), max(hi, p)
    for z in (zones or []) + (context_zones or []):
        if z.get("top") is None or z.get("bottom") is None:
            continue
        mid = (float(z["top"]) + float(z["bottom"])) / 2
        if _near(mid):
            lo, hi = min(lo, float(z["bottom"])), max(hi, float(z["top"]))
    pad = max((hi - lo) * 0.04, atr * 0.2 if atr > 0 else 0)
    lo, hi = lo - pad, hi + pad
    if hi <= lo:
        return ""

    fig = plt.figure(figsize=(11.0, 5.8), facecolor=C_BG)
    n_items = (len(levels or []) + len(zones or [])
               + len(context_levels or []) + len(context_zones or []))
    wr = [0.75, 2.55] if n_items <= 3 else [1.05, 2.25]
    gs = fig.add_gridspec(1, 2, width_ratios=wr, wspace=0.02,
                          left=0.03, right=0.93, top=0.86, bottom=0.10)
    axL = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1], sharey=axL)

    # ── 左: 价格大纲 ──
    axL.set_facecolor(C_BG)
    axL.set_xlim(0, 1)
    axL.set_ylim(lo, hi)
    axL.axis("off")

    # 先画区域 (带), 再画位 (线), 最后现价
    for z in (context_zones or []):
        _draw_ladder_zone(axL, z, "ctx")
    for z in (zones or []):
        _draw_ladder_zone(axL, z, "own")
    for lv in (context_levels or []):
        _draw_ladder_level(axL, lv, price, atr, "ctx", lo, hi)
    for lv in (levels or []):
        _draw_ladder_level(axL, lv, price, atr, "own", lo, hi)

    # 现价
    axL.axhline(price, color="#ffffff", linewidth=1.0, alpha=0.8, zorder=6)
    axL.text(0.02, price, f"● 现价 {_px(price)}", color="#ffffff",
             fontsize=8.5, va="bottom", ha="left", fontweight="bold",
             zorder=7, bbox=dict(boxstyle="round,pad=0.12",
                                 facecolor="#262b38", edgecolor="#ffffff",
                                 linewidth=0.4, alpha=0.9))

    # 超出可见范围的上下文位, 用顶部/底部提示
    off = [lv for lv in (context_levels or [])
           if float(lv["price"]) < lo or float(lv["price"]) > hi]
    off.sort(key=lambda lv: -float(lv["price"]))
    for i, lv in enumerate(off[:2]):
        p = float(lv["price"])
        y = 0.96 - i * 0.06
        arrow = "↑" if p > hi else "↓"
        axL.text(0.98, y, f"日线{lv.get('label', '位')} {_px(float(lv['price']))} {arrow}",
                 color=C_DAILY, fontsize=6.5, va="top", ha="right",
                 transform=axL.transAxes, alpha=0.9)

    # ── 右: K线 ──
    axR.set_facecolor(C_BG)
    axR.grid(True, color=C_GRID, linewidth=0.6, alpha=0.55)
    for spine in axR.spines.values():
        spine.set_color(C_GRID)
    for z in (context_zones or []):
        _draw_right_zone(axR, z, alpha=0.04)
    for z in (zones or []):
        _draw_right_zone(axR, z, alpha=0.08)
    for lv in (context_levels or []):
        _draw_right_level(axR, lv, "ctx", lo, hi)
    for lv in (levels or []):
        _draw_right_level(axR, lv, "own", lo, hi)

    w = 0.62
    for i in range(len(d)):
        col = C_UP if c[i] >= o[i] else C_DOWN
        axR.plot([x[i], x[i]], [l[i], h[i]], color=col, linewidth=0.8, zorder=2)
        axR.add_patch(Rectangle(
            (x[i] - w / 2, min(o[i], c[i])), w,
            abs(c[i] - o[i]) or 1e-6,
            facecolor=col, edgecolor=col, linewidth=0.5, zorder=3))

    # 放量 K 线标记 (黄点; 最多标 3 个倍率)
    vma = pd.Series(v).rolling(20, min_periods=5).mean().to_numpy()
    ratio = np.divide(v, vma, out=np.ones_like(v), where=vma > 0)
    hot = np.flatnonzero(ratio >= vol_mult)
    for i in hot:
        axR.scatter([x[i]], [h[i] + 0.18 * atr], s=18, color=VOL_MARK,
                    edgecolor="white", linewidth=0.4, zorder=7)
    for i in hot[np.argsort(ratio[hot])[-3:]]:
        axR.annotate(f"{ratio[i]:.1f}x", (x[i], h[i] + 0.18 * atr),
                     textcoords="offset points", xytext=(0, 4),
                     fontsize=6, color=VOL_MARK, ha="center", zorder=8)

    # 事件竖线 (最多 3 条)
    base = len(d0) - len(d)
    for j, ev in enumerate((events or [])[:3]):
        bar = ev.get("bar")
        if bar is None:
            continue
        xi = int(bar) - base
        if not (0 <= xi < len(d)):
            continue
        lv = ev.get("level", "L2")
        col = EV_COLOR.get(lv, "#e6a23c")
        axR.axvline(xi, color=col, linestyle=":", linewidth=1.0,
                    alpha=0.85, zorder=6)
        icon = {"L3": "穿", "L2": "触", "L1": "近"}.get(lv, "事")
        ha = "right" if xi > len(d) - 10 else "left"
        tx = xi - 0.5 if ha == "right" else xi + 0.5
        axR.text(tx, hi - (hi - lo) * 0.03 - j * (hi - lo) * 0.045,
                 f"{ev.get('level', '')} {ev.get('short', ev.get('desc', '')[:14])}",
                 color=col, fontsize=6.2, ha=ha, va="top",
                 zorder=9, clip_on=True,
                 bbox=dict(boxstyle="round,pad=0.08", facecolor=C_BG,
                           edgecolor=col, linewidth=0.35, alpha=0.8))

    # 现价参考线
    axR.axhline(price, color="#ffffff", linewidth=0.8, alpha=0.65,
                linestyle=":", zorder=4)

    axR.set_xlim(-0.6, len(d) - 0.4)
    axR.set_ylim(lo, hi)
    axR.tick_params(colors=C_TEXT, labelsize=7)
    axR.yaxis.tick_right()
    axR.yaxis.set_label_position("right")
    axR.set_ylabel(tf.upper(), color=C_TEXT, fontsize=8)
    import matplotlib.ticker as mtick
    axR.xaxis.set_major_locator(mtick.MaxNLocator(6))
    axR.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda t, _p: f"-{int(len(d) - 1 - t)}" if t < len(d) - 1 else "0"))

    if header:
        fig.text(0.01, 0.965, header, color=C_TEXT, fontsize=10,
                 ha="left", va="top")
    if footer:
        fig.text(0.01, 0.035, footer, color=C_DIM, fontsize=8,
                 ha="left", va="bottom")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=C_BG,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def _draw_ladder_zone(ax, z, role):
    try:
        top, bottom = float(z["top"]), float(z["bottom"])
    except (KeyError, TypeError, ValueError):
        return
    if top <= bottom:
        return
    side = z.get("side")
    col = C_SUP if side == "bullish" else C_RES
    alpha = 0.16 if role == "own" else 0.07
    ax.axhspan(bottom, top, color=col, alpha=alpha, linewidth=0, zorder=0.5)
    tf = z.get("tf", "")
    label = z.get("label", "SMC")
    st = {"fresh": "新", "touched": "触", "filled": "填",
          "broken": "破"}.get(z.get("status"), "")
    ax.text(0.02, (top + bottom) / 2, f"{tf} {label}{('·' + st) if st else ''}",
            color=col, fontsize=7, va="center", ha="left", zorder=5,
            clip_on=True,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="#262b38",
                      edgecolor="none", alpha=0.6))


def _draw_ladder_level(ax, lv, price, atr, role, lo, hi):
    try:
        p = float(lv["price"])
    except (KeyError, TypeError, ValueError):
        return
    if p < lo or p > hi:
        return
    side = lv.get("side")
    col = C_SUP if side == "support" else C_RES
    if role == "ctx":
        col = C_DAILY
    ax.axhline(p, color=col, linewidth=1.0 if role == "own" else 0.8,
               linestyle="-" if role == "own" else "--",
               alpha=0.75, zorder=1.5)
    tf = lv.get("tf", "")
    label = lv.get("label", "位")
    dist = abs(p - price) / atr if atr > 0 else 0
    bbox = (dict(boxstyle="round,pad=0.08", facecolor="#262b38",
                 edgecolor="none", alpha=0.7) if role == "ctx" else None)
    ax.text(0.02, p, f"{tf} {label} {_px(p)}", color=col,
            fontsize=7, va="center", ha="left", zorder=5, clip_on=True,
            bbox=bbox)
    ax.text(0.98, p, f"{dist:.1f} ATR", color=C_DIM, fontsize=6.5,
            va="center", ha="right", zorder=5, clip_on=True, alpha=0.95)


def _draw_right_zone(ax, z, alpha):
    try:
        top, bottom = float(z["top"]), float(z["bottom"])
    except (KeyError, TypeError, ValueError):
        return
    if top <= bottom:
        return
    col = C_SUP if z.get("side") == "bullish" else C_RES
    ax.axhspan(bottom, top, color=col, alpha=alpha, linewidth=0, zorder=0.3)


def _draw_right_level(ax, lv, role, lo, hi):
    try:
        p = float(lv["price"])
    except (KeyError, TypeError, ValueError):
        return
    if p < lo or p > hi:
        return
    col = C_SUP if lv.get("side") == "support" else C_RES
    if role == "ctx":
        col = C_DAILY
    ax.axhline(p, color=col, linewidth=0.8 if role == "own" else 0.6,
               linestyle="-" if role == "own" else "--",
               alpha=0.55 if role == "own" else 0.45, zorder=1.0)
