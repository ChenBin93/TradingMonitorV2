#!/usr/bin/env python3
"""价格阶梯 + K线细节图 (新图表形态)

单周期: 一行 = 左大纲 + 右K线 (make_ladder_chart)
多周期: 一图多行, 每行一个周期 (make_ladder_panel)

左大纲: 关键位 / 活跃 SMC 区域 / 现价 / ATR 距离 / 状态
右K线: 该周期最近 n_bars 根; 不画成交量; 放量K线用黄点; 最多3条事件线
两侧共用同一价格轴; 多行共用顶部状态栏/底部事件栏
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
                   C_DIM, C_DAILY)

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
        if ap >= 100000:
            return f"{p / 1000:.1f}k"
        return f"{p / 1000:.2f}k"
    if ap >= 100:
        return f"{p:.1f}"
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
    """把 SMC 事件映射到 bar 位置 (最多3条)"""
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
    return out[:3]


# ── 单行绘制 ─────────────────────────────────────────────────
def _prune(items, atr, price, max_n, max_atr):
    """按离现价距离裁剪标注: 超距离丢弃, 再取最近 N 个"""
    out = []
    for it in items or []:
        try:
            p = it.get("price")
            if p is None:
                p = (float(it["top"]) + float(it["bottom"])) / 2
            d = abs(float(p) - price) / atr if atr > 0 else 0.0
        except (KeyError, TypeError, ValueError):
            continue
        if d > max_atr:
            continue
        out.append((d, it))
    out.sort(key=lambda t: t[0])
    return [it for _, it in out[:max_n]]


def _draw_row(axL, axR, df, tf, atr, n_bars=48,
              levels=None, zones=None, context_levels=None,
              context_zones=None, events=None, vol_mult=2.0,
              ref_price=None, max_levels=3, trade=None, fib=None):
    d0 = df.copy()
    if "timestamp" in d0.columns:
        d0 = d0.set_index("timestamp")
    d0 = d0.sort_index()
    d = d0.tail(n_bars)
    if len(d) < 10:
        return
    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    c = d["close"].to_numpy(float)
    v = d["volume"].to_numpy(float) if "volume" in d.columns else np.ones(len(d))
    x = np.arange(len(d))
    price = float(ref_price) if ref_price is not None else float(c[-1])

    # 标注密度控制: 本周期位最多 max_levels 个;
    # setup 主/备区域始终保留, 其余区域只留 2 ATR 内最近 2 个;
    # 大周期上下文位 2 个, 区域 1 个
    def _is_setup(z):
        return (str(z.get("label", "")).startswith(("主", "备"))
                or z.get("role") == "refine")

    _setup_all = [z for z in (zones or []) if _is_setup(z)]
    setup_z = ([z for z in _setup_all if z.get("role") != "refine"][:2]
               + [z for z in _setup_all if z.get("role") == "refine"])
    other_z = [z for z in (zones or []) if not _is_setup(z)]
    levels = _prune(levels, atr, price, max_levels, 3.0)
    zones = setup_z + _prune(other_z, atr, price, 2, 2.0)
    context_levels = _prune(context_levels, atr, price, 2, 2.5)
    context_zones = _prune(context_zones, atr, price, 1, 2.5)

    lo, hi = float(np.nanmin(l)), float(np.nanmax(h))
    cand_lo, cand_hi = lo, hi
    near = 2.5 * atr if atr > 0 else (hi - lo) * 2

    def _near(p):
        return abs(p - price) <= near

    for lv in (levels or []) + (context_levels or []):
        p = float(lv["price"])
        if _near(p):
            lo, hi = min(lo, p), max(hi, p)
    far_setup = []
    for tp, _lab, _col in (trade or []):
        try:
            tp = float(tp)
        except (TypeError, ValueError):
            continue
        if _near(tp):
            lo, hi = min(lo, tp), max(hi, tp)
    for z in (zones or []) + (context_zones or []):
        if z.get("top") is None or z.get("bottom") is None:
            continue
        mid = (float(z["top"]) + float(z["bottom"])) / 2
        if _is_setup(z) and not _near(mid):
            # 远处 setup 区域: 纳入纵轴会压扁 K 线, 改在角落提示
            nlo = min(lo, float(z["bottom"]))
            nhi = max(hi, float(z["top"]))
            if (cand_hi - cand_lo) / max(nhi - nlo, 1e-9) >= 0.5:
                lo, hi = nlo, nhi
            else:
                far_setup.append(z)
            continue
        if _near(mid):
            lo, hi = min(lo, float(z["bottom"])), max(hi, float(z["top"]))
    pad = max((hi - lo) * 0.04, atr * 0.2 if atr > 0 else 0)
    lo, hi = lo - pad, hi + pad
    if hi <= lo:
        return

    # ── 左: 价格大纲 ──
    axL.set_facecolor(C_BG)
    axL.set_xlim(0, 1)
    axL.set_ylim(lo, hi)
    axL.axis("off")
    all_z = [(z, "ctx") for z in (context_zones or [])]
    all_z += [(z, "own") for z in (zones or [])]
    all_z.sort(key=lambda x: (float(x[0].get("top", 0))
                              + float(x[0].get("bottom", 0))) / 2)
    for z, role in all_z:
        _draw_ladder_zone(axL, z, role)
    for lv in (context_levels or []):
        _draw_ladder_level(axL, lv, "ctx", lo, hi)
    for lv in (levels or []):
        _draw_ladder_level(axL, lv, "own", lo, hi)

    # 标签统一防碰撞: 单列, 垂直错开; 距离合并进标签
    def _pre(item):
        t = str(item.get("tf", ""))
        return "" if t.upper() == str(tf).upper() else t

    labels = []
    for lv in (context_levels or []):
        try:
            p = float(lv["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if p < lo or p > hi:
            continue
        col = C_DAILY
        labels.append((p, f"{_pre(lv)}{lv.get('label', '位')} {_px(p)}",
                       col, _px(p)))
    for lv in (levels or []):
        try:
            p = float(lv["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if p < lo or p > hi:
            continue
        col = C_SUP if lv.get("side") == "support" else C_RES
        labels.append((p, f"{_pre(lv)}{lv.get('label', '位')} {_px(p)}",
                       col, _px(p)))
    # 与现价几乎同价的位不再单独标注 (白线 + 现价签已足够)
    labels = [t for t in labels
              if atr <= 0 or abs(t[0] - price) > 0.15 * atr]
    _place_labels(axL, labels, lo, hi)

    # 斐波那契 0.5-0.7 回调带 (SMC 入场参考): 只在价格附近时画, 避免噪音
    if fib:
        try:
            blo, bhi = (float(x) for x in (fib.get("band") or [])[:2])
        except (TypeError, ValueError):
            blo = bhi = None
        if blo is not None and bhi is not None:
            mid_fb = 0.5 * (blo + bhi)
            near_fb = (blo <= price <= bhi) or (
                atr > 0 and abs(mid_fb - price) <= 4 * atr)
            if near_fb:
                # 钢蓝色与绿/红区域区分开; 画上下边界让带子可辨认
                axR.axhspan(blo, bhi, facecolor="#6f8fae", alpha=0.16,
                            zorder=0.5)
                for y in (blo, bhi):
                    axR.axhline(y, color="#8fb3d9", linewidth=0.6,
                                linestyle="--", alpha=0.6, zorder=1.3)
                lv618 = (fib.get("levels") or {}).get("0.618")
                if lv618 is not None:
                    axR.axhline(float(lv618), color="#a9c4e0", linewidth=0.8,
                                linestyle="-.", alpha=0.75, zorder=1.4)
                pct = fib.get("retrace")
                pct_s = f" {pct * 100:.1f}%" if pct is not None else ""
                tag = (f"斐0.5-0.7{pct_s}"
                       + ("·带内" if fib.get("in_band") else ""))
                axR.text(0.03, mid_fb, tag,
                         transform=axR.get_yaxis_transform(),
                         color="#c2d6ea", fontsize=6.2, va="center",
                         ha="left", alpha=0.95, zorder=7,
                         bbox=dict(boxstyle="round,pad=0.12",
                                   facecolor=C_BG, edgecolor="#3d4a5e",
                                   linewidth=0.4, alpha=0.85))

    axL.axhline(price, color="#ffffff", linewidth=1.0, alpha=0.8, zorder=6)
    axL.text(0.985, price, f"● 现价 {_px(price)}", color="#ffffff",
             fontsize=8.5, va="center", ha="right", fontweight="bold",
             zorder=8, bbox=dict(boxstyle="round,pad=0.12",
                                 facecolor="#262b38", edgecolor="#ffffff",
                                 linewidth=0.4, alpha=0.9))

    # 远处 setup 区域: 纵轴装不下时, 在顶部角落折叠提示
    corner_y = 0.995
    for z in sorted(far_setup, key=lambda x: -float(x.get("top", 0)))[:2]:
        top, bottom = float(z["top"]), float(z["bottom"])
        dist = (top - price) / atr if atr > 0 else 0
        axL.text(0.98, corner_y,
                 f"{z.get('label', '区域')} {_px(bottom)}–{_px(top)} "
                 f"↑ ({dist:.1f}ATR)",
                 color=C_RES, fontsize=6.5, va="top", ha="right",
                 transform=axL.transAxes, alpha=0.95)
        corner_y -= 0.055

    # 超出可见范围的上下文位: 上方/下方各最多 1 个, 放角落
    above = [lv for lv in (context_levels or [])
             if float(lv["price"]) > hi]
    below = [lv for lv in (context_levels or [])
             if float(lv["price"]) < lo]
    for lv, y, arrow in (
            (min(above, key=lambda x: float(x["price"])) if above else None,
             corner_y if far_setup else 0.96, "↑"),
            (max(below, key=lambda x: float(x["price"])) if below else None,
             0.04, "↓")):
        if lv is None:
            continue
        p = float(lv["price"])
        axL.text(0.98, y, f"{lv.get('tf', '')}{lv.get('label', '位')} "
                          f"{_px(p)} {arrow}",
                 color=C_DAILY, fontsize=6.5,
                 va="top" if arrow == "↑" else "bottom",
                 ha="right", transform=axL.transAxes, alpha=0.9)

    # ── 右: K线 ──
    axR.set_facecolor(C_BG)
    axR.grid(True, color=C_GRID, linewidth=0.6, alpha=0.55)
    for spine in axR.spines.values():
        spine.set_color(C_GRID)
    base = len(d0) - len(d)
    for z in (context_zones or []):
        _draw_right_zone(axR, z, 0.04, base, len(d))
    for z in (zones or []):
        _draw_right_zone(axR, z, 0.08, base, len(d))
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

    # 放量 K 线: 黄点 + 最多3个倍率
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

    # 事件竖线 (最多3条)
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
        ha = "right" if xi > len(d) - 10 else "left"
        tx = xi - 0.5 if ha == "right" else xi + 0.5
        axR.text(tx, hi - (hi - lo) * 0.03 - j * (hi - lo) * 0.045,
                 f"{ev.get('level', '')} {ev.get('short', '')}",
                 color=col, fontsize=6.2, ha=ha, va="top",
                 zorder=9, clip_on=True,
                 bbox=dict(boxstyle="round,pad=0.08", facecolor=C_BG,
                           edgecolor=col, linewidth=0.35, alpha=0.8))

    # 交易价位: 入 / 止 / 标
    for tp, lab, col in (trade or []):
        try:
            tp = float(tp)
        except (TypeError, ValueError):
            continue
        if not (lo <= tp <= hi):
            continue
        axR.axhline(tp, color=col, linewidth=1.0, linestyle="--",
                    alpha=0.9, zorder=4.5)
        axR.text(len(d) - 0.6, tp, lab, color=col, fontsize=6.5,
                 ha="right", va="bottom", zorder=8,
                 bbox=dict(boxstyle="round,pad=0.08", facecolor=C_BG,
                           edgecolor=col, linewidth=0.3, alpha=0.85))
    axR.axhline(price, color="#ffffff", linewidth=0.8, alpha=0.65,
                linestyle=":", zorder=4)
    axR.set_xlim(-0.6, len(d) - 0.4)
    axR.set_ylim(lo, hi)
    axR.tick_params(colors=C_TEXT, labelsize=7)
    axR.yaxis.tick_right()
    axR.yaxis.set_label_position("right")
    import matplotlib.ticker as mtick
    axR.xaxis.set_major_locator(mtick.MaxNLocator(6))
    axR.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda t, _p: f"-{int(len(d) - 1 - t)}" if t < len(d) - 1 else "0"))


def _place_labels(ax, labels, lo, hi, x=0.02, gap_frac=0.045):
    """左栏标签按真实价格放置; 重叠时只保留优先级更高的一个"""
    yspan = max(hi - lo, 1e-9)
    placed: list[float] = []
    for y, text, col, short in sorted(labels, key=lambda t: -t[0]):
        if any(abs(y - p) < gap_frac * yspan for p in placed):
            continue
        placed.append(y)
        ax.text(x, y, text, color=col, fontsize=6.5, va="center",
                ha="left", zorder=5, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.09", facecolor="#262b38",
                          edgecolor="none", alpha=0.82))


def _draw_ladder_zone(ax, z, role):
    try:
        top, bottom = float(z["top"]), float(z["bottom"])
    except (KeyError, TypeError, ValueError):
        return
    if top <= bottom:
        return
    col = C_SUP if z.get("side") == "bullish" else C_RES
    refine = z.get("role") == "refine"
    alpha = (0.04 if refine else 0.16) if role == "own" else 0.07
    ax.axhspan(bottom, top, color=col, alpha=alpha, linewidth=0, zorder=0.5)
    # 上下边框: 重叠区域也能看清各自边界; FVG 点线, OB 实线
    kind = z.get("kind", "OB")
    lw = 0.7 if refine else (1.0 if role == "own" else 0.6)
    ls = "--" if refine else (":" if kind == "FVG" else "-")
    ea = 0.9 if refine else (0.85 if role == "own" else 0.5)
    for py in (top, bottom):
        ax.axhline(py, color=col, linewidth=lw, linestyle=ls,
                   alpha=ea, zorder=0.9)


def _draw_ladder_level(ax, lv, role, lo, hi):
    try:
        p = float(lv["price"])
    except (KeyError, TypeError, ValueError):
        return
    if p < lo or p > hi:
        return
    col = C_DAILY if role == "ctx" else (
        C_SUP if lv.get("side") == "support" else C_RES)
    ax.axhline(p, color=col, linewidth=1.0 if role == "own" else 0.8,
               linestyle="-" if role == "own" else "--",
               alpha=0.75, zorder=1.5)


def _draw_right_zone(ax, z, alpha, base=0, n_show=48):
    """右图区域从 origin/created K 线开始, 画到当前或失效 bar"""
    try:
        top, bottom = float(z["top"]), float(z["bottom"])
    except (KeyError, TypeError, ValueError):
        return
    if top <= bottom:
        return
    start_abs = z.get("origin_at")
    if start_abs is None:
        start_abs = z.get("created_at", 0)
    try:
        x0 = max(0, int(start_abs) - int(base))
    except (TypeError, ValueError):
        x0 = 0
    if x0 >= n_show:
        return
    status = z.get("status", "")
    if status in ("broken", "filled") and z.get("end_at") is not None:
        try:
            x1 = int(z["end_at"]) - int(base)
        except (TypeError, ValueError):
            x1 = n_show - 1
    else:
        x1 = n_show - 1
    x0 = min(max(x0, 0), n_show - 1)
    x1 = min(max(x1, x0), n_show - 1)
    col = C_SUP if z.get("side") == "bullish" else C_RES
    if z.get("role") == "refine":
        # 细化子区: 空心虚线, 标签放右上, 避免与主区域标签重叠
        ax.add_patch(Rectangle(
            (x0, bottom), max(1, x1 - x0 + 1), top - bottom,
            facecolor="none", edgecolor=col, linewidth=0.7,
            linestyle="--", alpha=0.85, zorder=1.15))
        ax.text(x0 + 0.6, top, z.get("label", "细化"),
                color=col, fontsize=5.0, ha="left", va="bottom",
                zorder=2.5, clip_on=True, alpha=0.9,
                bbox=dict(boxstyle="round,pad=0.05", facecolor=C_BG,
                          edgecolor="none", alpha=0.5))
        return
    ax.add_patch(Rectangle(
        (x0, bottom), max(1, x1 - x0 + 1), top - bottom,
        facecolor=col, alpha=alpha, edgecolor="none", zorder=0.3))
    # 上下边框 + 起点竖线: 重叠区域也能分辨边界和起点
    kind = z.get("kind", "OB")
    lw = 1.1 if alpha >= 0.07 else 0.7
    ls = ":" if kind == "FVG" else "-"
    ea = 0.85 if alpha >= 0.07 else 0.45
    ax.plot([x0, x1 + 0.5], [top, top], color=col, linewidth=lw,
            linestyle=ls, alpha=ea, zorder=1.1)
    ax.plot([x0, x1 + 0.5], [bottom, bottom], color=col, linewidth=lw,
            linestyle=ls, alpha=ea, zorder=1.1)
    ax.plot([x0, x0], [bottom, top], color=col, linewidth=1.2,
            alpha=0.8 if alpha >= 0.07 else 0.45, zorder=1.1)
    # 区域名直接写在色带内 (左端), 不占左栏标签位
    label = z.get("label")
    if label:
        st = {"fresh": "新", "touched": "触", "filled": "填",
              "broken": "破"}.get(z.get("status"), "")
        ax.text(x0 + 0.8, (top + bottom) / 2,
                f"{label}{('·' + st) if st else ''}",
                color=col, fontsize=5.8, ha="left", va="center",
                zorder=2.4, clip_on=True, alpha=0.95,
                bbox=dict(boxstyle="round,pad=0.06", facecolor=C_BG,
                          edgecolor="none", alpha=0.55))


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


# ── 单周期图 ─────────────────────────────────────────────────
def make_ladder_chart(df, symbol, tf, atr, out_path, n_bars=48,
                      levels=None, zones=None, context_levels=None,
                      context_zones=None, events=None,
                      header="", footer="", vol_mult=2.0,
                      ref_price=None, fib=None):
    _setup_font()
    fig = plt.figure(figsize=(11.0, 5.8), facecolor=C_BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 2.2], wspace=0.02,
                          left=0.03, right=0.93, top=0.86, bottom=0.10)
    axL = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1], sharey=axL)
    _draw_row(axL, axR, df, tf, atr, n_bars, levels, zones,
              context_levels, context_zones, events, vol_mult,
              ref_price=ref_price, fib=fib)
    axR.set_ylabel(tf.upper(), color=C_TEXT, fontsize=8)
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


# ── 多周期单图 (3行) ─────────────────────────────────────────
def make_ladder_panel(panels, symbol, out_path, header="", footer="",
                      n_bars=48, vol_mult=2.0, ref_price=None,
                      badge="", badge_color="#ff4d4f"):
    """panels: [{tf, df, atr, levels, zones, context_levels,
                 context_zones, events}, ...]"""
    _setup_font()
    n = len(panels)
    if n == 0:
        return ""
    fig = plt.figure(figsize=(11.0, 4.0 * n + 1.2), facecolor=C_BG)
    hr = [1.15] + [1.0] * (n - 1)
    # 顶部状态栏行数增加时下移面板, 避免压到第一行
    nlines = header.count("\n") + 1 if header else 0
    top = 0.94 - max(0, nlines - 2) * 0.022
    gs = fig.add_gridspec(n, 2, width_ratios=[1.12, 2.45],
                          height_ratios=hr, left=0.03, right=0.93,
                          top=max(0.88, top), bottom=0.07, hspace=0.18, wspace=0.02)
    for i, p in enumerate(panels):
        axL = fig.add_subplot(gs[i, 0])
        axR = fig.add_subplot(gs[i, 1], sharey=axL)
        _draw_row(axL, axR, p["df"], p.get("tf", ""), p.get("atr", 0.0),
                  n_bars, p.get("levels"), p.get("zones"),
                  p.get("context_levels"), p.get("context_zones"),
                  p.get("events"), vol_mult, ref_price=ref_price,
                  max_levels=p.get("max_levels", 3),
                  trade=p.get("trade"), fib=p.get("fib"))
        axR.set_ylabel(p.get("tf", "").upper(), color=C_TEXT, fontsize=8)
    if header:
        fig.text(0.01, 0.985, header, color=C_TEXT, fontsize=10,
                 ha="left", va="top")
    if badge:
        fig.text(0.99, 0.985, badge, color=badge_color, fontsize=11,
                 fontweight="bold", ha="right", va="top")
    if footer:
        fig.text(0.01, 0.02, footer, color=C_DIM, fontsize=8,
                 ha="left", va="bottom")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=C_BG,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path
