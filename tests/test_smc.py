#!/usr/bin/env python3
"""smc.py 单元测试 — FVG/OB 因果检测与区域行为

运行: python3 -m pytest tests/test_smc.py -q
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import smc  # noqa: E402


def mk(rows):
    a = np.asarray(rows, float)
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(a), freq="h"),
        "open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3],
        "volume": a[:, 4] if a.shape[1] > 4 else np.ones(len(a)),
    })


def _fvg_df():
    # 前 30 根窄幅横盘 (给 ATR 热身, 且不产生 FVG), 随后:
    # bar31 = 位移阳线; bar32 low(103.5) > bar30 high(101) → 多头 FVG [101, 103.5]
    rows = [[100, 100.8, 99.5, 100.2] for _ in range(30)]
    rows += [
        [100.2, 101.0, 99.8, 100.0],   # 30
        [100.0, 104.0, 100.0, 103.0],  # 31
        [104.0, 106.0, 103.5, 105.0],  # 32
    ]
    return mk(rows)


def _ob_df():
    rows = []
    for _ in range(40):
        rows.append([100, 101, 99.5, 100.5])
    rows += [
        [100.5, 101.5, 100.0, 101.0],   # 40
        [101.0, 102.0, 100.5, 101.5],   # 41
        [101.5, 103.0, 101.0, 102.5],   # 42
        [102.5, 105.0, 102.0, 104.5],   # 43
        [104.5, 108.0, 104.0, 107.0],   # 44
        [107.0, 110.0, 106.5, 109.0],   # 45 swing high
        [109.0, 109.5, 107.0, 108.0],   # 46
        [108.0, 108.5, 105.0, 106.0],   # 47 OB (阴线)
        [106.0, 111.5, 105.5, 111.0],   # 48 收盘突破 110
    ]
    return mk(rows)


def test_fvg_bullish_detection():
    df = _fvg_df()
    z = smc.detect_fvg(df, smc._atr(df))
    assert len(z) == 1
    z = z[0]
    assert (z.kind, z.side) == ("FVG", "bullish")
    assert z.bottom == 101.0 and z.top == 103.5
    assert z.created_at == 32
    assert z.origin_at == 31


def test_fvg_causal_confirmation():
    df = _fvg_df()
    assert smc.detect_fvg(df.iloc[:32], smc._atr(df.iloc[:32])) == []
    z = smc.detect_fvg(df, smc._atr(df))
    assert len(z) == 1 and z[0].created_at == 32


def test_fvg_filter_small_gap():
    rows = [[100, 100.8, 99.5, 100.2] for _ in range(30)]
    rows += [
        [100.2, 101.0, 100.0, 100.5],
        [100.5, 101.02, 100.5, 101.0],
        [101.0, 101.10, 101.01, 101.05],
    ]
    df = mk(rows)
    assert smc.detect_fvg(df, smc._atr(df)) == []


def test_ob_bullish_detection():
    df = _ob_df()
    z = smc.detect_ob(df, smc._atr(df))
    assert z, "应检出多头 OB"
    z = z[-1]
    assert (z.kind, z.side) == ("OB", "bullish")
    assert z.origin_at == 47
    assert z.created_at == 48
    assert z.bottom == 105.0 and z.top == 108.5


def test_ob_causal_confirmation():
    df = _ob_df()
    # 突破 bar 之前不得出现该 OB
    z_before = smc.detect_ob(df.iloc[:48], smc._atr(df.iloc[:48]))
    assert all((x.created_at < 48) for x in z_before)
    z_full = smc.detect_ob(df, smc._atr(df))
    assert any(x.created_at == 48 and x.side == "bullish" for x in z_full)


def test_zone_status_transitions():
    df = _fvg_df()
    atr = smc._atr(df)
    z = smc.detect_fvg(df, atr)[0]
    z = smc.annotate(z, df, atr, 240)
    assert z.status == "fresh" and z.first_touch_at is None

    # 触碰但收在区内
    base = _fvg_df()
    df2 = pd.concat([base, mk([[105, 105.5, 102.5, 103.0]])],
                    ignore_index=True)
    z2 = smc.annotate(smc.detect_fvg(df2, smc._atr(df2))[0],
                      df2, smc._atr(df2), 240)
    assert z2.status == "touched"
    assert z2.first_touch_at == 33
    assert z2.reaction == "inside"

    # 触后收盘回到区域上方 → 拒绝
    df3 = pd.concat([df2, mk([[103, 106, 103.0, 105.0]])],
                    ignore_index=True)
    z3 = smc.annotate(smc.detect_fvg(df3, smc._atr(df3))[0],
                      df3, smc._atr(df3), 240)
    assert z3.reject_at == 34
    assert z3.status == "touched"

    # 收盘穿透下沿 → broken
    df4 = pd.concat([df2, mk([[103, 103.5, 99.0, 100.0]])],
                    ignore_index=True)
    z4 = smc.annotate(smc.detect_fvg(df4, smc._atr(df4))[0],
                      df4, smc._atr(df4), 240)
    assert z4.break_at == 34
    assert z4.status == "broken"


def test_events_fire_once_and_on_break():
    base = _fvg_df()
    df_touch = pd.concat([base, mk([[105, 105.5, 102.5, 103.0]])],
                         ignore_index=True)
    ev = smc.analyze(df_touch, tf="1h")["events"]
    fvg_ev = [e for e in ev if e["kind"] == "FVG"]
    assert len(fvg_ev) == 1 and fvg_ev[0]["level"] == "L2"
    assert "停留" in fvg_ev[0]["desc"]

    # 再下一根不重复报警
    df_after = pd.concat([df_touch, mk([[103, 103.5, 102.0, 102.5]])],
                         ignore_index=True)
    ev2 = [e for e in smc.analyze(df_after, tf="1h")["events"]
           if e["kind"] == "FVG"]
    assert ev2 == []

    # 收盘穿透 → L3
    df_break = pd.concat([df_touch, mk([[103, 103.5, 99.0, 100.0]])],
                         ignore_index=True)
    ev3 = [e for e in smc.analyze(df_break, tf="1h")["events"]
           if e["kind"] == "FVG"]
    assert len(ev3) == 1 and ev3[0]["level"] == "L3"


def test_no_future_detection_equivalence():
    df = _ob_df()
    full_fvg = smc.detect_fvg(df, smc._atr(df))
    full_ob = smc.detect_ob(df, smc._atr(df))
    for t in (47, 48, 49):
        fvg_t = smc.detect_fvg(df.iloc[:t + 1], smc._atr(df.iloc[:t + 1]))
        ob_t = smc.detect_ob(df.iloc[:t + 1], smc._atr(df.iloc[:t + 1]))
        assert [(z.kind, z.side, z.top, z.bottom, z.created_at) for z in fvg_t] == \
               [(z.kind, z.side, z.top, z.bottom, z.created_at)
                for z in full_fvg if z.created_at <= t]
        assert [(z.kind, z.side, z.top, z.bottom, z.created_at) for z in ob_t] == \
               [(z.kind, z.side, z.top, z.bottom, z.created_at)
                for z in full_ob if z.created_at <= t]


def test_fill_event_without_close_break():
    df = pd.concat([_fvg_df(), mk([[104, 104.5, 100.5, 102.0]])],
                   ignore_index=True)
    ev = [e for e in smc.analyze(df, tf="1h")["events"]
          if e["kind"] == "FVG"]
    assert len(ev) == 1 and ev[0]["level"] == "L2"
    assert "回补" in ev[0]["desc"]


def test_break_same_bar_prefers_l3():
    df = pd.concat([_fvg_df(), mk([[103, 103.5, 99.0, 100.0]])],
                   ignore_index=True)
    ev = [e for e in smc.analyze(df, tf="1h")["events"]
          if e["kind"] == "FVG"]
    assert len(ev) == 1 and ev[0]["level"] == "L3"


def test_approach_event_only_on_crossing():
    # 收盘 105 → 104.2 (low 104.0, 未触及 top=103.5), 距离从 >阈值 进入 ≤阈值
    df = pd.concat([_fvg_df(), mk([[105, 105.2, 104.0, 104.2]])],
                   ignore_index=True)
    ev = [e for e in smc.analyze(df, tf="1h")["events"]
          if e["kind"] == "FVG"]
    assert len(ev) == 1 and ev[0]["level"] == "L1"
    assert "接近" in ev[0]["desc"]

    # 已在阈值内继续横盘 → 不重复报
    df2 = pd.concat([df, mk([[104.2, 104.6, 104.0, 104.3]])],
                    ignore_index=True)
    ev2 = [e for e in smc.analyze(df2, tf="1h")["events"]
           if e["kind"] == "FVG"]
    assert ev2 == []


def test_smc_vp_confluence_tag():
    df = pd.concat([_fvg_df(), mk([[105, 105.5, 102.5, 103.0]])],
                   ignore_index=True)
    prof = {"hvns": [{"price": 102.2, "top": 103.0, "bottom": 101.5,
                      "volume_pct": 0.2}],
            "lvns": [], "poc": 102.0, "bin_size": 0.5}
    ev = [e for e in smc.analyze(df, tf="1h", vp=prof)["events"]
          if e["kind"] == "FVG"]
    assert len(ev) == 1 and "叠HVN" in ev[0]["desc"]


def test_ob_origin_modes():
    o = np.array([10, 10, 10, 10, 10, 10], float)
    c = np.array([10, 10, 9, 9.5, 10, 12], float)
    h = np.array([10.5, 10.5, 10.2, 10.1, 10.4, 12.5], float)
    l = np.array([9.5, 9.5, 9.0, 9.4, 9.8, 11.0], float)
    assert smc._ob_origin(o, c, h, l, 5, 5, True, "leg_extreme") == 2
    assert smc._ob_origin(o, c, h, l, 5, 5, True, "last_opposite") == 3
    # 锚定 swing low (index 4) 后回找反向 K: 3
    assert smc._ob_origin(o, c, h, l, 5, 5, True, "leg_extreme",
                          anchor=4) == 3


def test_ob_delayed_displacement_confirmation():
    # 第一次 BOS 位移不足时不消费 swing; 后续 bar 位移够了再确认 OB
    df = pd.concat([_ob_df(), mk([[111, 125, 110, 124]])], ignore_index=True)
    z = smc.detect_ob(df, smc._atr(df),
                      cfg={"ob": {"min_disp_atr": 5.0}})
    assert not any(x.created_at == 48 for x in z)
    assert any(x.created_at == 49 and x.side == "bullish" for x in z)


def test_analyze_shape_and_dedupe():
    df = _fvg_df()
    out = smc.analyze(df, tf="1h")
    assert set(out) == {"zones", "events", "nearest"}
    for z in out["zones"]:
        assert z["top"] > z["bottom"]
        assert z["status"] in ("fresh", "touched", "filled", "broken", "stale")


def test_tag_bb_overlap():
    import numpy as np
    import pandas as pd
    from smc import Zone, tag_bb_overlap
    n = 80
    c = np.full(n, 100.0)
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
                       "open": c, "high": c, "low": c, "close": c,
                       "volume": np.ones(n)})
    atr = np.ones(n)
    z1 = Zone(kind="OB", side="bearish", top=101.0, bottom=99.0,
              created_at=70, origin_at=69)
    z2 = Zone(kind="OB", side="bearish", top=110.0, bottom=108.0,
              created_at=70, origin_at=69)
    tag_bb_overlap([z1, z2], df, atr)
    assert z1.meta.get("bb_overlap") is True
    assert z2.meta.get("bb_overlap") is False
