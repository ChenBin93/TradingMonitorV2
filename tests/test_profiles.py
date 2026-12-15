#!/usr/bin/env python3
"""双 profile: 配置合并 / 1H 区域细化"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402


def test_deep_merge():
    a = {"profile": {"name": "1H", "zone_tf": "1h"}, "health": {"port": 8080}}
    main._deep_merge(a, {"profile": {"name": "15M"}, "health": {"port": 8081}})
    assert a["profile"] == {"name": "15M", "zone_tf": "1h"}
    assert a["health"]["port"] == 8081


def test_profile_overlay():
    cfg = main.load_config(overlay="config_15m.yaml")
    assert cfg["profile"]["name"] == "15M"
    assert cfg["profile"]["zone_tf"] == "15m"
    assert cfg["health"]["port"] == 8081
    assert cfg["logging"]["file"].endswith("main_15m.log")
    assert cfg["alerts"]["holding_budget_hours"] == 2


def test_context_events_only_for_1h():
    assert main._keeps_context_events({"name": "1H"}) is True
    assert main._keeps_context_events({"name": "15M"}) is False
    assert main._keeps_context_events(None) is True


def test_attach_refine():
    zone = {"side": "support", "top": 110.0, "bottom": 100.0}
    ob15 = [
        {"kind": "FVG", "side": "bullish", "top": 108.0, "bottom": 105.0},
        {"kind": "OB", "side": "bullish", "top": 120.0, "bottom": 118.0},
    ]
    main._attach_refine(zone, ob15)
    assert zone["refine"]["kind"] == "FVG"
    assert zone["refine"]["tf"] == "15M"
    zone2 = {"side": "support", "top": 110.0, "bottom": 100.0}
    main._attach_refine(zone2, [{"kind": "FVG", "side": "bullish",
                                 "top": 108.0, "bottom": 105.0}], "5M")
    assert zone2["refine"]["tf"] == "5M"
    assert zone["refine"]["top"] == 108.0


def test_attach_refine_requires_overlap():
    zone = {"side": "resistance", "top": 110.0, "bottom": 100.0}
    # 方向相反 → 不细化
    main._attach_refine(zone, [{"kind": "OB", "side": "bullish",
                                "top": 108.0, "bottom": 105.0}])
    assert "refine" not in zone
    # 同向但在区域外 → 不细化
    main._attach_refine(zone, [{"kind": "OB", "side": "bearish",
                                "top": 120.0, "bottom": 118.0}])
    assert "refine" not in zone
