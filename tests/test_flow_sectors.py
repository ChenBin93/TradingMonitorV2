#!/usr/bin/env python3
"""板块共振 + 资金流 测试"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flow as fl  # noqa: E402
import sectors  # noqa: E402
from relative_strength import select_universe  # noqa: E402


def _series(seed=0, drift=0.001, n=200):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.005, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def test_z_return_sign():
    up = sectors.z_return(_series(1, 0.002))
    dn = sectors.z_return(_series(2, -0.002))
    assert up is not None and dn is not None
    assert up > 0 > dn


def test_sector_compute():
    closes = {}
    smap = {}
    for i in range(3):
        sym = f"A{i}/USDT:USDT"
        closes[sym] = _series(10 + i, 0.002)
        smap[f"A{i}"] = "A"
    for i in range(3):
        sym = f"B{i}/USDT:USDT"
        closes[sym] = _series(20 + i, -0.002)
        smap[f"B{i}"] = "B"
    out = sectors.compute(closes, smap)
    assert out["A0/USDT:USDT"]["sector"] == "A"
    assert out["A0/USDT:USDT"]["sector_mom"] > out["B0/USDT:USDT"]["sector_mom"]
    assert out["A0/USDT:USDT"]["sector_breadth"] >= 2 / 3
    assert out["B0/USDT:USDT"]["sector_breadth"] <= 1 / 3
    assert out["A0/USDT:USDT"]["sector_n"] == 3


def test_sector_skips_small_group():
    closes = {f"A{i}/USDT:USDT": _series(i) for i in range(2)}
    smap = {f"A{i}": "A" for i in range(2)}
    assert sectors.compute(closes, smap) == {}


class _Resp:
    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d


def test_flow_parsing(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        if "open-interest-volume" in url:
            return _Resp({"code": "0", "data": [["t", 200, 1], ["t", 100, 1]]})
        if "taker-volume" in url:
            return _Resp({"code": "0", "data": [["t", 60, 40]]})
        if "long-short-account-ratio" in url:
            return _Resp({"code": "0", "data": [["t", "1.8"]]})
        if "funding-rate" in url:
            return _Resp({"code": "0", "data": [{"fundingRate": "0.0001"}]})
        return _Resp({"code": "0", "data": []})

    monkeypatch.setattr(fl.requests, "get", fake_get)
    sym = "AAA/USDT:USDT"
    assert abs(fl.oi_change(sym) - 100.0) < 1e-9
    assert abs(fl.taker_bias(sym) - 20.0) < 1e-9
    assert abs(fl.ls_ratio(sym) - 1.8) < 1e-9
    assert abs(fl.funding_rate(sym) - 0.01) < 1e-9


def test_flow_tag():
    assert fl.flow_tag(5, 5) == "资+"
    assert fl.flow_tag(5, -5) == "资-"
    assert fl.flow_tag(-5, 5) == "资~"
    assert fl.flow_tag(None, 5) == ""


def test_select_universe_veto_sides():
    rs_map = {
        "X/USDT:USDT": {"mom_pct": 90, "asym_pct": 90},
        "Y/USDT:USDT": {"mom_pct": 80, "asym_pct": 80},
        "Z/USDT:USDT": {"mom_pct": 20, "asym_pct": 20},
    }
    pools = select_universe(rs_map, 1, 1)
    assert pools["long"] == {"X/USDT:USDT"}
    assert pools["short"] == {"Z/USDT:USDT"}

    pools = select_universe(rs_map, 1, 1, veto={"short": {"Z/USDT:USDT"}})
    assert pools["short"] == {"Y/USDT:USDT"}
    assert pools["long"] == {"X/USDT:USDT"}

    pools = select_universe(rs_map, 1, 1, veto={"long": {"X/USDT:USDT"}})
    assert pools["long"] == {"Y/USDT:USDT"}
