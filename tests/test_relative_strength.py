#!/usr/bin/env python3
"""双基准相对强弱测试 — 非对称捕获 / 残差 / 横截面百分位 / 分歧标签"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import relative_strength as rsm  # noqa: E402


def _mk(bench, up_mult, dn_mult, extra=0.0, noise=0.0004, seed=0):
    rng = np.random.default_rng(seed)
    r = np.where(bench > 0, bench * up_mult, bench * dn_mult)
    r = r + rng.normal(0, noise, len(bench)) + extra
    return (1 + r).cumprod() * 100


def _closes(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    b = np.sign(np.sin(np.arange(n) / 9.0)) * 0.004
    b = b + rng.normal(0, 0.0005, n)
    closes = {"BTC/USDT:USDT": pd.Series((1 + b).cumprod() * 40000,
                                         index=idx)}
    closes["STRONG"] = pd.Series(_mk(b, 1.6, 0.4, 0.0002), index=idx)
    closes["WEAK"] = pd.Series(_mk(b, 0.4, 1.6, -0.0002), index=idx)
    closes["FLAT"] = pd.Series(_mk(b, 1.0, 1.0), index=idx)
    for i in range(5):
        closes[f"R{i}"] = pd.Series(
            _mk(b, 1 + rng.uniform(-.2, .2), 1 + rng.uniform(-.2, .2)),
            index=idx)
    return closes


def test_percentile_and_capture_order():
    out = rsm.compute_market_rs(_closes())
    s, w, f = out["STRONG"], out["WEAK"], out["FLAT"]
    assert s["mom_pct"] > f["mom_pct"] > w["mom_pct"]
    assert s["up"] > 1.0 and s["down"] < 1.0 and s["asym"] > 0
    assert w["up"] < 1.0 and w["down"] > 1.0 and w["asym"] < 0
    assert s["resid"] > 0 > w["resid"]
    assert s["asym_pct"] > w["asym_pct"]


def test_divergence_labels():
    assert rsm.divergence(80, 80) == "真强"
    assert rsm.divergence(20, 20) == "双弱"
    assert rsm.divergence(80, 30) == "跟涨"
    assert rsm.divergence(30, 80) == "抗跌"
    assert rsm.divergence(50, 50) == "中性"


def test_insufficient_data_returns_empty():
    idx = pd.date_range("2026-01-01", periods=900, freq="h")
    closes = {f"S{i}": pd.Series(np.linspace(1, 2, 900), index=idx)
              for i in range(3)}
    assert rsm.compute_market_rs(closes) == {}
