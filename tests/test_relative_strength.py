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
    closes["STRONG"] = pd.Series(_mk(b, 1.2, 0.8, 0.0005), index=idx)
    closes["WEAK"] = pd.Series(_mk(b, 0.8, 1.2, -0.0005), index=idx)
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
    assert s["up"] > s["down"] and s["asym_pct"] > w["asym_pct"]
    assert w["up"] < w["down"]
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


def test_direction_score_signs():
    strong = {"mom_pct": 90, "asym_pct": 80}
    weak = {"mom_pct": 10, "asym_pct": 20}
    # 多头要强; 空头要弱
    assert rsm.direction_score(strong, "long") > 80
    assert rsm.direction_score(weak, "long") < 20
    assert rsm.direction_score(weak, "short") > 80
    assert rsm.direction_score(strong, "short") < 20


def test_direction_score_asym_weight_for_short():
    # 同样 mom=50, asym 低对空头更重要 (0.65 权重)
    low_asym = {"mom_pct": 50, "asym_pct": 10}
    hi_asym = {"mom_pct": 50, "asym_pct": 90}
    assert (rsm.direction_score(low_asym, "short")
            - rsm.direction_score(hi_asym, "short")) > 50
    assert rsm.direction_score(None, "short") is None
    assert rsm.direction_score({"mom_pct": 50, "asym_pct": 50},
                               "neutral") is None


def test_verdict_thresholds():
    assert rsm.verdict(70) == "有利"
    assert rsm.verdict(50) == "中性"
    assert rsm.verdict(20) == "不利"
    assert rsm.verdict(None) == ""


def test_vol_normalization_removes_high_vol_bias():
    """同样跟随大盘, 3 倍波动不应因绝对涨幅大而排前"""
    n = 900
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    b = np.sign(np.sin(np.arange(n) / 7.0)) * 0.004
    b = b + rng.normal(0, 0.0003, n)
    closes = {"BTC/USDT:USDT": pd.Series((1 + b).cumprod() * 40000,
                                         index=idx)}
    closes["HIGH"] = pd.Series((1 + 3 * b).cumprod() * 100, index=idx)
    closes["LOW"] = pd.Series((1 + 1 * b).cumprod() * 100, index=idx)
    for i in range(5):
        closes[f"R{i}"] = pd.Series((1 + b * (1 + i * 0.1)).cumprod() * 100,
                                    index=idx)
    out = rsm.compute_market_rs(closes)
    # 归一后超额 z 应几乎相同; 原始口径下 HIGH 会是 LOW 的 3 倍
    assert abs(out["HIGH"]["excess"] - out["LOW"]["excess"]) < 0.2
    assert out["HIGH"]["beta"] > 2.5 and out["LOW"]["beta"] < 1.5


def test_select_universe_sizes_and_overlap():
    rs = {}
    for i in range(60):
        rs[f"S{i}"] = {"mom_pct": 100 - i * 1.5, "asym_pct": 100 - i * 1.5}
    out = rsm.select_universe(rs, long_n=20, short_n=20)
    assert len(out["long"]) == 20 and len(out["short"]) == 20
    assert out["long"].isdisjoint(out["short"])
    assert "S0" in out["long"] and "S59" in out["short"]
