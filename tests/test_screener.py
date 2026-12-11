#!/usr/bin/env python3
"""每日选池辅助函数测试 — 分类 / 存取"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import screener  # noqa: E402


def _base(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.004, n)


def _series(b, beta=1.0, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    r = b * beta + rng.normal(0, noise, len(b))
    idx = pd.date_range("2026-01-01", periods=len(b), freq="h")
    return pd.Series((1 + r).cumprod() * 100, index=idx)


def test_classify_by_spot_and_corr():
    b = _base()
    closes = {"BTC/USDT:USDT": _series(b, 1.0)}
    closes["WITHSPOT/USDT:USDT"] = _series(b, 0.5, 0.002, seed=2)
    closes["PERPONLY_CORR/USDT:USDT"] = _series(b, 1.0, 0.001, seed=3)
    closes["PERPONLY_LOW/USDT:USDT"] = _series(b, 0.0, 0.004, seed=4)
    spots = {"WITHSPOT"}
    assert screener.classify_crypto(closes, "WITHSPOT/USDT:USDT",
                                    spots) == "crypto"
    assert screener.classify_crypto(closes, "PERPONLY_CORR/USDT:USDT",
                                    spots) == "crypto"
    assert screener.classify_crypto(closes, "PERPONLY_LOW/USDT:USDT",
                                    spots) == "other"
    # 显式名单优先
    assert screener.classify_crypto(closes, "NVDA/USDT:USDT",
                                    spots) == "other"


def test_pool_roundtrip():
    pool = {"date": "2026-12-11", "long": ["A/USDT:USDT"],
            "short": ["B/USDT:USDT"], "scanned": 2}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "u.json")
        screener.save_pool(pool, path)
        got = screener.load_pool(path)
        assert got == pool
        assert screener.pool_symbols(got) == ["A/USDT:USDT", "B/USDT:USDT"]
