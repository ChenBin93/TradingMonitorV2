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


def test_all_candidates_turnover_floor():
    class FakeOKX:
        def get_top_markets(self, n):
            return [("BTC/USDT:USDT", 5e9), ("AAA/USDT:USDT", 50e6),
                    ("BBB/USDT:USDT", 1e6), ("NVDA/USDT:USDT", 80e6),
                    ("CCC/USDT:USDT", 5e6)]

    stats = {}
    out = screener.all_candidates(FakeOKX(), 250, 5e6, stats)
    assert out == ["BTC/USDT:USDT", "AAA/USDT:USDT", "CCC/USDT:USDT"]
    assert stats["dropped_turnover"] == 1
    assert stats["dropped_noncrypto"] == 1


def test_fetch_closes_coverage_filter():
    base = pd.Timestamp("2026-01-01")
    step = pd.Timedelta(hours=1)

    class FakeOKX:
        def fetch_ohlcv(self, sym, tf, limit):
            if sym == "GAP/USDT:USDT":
                ts = ([base + i * step for i in range(150)]
                      + [base + (400 + i) * step for i in range(150)])
            else:
                ts = [base + i * step for i in range(300)]
            return [dict(timestamp=t, open=1.0, high=1.0, low=1.0,
                         close=1.0, volume=1.0) for t in ts]

    full = pd.DatetimeIndex([base + i * step for i in range(300)])
    assert abs(screener._coverage(full) - 1.0) < 1e-9

    stats = {}
    out = screener.fetch_closes(FakeOKX(), ["OK/USDT:USDT", "GAP/USDT:USDT"],
                               300, 1, min_coverage=0.98, stats=stats)
    assert set(out) == {"OK/USDT:USDT"}
    assert stats.get("gap") == 1


def test_fetch_activity_empty_ratio():
    class FakeOKX:
        def fetch_ohlcv(self, sym, tf, limit):
            bars = []
            for i in range(200):
                flat = sym.startswith("THIN") and i % 2 == 0
                bars.append(dict(
                    timestamp=pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=5 * i),
                    open=1.0, high=1.0 if flat else 2.0,
                    low=1.0, close=1.0, volume=0.0 if flat else 5.0))
            return bars

    act = screener.fetch_activity(FakeOKX(), ["THICK/USDT:USDT",
                                              "THIN/USDT:USDT"], 300, 1)
    assert act["THICK/USDT:USDT"] == 0.0
    assert abs(act["THIN/USDT:USDT"] - 0.5) < 1e-9


def test_filter_active_drops_empty_bars():
    class FakeOKX:
        def fetch_ohlcv(self, sym, tf, limit):
            thin = sym.startswith("THIN")
            out = []
            for i in range(200):
                flat = thin and i % 2 == 0
                out.append(dict(
                    timestamp=pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=5 * i),
                    open=1.0, high=1.0 if flat else 2.0, low=1.0,
                    close=1.0, volume=0.0 if flat else 5.0))
            return out

    keep, dropped = screener.filter_active(
        FakeOKX(), ["OKA/USDT:USDT", "OKB/USDT:USDT", "THIN/USDT:USDT"],
        0.05, 1)
    assert keep == ["OKA/USDT:USDT", "OKB/USDT:USDT"]
    assert dropped == 1
