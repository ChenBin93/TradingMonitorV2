#!/usr/bin/env python3
"""信号引擎统一接口 (signal_base)

多策略框架的信号源协议 + 注册表。所有策略引擎实现同一接口, 由
unified.py 按 config 的 engine 名实例化, 逐 bar 驱动。

协议 (现有 bb60_signal/bbml_signal 均已满足):
    class StrategySignal:
        @classmethod
        def from_json(cls, path: str) -> "StrategySignal"   # 加载冻结模型
        def add_bar(self, bar: dict) -> None                 # 喂历史/累积 (可选)
        def on_bar(self, bar: dict) -> dict                  # 每根已收盘 bar → 动作
        def snapshot(self) -> dict                           # 引擎内部状态 (status 展示)

动作 dict 协议 (on_bar 返回):
    {"action": "open" | "close" | "hold" | "none" | "pending" | "pending_close",
     "side": "long" | "short",
     "price": float,          # 期望成交价 (open=信号价; close 可能为 mid 限价)
     "reason": str, "bar_ts": ts, ...}

    open/pending      → trader 开仓
    close/pending_close → trader 平仓
    hold/none         → 无动作
    pending* 表示"信号产生 bar", 下根 bar 才真正成交 (两拍执行, 见 bb60)。

统一框架只认 action∈{open, close, hold, none}; 若引擎返回 pending*,
unified 视同"hold + 记 pending 状态", 待下根 open 时引擎自然返回真 open。
"""
import logging

log = logging.getLogger("trader.signal_base")


class SignalEngine:
    """协议基类 — 子类实现具体策略。

    不强制抽象方法 (鸭子类型), 但新策略应实现 from_json/on_bar/snapshot。
    """

    # 引擎需要的最小预热 bar 数 (trader 在喂入这么多根前不动作)
    WARMUP = 0

    def on_bar(self, bar: dict) -> dict:
        raise NotImplementedError

    def snapshot(self) -> dict:
        return {}

    # 可选: 是否"两拍执行" (pending 后下根成交)。默认 False = 信号 bar 立即执行。
    TWO_PHASE = False


# ── 注册表: engine 名 → 类 ─────────────────────────────────────
# 新策略: 实现协议后在 config 用 engine 名引用, 并在下方注册。
_REGISTRY: dict[str, type] = {}


def register(name: str, cls: type):
    _REGISTRY[name] = cls
    return cls


def get_engine_cls(name: str) -> type:
    if name not in _REGISTRY:
        raise KeyError(f"未知引擎: {name!r}. 已注册: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_engines() -> list[str]:
    return sorted(_REGISTRY)


# ── 内建引擎注册 ───────────────────────────────────────────────
def _register_builtins():
    if _REGISTRY:
        return
    try:
        from live_trader.bb60_signal import BB60Signal
        register("bb60", BB60Signal)
        log.debug("注册引擎: bb60")
    except ImportError as e:
        log.debug("bb60 未注册: %s", e)
    try:
        from live_trader.bbml_signal import BBMLSignal
        register("bbml", BBMLSignal)
        log.debug("注册引擎: bbml")
    except ImportError as e:
        log.debug("bbml 未注册: %s", e)
    try:
        from live_trader import rules_signal  # noqa: F401  (自注册 candle_*/ma_*)
    except ImportError as e:
        log.debug("rules_signal 未注册: %s", e)


_register_builtins()
