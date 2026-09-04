# live_trader — 顺趋势均值回归实盘交易系统

基于 [STRATEGY.md](../STRATEGY.md) v1.0 策略的 OKX 永续合约实盘执行系统。

> **状态**: 开发中。当前为 **paper 模拟撮合模式**(无资金风险),OKX 真实接口已留好但需密钥且未经实盘验证。

## 策略一句话

顺 MA60 方向 + BB40±2σ 触及挂单入场 + 回归中轨 / 5ATR 止损 / 60 根超时出场。

## 架构

```
live_trader/
├── main.py          # 主循环: 每 5m 对齐收盘 → 信号→风控→执行→状态
├── signals.py       # 策略信号引擎 (纯函数, 无状态)
├── risk.py          # 风控: ATR 自适应仓位/日亏损熔断/连亏暂停/冷却
├── executor.py      # 执行: PaperBroker (模拟) + OkxBroker (ccxt 真实)
├── state.py         # 交易状态持久化 (JSON, 重启恢复)
├── monitor.py       # 健康检查 HTTP :8090
├── utils.py         # 指标 (SMA/σ/ATR, 左对齐无未来函数)
├── config.yaml      # 全部参数 (策略/风控/标的)
└── secrets.yaml.example  # OKX 密钥模板
```

### 数据流

```
行情(已收盘 bar)
  → 挂单成交判定 (bar high/low 覆盖挂单价)
  → 持仓出场判定 (止损/回归/超时)
  → 无持仓: 入场信号 (dev≤-2σ & close≥MA60 → 多)
  → 风控拦截 (仓位/熔断/冷却)
  → 挂限价单 (2σ 价)
  → 状态持久化 + /status 上报
```

## 用法

### paper 模式(默认, 无密钥)

```bash
cd /root/workspace/project/TradingMonitor/v2
python3 live_trader/main.py --mode paper
```

Paper 撮合逻辑与回测一致: 行情驱动, 前一根已收盘 bar 的 low/high 覆盖挂单价即成交, 成交价 = 挂单价。状态存 `live_trader/state/`。

### OKX 真实/测试网模式

```bash
cp live_trader/secrets.yaml.example live_trader/secrets.yaml
# 填入 api_key/api_secret/passphrase; 测试网在 config.yaml 设 okx.sandbox: true
python3 live_trader/main.py --mode okx
```

> **警告**: okx 模式会真实下单。上线前必须: ① 测试网完整跑通 ② 小资金纸面验证 ③ 人工确认风控参数。

## 监控

- `curl localhost:8090/healthz` — 存活探针
- `curl localhost:8090/status` — 持仓/挂单/风控/统计 JSON

## 风控(默认值)

| 项 | 值 | 说明 |
|---|---|---|
| 单笔风险 | 1% 权益 | 仓位 ∝ 1/ATR 自适应 |
| 日亏损熔断 | 5% | 达到停止开仓 |
| 连亏暂停 | 4 笔 | 暂停交易 |
| 止损冷却 | 1 小时 | 止损后冷却 |
| 权益下限 | 50U | 低于停止 |
| 杠杆建议 | BTC 3-5x | 山寨 2-3x |

## 与回测的关系

策略参数(bb_window/ma60/atr_stop/regress_sigma/timeout)必须与
`research/backtest_bb_strategy.py` 保持一致。**任何参数修改 = 重跑回测 + 更新本说明**。

## 开发计划

- [x] paper 模式端到端闭环(信号→成交开仓→出场→状态持久化)— 已通过 backtest.db 回放验证
- [x] 历史数据回放测试(`live_trader/tests/test_replay_e2e.py`)
- [ ] OKX 测试网验证(下单/查询/撤单/持仓)
- [ ] 风控压力测试(连亏/熔断/冷却)
- [ ] 多币支持(当前单币)

## 回测现状 (重要)

独立回测 (`research/backtest_bb_strategy.py`, 触及口径, 2026-08-30 修正):
- 入场 = 方向门控 (close≥MA60 收盘确认) + **盘中触及 2σ 价即成交** (不等收盘确认)
- 出场 = 止损/回归线 K线穿越; 6ATR 止损; 回归 sma±0.5σ; 60 根超时
- 真实 8 标的 3 年: **4703 笔, 胜率 90.8%, 平均净R +0.91** (4bp 成本后正期望)
- GBM 对照: WR 84-88%, avgR +0.69~0.83 → **真实优势 +0.13~0.17 R/笔**
  (触及回归的机械结构在随机游走也盈利, 真实市场优势是差值)
- 分币种全部转正: BTC +442 / ETH +591 / SOL +622 / DOGE +554 / AVAX +535 /
  ADA +523 / LINK +579 / ARB +437 (净R总额, 3年)
- paper 回放验证: 6 万根 5 笔 4 胜 1 负 +0.35U/100U
- 详见 `research/notes/backtest_bb_strategy_20260830.md`

**警示**: 回测假设成交价=2σ价/出场价=回归线价的理想价, 实盘有滑点/未成交/
深度风险。上线前必须: OKX 测试网完整周期 + 小资金纸面验证。

## 多策略多品种框架 (unified) — 模拟盘校准

`unified.py` 是统一执行框架: 单进程跑 N 个 (策略×品种) 单元, 核心目标
**核对信号价 vs 实际成交价误差** (滑点/延迟/order_id 对账)。

```bash
# paper 回放 (多品种交错, backtest.db)
python3 live_trader/unified.py --mode paper --feed replay --start 2026-07-01

# OKX demo (真实下单, 需 secrets_bbml.yaml)
python3 live_trader/unified.py --mode okx
```

- 配置: `config_unified.yaml` — strategies[] 声明 engine/symbols/alloc_pct;
  同 symbol 同一时刻只挂一个策略 (OKX 单向持仓单槽)
- 交易记录: `state_unified/trades.jsonl` 每笔闭环一行 (signal_px/fill_px/
  slip_bp/order_id/latency); 误差汇总见日志 "[误差报告]"
- 新增策略: 实现 signal 协议 (from_json/add_bar/on_bar/snapshot) 并在
  signal_base 注册, config 引用 engine 名即可
- 引擎契约: 开仓被风控拦截时 runner 调 engine.reject_open() 回滚,
  新策略需实现该方法
- 监控: `curl localhost:8097/status` (单元持仓/引擎/风控/误差汇总)
