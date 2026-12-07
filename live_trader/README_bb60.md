# bb60_long 模拟盘接入记录 — 校准实盘 vs 回测

**日期**: 2026-09-04
**状态**: demo (OKX sandbox) 运行中

## 目的

bb60_long (5M BB60/2σ 多头回归 + OLS 入场器) 回测已过 (三年样本外 +6.6bp/笔),
作为**校准策略**接入模拟盘: 重点是发现实盘系统与回测之间的执行差异。

## 实现 (live_trader/ 自包含, 不依赖 bb60_long/ 代码)

- `live_trader/bb60_signal.py` — 逐 bar 信号引擎:
  - BB60 (MA60±2σ ddof=0) 收盘破下轨进段, 回 mid−1.8σ 迟滞出段
  - 段内 9 特征 OLS 打分, 首根 > P70 阈 → 信号
  - **两拍执行**: 信号在 t 收盘产生 (pending), t+1 的 open 成交 (open/close 动作)
  - 回中轨 close≥mid → 下一根 open 平仓; MAX_HOLD 576 根边界保护
  - 段状态增量维护 + 指标窗口 cap 900 根 (性能与正确性)
- `live_trader/main_bb60.py` — demo 循环 (paper replay + okx 轮询)
- `live_trader/config_bb60.yaml`, state 目录 `live_trader/state_bb60`, 端口 8096

## 验证结果

1. **引擎 vs 规格参考实现** (live_trader/tests/test_bb60_alignment.py):
   - 5000 根 (2026-07-15~08-01): 9 笔, 入场+出场逐笔价差 = 0 → PASS
   - 参考实现 30000 根: 105 笔 (量级合理, 与 README 三年 690 笔/年一致)
2. **paper 回放链路** (main_bb60 --feed replay 同区间): 9 笔,
   成交价与引擎直跑完全一致 → 实盘链路 (broker 撮合/状态/持久化) 无失真
3. **修复**: ReplayFeed start 参数 SQL bug (AND 拼到 ORDER BY 后, start 过滤从未生效)

## 实盘口径注意 (校准重点)

- 引擎按回测语义: 信号 t 收盘 → t+1 **open** 成交
- demo 实际执行: 轮询发现已收盘 bar t+1 (引擎给 open 动作) 后立即市价成交
  → 实际成交价 ≈ 信号后第一个可交易时刻的市价, 与 t+1 open 的差 = 待量化滑点
- OKX fetch_ohlcv 返回最后一根**未收盘** bar → 已剔除 (close 是实时价会污染引擎)
- 成本: demo 真实费率记账, 回测 4bp maker 口径

## 运行

```bash
python3 live_trader/main_bb60.py --mode okx              # demo (sandbox)
python3 live_trader/main_bb60.py --mode paper --feed replay --start 2026-07-15
curl localhost:8096/status                               # 状态
```

## 待观察

- demo 自然触发交易后: 对比 sig_px (引擎 open 价) vs fill_px (实际成交) 差
- 持仓周期 vs 回测持仓中位 30 根 (2.5h) 是否一致
- 出场 (mid_revert) 是否按预期在回中轨附近成交
