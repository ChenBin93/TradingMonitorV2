# 成交量分布监控（HVN / LVN / POC）

> 2026-12-07 新增；**2026-12-10 起默认关闭**（订单流研究结论：量分布更适合入场时参考，
> 不适合持续监控）。代码与测试保留，`volume_profile.enabled: true` 可恢复。
>
> **成交量在价格上的分布，不包含逐笔买卖方向，不是完整订单流。**
> 入口：`volume_profile.py` → `main.do_scan` 预警 → `chart.py` 叠加。

## 1. 定义

- **POC**（Point of Control）：窗口内成交量最大的价格 bin 中心。
- **HVN**（High Volume Node）：高成交量价格区。通常对应吸筹/派发、吸收、密集换手，价格进入后容易震荡/被吸收。
- **LVN**（Low Volume Node）：低成交量价格区。通常对应真空/快速通过，价格进入后容易加速。
- **VAH / VAL**（Value Area High/Low）：覆盖窗口 70% 成交量的价格区间上下沿。

## 2. 计算口径（`compute_volume_profile`）

1. 取传入 DataFrame 的尾部 `lookback` 根（默认 200；不足则用全部，最少 20 根）。
2. 价格范围 `[min(low), max(high)]` 等分 `n_bins`（默认 40）个 bin。
3. 每根 K 线的 `volume` **均匀摊到其 `high-low` 跨越的 bin**（业界常用近似；`high==low` 时全部落在单 bin）。
4. 对非零 bin 的成交量取分位：
   - `bin_vol > hvn_pct`（默认 70 分位）→ HVN
   - `bin_vol < lvn_pct`（默认 30 分位）或 `bin_vol == 0` → LVN
5. 相邻同类型 bin 合并成一个价格区间：`top/bottom`、量加权 `price`、`volume_pct`、`bins`。
6. POC = 最大 bin；VAH/VAL = 从最大 bin 开始累加到 70% 总量所覆盖的价格上下沿。

> 因果性：只看传入数据的尾部窗口。live 侧传入的 K 线已在数据入口过滤 `confirm=0`，所以不含未收盘 bar。窗口内分位是“当前可见历史”的静态分布，不是跨时间特征，也不使用未来数据。

## 3. 预警（`vp_events`）

| 级别 | 事件 | 触发 |
|---|---|---|
| L1 | `接近HVN` / `接近LVN` | 收盘在区间外，距离 ≤ `approach_atr`，且上一根在阈值外 |
| L2 | `进入HVN` / `进入LVN` | 收盘从区间外进入区间内 |
| L2 | `离开HVN` / `离开LVN` | 收盘从区间内离开（默认关闭，`emit_leave: true` 才报） |
| L2 | `穿POC` | 收盘跨越 POC |

- 每周期每根 bar 最多 `max_events` 条（默认 3），L2 优先于 L1。
- 与 SMC 一样按 `(symbol, timeframe)` 做同 bar 去重（`_VP_LAST_BAR`）。
- HVN 事件文案带 `量X%`；LVN 带 `真空`。

## 4. SMC 共振

SMC 区域与成交量节点重叠时，事件标签追加：

- `叠HVN`：SMC 区域与 HVN 区间重叠 ≥ 30% 区域宽度；
- `LVN`：SMC 区域与 LVN 区间重叠 ≥ 50% 区域宽度。

例：`1H FVG空 进入 47,778-46,106 反应:拒绝·叠HVN·顺4H`。
含义：这个 SMC 区域同时落在高成交量密集区/真空区，结构位置更值得看。

## 5. 图表

`chart.make_chart(..., vp=...)`：

- HVN：蓝色横带，标签 `HVN 价 量%`
- LVN：紫色横带，标签 `LVN 价`
- POC：橙色虚线 + `POC 价`
- VAH/VAL：浅蓝灰点线（比网格亮，避免与背景网格混淆）
- 每个面板只标最近的 1 个 HVN/1 个 LVN；POC/VAH/VAL 只在距当前价 ≤4×bin_size 时绘制；只画可见价格区间内的节点，避免远节点把面板 y 轴撑大。

## 6. 配置（`config.yaml`）

```yaml
volume_profile:
  enabled: true
  timeframes: ["1h", "4h", "日线"]
  lookback: 200
  bins: 40
  hvn_pct: 70
  lvn_pct: 30
  approach_atr: 0.5
  max_events: 3
  emit_leave: false
```

## 7. 验证

```bash
python3 -m pytest tests/test_volume_profile.py -q
python3 -m pytest tests/test_smc.py -q
```

覆盖：POC/HVN/LVN/VAH/VAL、相邻 bin 合并、尾部窗口因果性、进入/离开/接近/穿 POC、SMC 与 HVN 重合标签。

## 8. 局限与下一步

- **不是订单流**：只有 OHLCV 总量，没有 taker buy/sell 方向。HVN/LVN 是“成交量在价格上的分布”，只能作为订单分布代理。
- **真正的订单流**需要 OKX `trades` WebSocket（逐笔 side），维护滚动 taker delta、吸收、背离；这是下一步，不在本模块。
- **lookback 敏感**：200 根 1h ≈ 8 天，市场状态切换后旧 HVN 会过期；不同周期独立，不能直接跨周期套用。
- **零成交量 bin** 会被当成 LVN（真空），在数据缺口/极端跳空时可能产生较宽的 LVN，需要结合价格结构看。
- **描述性监控**，不构成方向或 edge 结论。
