# SMC 订单区域监控（FVG / OB）

> 2026-12-07 新增。**描述性监控，不构成方向预测或交易结论。**
> 入口：`smc.py`；接入 `main.py do_scan` → `early_warning` 预警文本 → `chart.py` 区域标注。

## 1. 区域定义（全部因果）

K 线时间戳 = bar 开盘；只用已收盘 bar。

### FVG（Fair Value Gap / 失衡）

3 根 K 线结构，第 3 根收盘后确认（`created_at = i`）：

- 多头：`low[i] > high[i-2]`，区域 `[high[i-2], low[i]]`
- 空头：`high[i] < low[i-2]`，区域 `[high[i], low[i-2]]`
- 中间 bar `i-1` 为位移 bar：实体 ≥ `min_body_atr`，默认要求方向与缺口一致
- 缺口宽度过滤：`[min_gap_atr, max_gap_atr]`（ATR 归一）

### OB（Order Block / 订单块）

1. `pivot_k` 根分形确认 swing high/low（第 `i+k` 根才可用）
2. 收盘突破最近一个已确认 swing high/low → BOS（结构突破）
3. 回找突破前 `lookback` 根内最后一根反向 K 线：
   - 多头 OB = 最后一根阴线；空头 OB = 最后一根阳线
   - `origin_mode: last_opposite` = BOS 前最后一根反向 K；
   - `origin_mode: leg_extreme` = 以腿起点（最近确认的 swing low/high）为锚，回找该锚点及之前的最后一根反向 K，更接近“整段位移的起点/订单块”。
4. 区域默认取该 K 线 `high-low`（`use_body: true` 时取实体）
5. 位移过滤：突破段幅度 ≥ `min_disp_atr`；区域宽度 ≤ `max_zone_atr`

OB 在突破 bar 收盘确认（`created_at = 突破 bar`）。若首次 BOS 时位移/宽度不达标，**不消费该 swing**：后续 bar 位移继续扩大、达标时再确认（`created_at = 达标 bar`，`origin_at` 仍是原反向 K 线），不使用未来数据。

## 2. 价格行为状态（`status`）

| 状态 | 含义 |
|---|---|
| `fresh` | 确认后尚未被触碰 |
| `touched` | 已被触碰，未完全回补 |
| `filled` | 影线已完全穿过区域（被回补） |
| `broken` | 收盘已穿过区域远端（失效） |
| `stale` | 超过周期有效期，不再报警（仍可画图） |

首次触碰当根收盘的反应 `reaction`：

- `reject`：收回区域外侧（多头收回上沿 / 空头收回下沿）
- `inside`：收在区域内
- `break`：直接收在区域远端之外

> 注意：`filled` 与 `broken` 的区分——影线穿透只算填充，收盘穿透才算失效。
> 这是保守口径，避免把插针当成结构破坏。

## 3. 预警级别与去重

| 级别 | 事件 | 触发 |
|---|---|---|
| L1 | `SMC接近` | fresh 区域距离 ≤ `approach_atr`，且上一根在阈值外（只报一次） |
| L2 | `SMC触碰` | 本根首次触碰 |
| L2 | `SMC拒绝` | 首次触碰后，本根收盘收回区域外侧 |
| L3 | `SMC穿透` | 本根收盘穿过区域远端 |

去重：

- 同一 `(symbol, timeframe)` 的同一根 bar 只推一次（扫描每 5m 一轮，1h/4h/日线 bar 不变）。
- 同一区域同一根 bar 只保留最高级别事件（L3 > L2 > L1）。
- 每周期最多展示 `max_show` 个区域（按距当前价排序）。

## 4. 配置（`config.yaml` → `smc`）

```yaml
smc:
  enabled: true
  timeframes: ["1h", "4h", "日线"]
  alert_timeframes: ["1h", "4h"]   # 日线只做 4H 叠加, 不单独报警
  approach_atr: 0.5
  max_show: 6
  max_dist_atr: 4.0
  fvg:
    min_gap_atr: 0.25
    max_gap_atr: 3.0
    min_body_atr: 0.35
    require_body_dir: true
  ob:
    pivot_k: 2
    lookback: 12
    min_disp_atr: 0.8
    max_zone_atr: 3.0
    use_body: false
```

周期有效期默认：15m 480 / 1h 240 / 4h 120 / 日线 60 根（可用 `smc.max_age_bars` 覆盖）。

## 5. 图表

`chart.make_chart(..., zones=...)`：

- FVG = 点线边框，OB = 实线/虚线边框（失效 OB 用虚线）
- 绿 = 多头区域（需求），红 = 空头区域（供给）
- 状态用结构区分：**失效 = 无填充 + 虚线轮廓**；老区域 = 淡填充 + 细边框；
  活跃区域 = 填充 + 实线边框
- 活跃区域标签 `FVG多·新/触 78.6k`（带区域中位价）；失效区域只留轮廓不标字
- 区域从确认 bar 画到失效 bar；未失效区域延伸到右边缘
- 只画面板可见价格区间内、且距当前价 ≤ `max_dist_atr` 的区域；标签最多 3 个/面板并做纵向防碰撞
- 顶部信息栏第二行追加最近**活跃**区域的距离摘要（区内显示"区内"）

## 6. 验证

```bash
python3 -m pytest tests/test_smc.py -q
```

覆盖：FVG/OB 检测、确认时点（无未来）、缺口/位移过滤、触碰/拒绝/穿透状态、
事件只报一次、全量 vs 截断数据检测等价、`analyze` 输出结构。

## 7. 局限

- **SMC 流派内部定义不统一**：OB 有"实体/整根/影线端"等多种取法；本实现默认整根
  `high-low`，用 `use_body` 切换。FVG 是否要求位移 bar 方向一致也可配。
- **没有 edge 主张**：预警只描述价格与区域的关系。是否可交易须另走研究协议
  （`research/PLAN.md` 发布门槛），不能把本监控的命中率当作策略收益。
- **区域会被后续结构覆盖**：`_dedupe` 对同 kind+side 高度重叠的区域保留更新者；
  历史区域仍可从 chart 查看，但不再报警。
- **OB 依赖 swing 定义**：`pivot_k=2` 是短周期结构；更大周期结构可用 4h/日线区域
  叠加，而非单独调大 `pivot_k`。
