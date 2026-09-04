# 规则策略压力测试 — 观察记录 (2026-09-04)

## 目的

用 4 个无 edge 规则策略在 OKX demo 上做执行链压测:
- candle_trend: 阳线多/阴线空 (always on 顺 K)
- candle_rev: 阳线空/阴线多 (always on 逆 K)
- ma_cross_510: 5MA/10MA 交叉
- ma_cross_1020: 10MA/20MA 交叉

目标: 校准"信号价 vs 实际成交价"误差 (滑点/延迟/order_id 对账),
压 unified 框架并发/仲裁/对账/重启恢复。

## 账户结构约束 (重要)

OKX demo 单账户单向持仓 → 同一 symbol 同一时刻只能一个仓位槽。
**一币种无法同时跑 4 套独立策略**。当前方案: 每币种挂 1 策略
(5 币 × 1 策略 = 5 单元), 信号↔成交一对一干净对账。
config: live_trader/config_stress.yaml (bb60/bbml 模型不入此压测)。

币种×策略分配:
| symbol | strategy | engine |
|---|---|---|
| BTC | 顺K | candle_trend |
| ETH | 逆K | candle_rev |
| SOL | MA5/10 | ma_cross_510 |
| DOGE | MA10/20 | ma_cross_1020 |
| AVAX | 顺K | candle_trend |

## 已修复的框架问题 (本轮)

1. **warmup 假信号**: warmup 原用 on_bar(触发交易), 导致引擎在未
   warmup 完整数据上出信号 → 假滑点 190bp。修: warmup_bar 只 add_bar。
2. **同 bar 幽灵平仓**: 风控拦截后引擎 pos 未回滚 → "无持仓收到平仓"。
   修: reject_open() (回滚 pos 保留段消费) 接入 bb60/bbml/rules 引擎。
3. **重启遗留仓**: broker 有仓但 recorder 无记录 → close 无对应 open。
   修: 启动对账导入 (entry 用 broker 实际价, 标 legacy)。
4. **仲裁**: 同 symbol 多引擎时每 bar 仅 winner 执行 (config 序=优先级),
   落选引擎 reject_open 让位。

## demo 观察 (进行中)

首轮成交 (06:35):
- DOGE ma10/20 开多: sig=0.09 fill=0.09 slip=0bp (报价粒度)
- SOL ma5/10 开空: sig=103.46 fill=103.47 slip=+0.97bp (真实市价滑点)
- 下单延迟 lat≈1787ms 是"市价单→查持仓拿均价"的轮询延迟, 非真实
  下单延迟 (okx 市价单返回 avg=0 时 sleep 1.5s 补查)

06:40 bar (warmup 后首根实时) → 空仓单元全部开仓:
- AVAX 顺K 开多: sig=7.45 fill=7.46 slip=+4.29bp ← 低价币报价粒度大头
- BTC 顺K 开多:  sig=80637.02 fill=80638.70 slip=+0.21bp
- ETH 逆K 开空:  sig=fill 2505.96 slip=0bp

06:50 → 首笔 flip:
- ETH 逆K 空→多: 平仓 net +4.1bp (开2505.96→平2504.93), 再开多
- flip 后 qty 重算 (0.0253→0.0266, 按最新权益)

仓位精度截断 (OKX 合约最小下单粒度 vs paper 理想仓位):
- BTC: qty 0.000285 → 实际 0.0002 (0.0001 步进)
- AVAX: 12.2448 → 12.2 (0.1 步进)
- DOGE: 1141.17 → 1140 (1 步进)
- 截断方向与金额需量化 (对账/回测需同样口径)

## 待观察

- 5 单元在 demo 上跑 24h 的成交样本量 / 滑点分布
- flip (平旧开新) 的成交价差 (两笔市价的成本)
- OKX demo 最小下单量 vs paper 理想仓位的截断偏差
- 每 5M bar 对齐下 5 单元的并发 tick 耗时
