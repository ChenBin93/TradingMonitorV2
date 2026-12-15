# AGENTS.md

## 这是什么
TradingMonitor V2 — OKX 永续合约实时监控 + 量化研究 + 纸面/模拟盘交易。Python 3.10。
三个相对独立的子系统：根目录监控（`main.py`）、`research/` 研究、`live_trader/` 交易执行。
无 CI / lint / typecheck；根目录 `.py` 是平铺模块，但 `research/` 与 `live_trader/` 是包（有 `__init__.py`）。
根目录 `tsconfig.json` + `dist/` 是误留的 TS 残留（仓库无 `.ts` 源文件），不要当成构建系统。

## 入口与命令
监控（端口 8080）：
- 首次：`cp secrets.yaml.example secrets.yaml`（填密钥）→ `python3 main.py`
- 重启 1H 监控：`bash start.sh`（日志 `logs/main.log`，8080，启动输出 `/tmp/v2.log`）
- 重启 15M 日内：`bash start_15m.sh`（日志 `logs/main_15m.log`，8081，`/tmp/v2_15m.log`）
- 健康检查：`curl localhost:8080/health`
- 重建自选列表并重启：`bash update_watchlist.sh`
- 注意：`start.sh` / `start_15m.sh` 只杀各自的监控 profile（匹配 `python3 main.py`，不匹配 `live_trader/main.py`），互不影响；两者不可用同一 profile 同时跑。

live_trader（`--mode paper` 默认；`okx` 模式会真实下单）：
- 单策略：`python3 live_trader/main.py --mode paper --feed replay --start 2026-07-01`
- BB60：`python3 live_trader/main_bb60.py --mode okx`
- BBML：`python3 live_trader/main_bbml.py --mode paper --feed replay`
- 多策略：`python3 live_trader/unified.py --mode paper --feed replay --start 2026-07-01`（压测用 `--config live_trader/config_stress.yaml`）
- 状态端口：8090 单策略 / 8095 bbml / 8096 bb60 / 8097 unified / 8098 stress；`/status`、`/healthz`
- `replay` 读 `data/backtest.db`；`okx` 走 ccxt，demo 需 config 里 `okx.sandbox: true` 与 secrets 文件。
- **secrets 默认路径不一致**：`main.py` → `live_trader/secrets.yaml`；`main_bb60.py` / `main_bbml.py` / `unified.py` → `live_trader/secrets_bbml.yaml`（均 gitignored；paper 模式无需 secrets 文件）。

测试（没有统一测试框架约定，命令即验证）：
- 研究引擎：`python3 -m pytest research/tests -q`（132 tests；依赖 `data/backtest.db` 的真实数据测试在缺库时 skip）
- 研究级脚本门禁：`python3 research/check_study.py research/studies/<script>.py`
- live_trader：`python3 -m pytest live_trader/tests/test_rules_signal.py -q`；其余是脚本：`python3 live_trader/tests/test_replay_e2e.py` / `python3 live_trader/tests/test_bb60_alignment.py` / `python3 live_trader/tests/test_bbml_signal_alignment.py`（后两者需 `data/backtest.db`，bbml 对拍还需本地 `bb_ml_reversion/`）
- 监控 SMC：`python3 -m pytest tests/test_smc.py -q`（FVG/OB 因果检测、状态、事件去重）
- 斐波回调：`python3 -m pytest tests/test_fib.py -q`（pivot/0.5-0.7 带/区域重合）
- 监控量分布：`python3 -m pytest tests/test_volume_profile.py -q`（HVN/LVN/POC/VAH-VAL、窗口因果、事件）
- 关键位模型：`python3 -m pytest tests/test_level_model.py -q`（swing/reaction/time、结构+OB 合并）
- 背景层：`python3 -m pytest tests/test_bias_model.py -q`（1H 结构趋势、区域状态、bias/decision）
- 区域选择：`python3 -m pytest tests/test_setup_model.py -q`（同向区域、主/备选、纯反应位规则）

## 监控系统（main.py）
- 每 5 分钟对齐已收盘 5m bar：`indicators.compute` → `relative_strength` → `signals` → `main.py _enrich_alert`（富化）→ `market_state.scene_of` → `chart.py` 出图 → 飞书。
- 实际主循环走 `do_scan`：`key_levels` 关键位 + `early_warning.compose`（L1/L2/L3）+ `market_structure` 道氏状态 → 文本/图表；`signals.py` 的 `SIGNALS` 当前不在主循环内。
- 双 profile（2026-12-15）：`--profile 1h`（默认，区域只用 1H；15M 仅用于 1H 区域内 OB/FVG 细化与执行，图 4H/1H/15M）与 `--profile 15m`（区域/目标/止损都用 15M，5M 做 15M 区域内细化，持仓预算 1–2h，订阅 5m/15m/1h/4h，图 1H/15M/5M）。两者共用 1H 结构 bias 与当日池；推送标题带 `[1H]`/`[15M]`，图目录 `/tmp/charts` / `/tmp/charts_15m`；池子重建用 `/tmp/tradingmonitor_screen.lock` 串行，双进程同时到 UTC 00:00 只跑一次。
- SMC 订单区域（FVG/OB）：`smc.py`（因果检测 + 触碰/拒绝/穿透状态）→ `do_scan` 追加预警 → `chart.py` 区域矩形。定义与配置见 `docs/SMC_MONITORING.md`，开关在 `config.yaml` 的 `smc` 段。描述性监控，不作方向/edge 结论。
- 斐波那契回调（`fib.py`）：**统一以 1H 段为基准**（pivot 右 k 根确认），算 0.382/0.5/0.618/0.7 与 0.5–0.7 回调带；只在 1H 行画钢蓝色带（价格 4 ATR 内），顶部状态栏显示 `斐回调N%`（带内加 `·带内`）。纯展示回调程度，不打区域标签、不进评分。开关 `config.yaml` 的 `fib` 段。
- 成交量分布（HVN/LVN/POC/VAH-VAL）：`volume_profile.py`（向量化，尾部 lookback，窗口因果）→ `do_scan` 追加行为预警 → `chart.py` 叠加；SMC 区域与 HVN/LVN 重叠时打 `叠HVN`/`LVN` 标签。见 `docs/VOLUME_PROFILE_MONITORING.md`，开关在 `config.yaml` 的 `volume_profile` 段。**不是逐笔订单流**。**2026-12-10 起默认关闭**（`enabled: false`）：量分布只作入场参考，不做持续监控；代码/测试保留可恢复。
- 图表布局（2026-12-11）：默认 `chart.style: ladder` — 一图三行（4H/1H/15M），每行左“价格大纲”+右 K 线，行内共用价格轴，共用一个顶部状态栏/底部事件栏；每行最多 3 条事件；不画成交量，放量 K 线用黄点标（≥2x）。`chart.style: classic` 回退旧四面板图。基础预警 `alerts.timeframes: ["1h","4h"]`、SMC `alert_timeframes: ["1h","4h"]`，日线只作背景不单独报警。
- 图表降噪（`chart_ladder.py`）：每行关键位按离现价距离裁剪（本周期 ≤3 个/3ATR，大周期上下文 ≤2 个/2.5ATR）；非 setup 区域只留 2 ATR 内最近 2 个；区域名写在色带内，不占左栏；15M 行只画 setup 主/备区域 + 本周期位，不叠加 1H/日线；远处 setup 区域不拉大纵轴（K 线至少占面板 50%），改在角落提示。
- 分类型关键位（`level_model.py`）：swing 结构位（确认 pivot）、reaction 反应位（≥2 触、间隔>4 根）、time 时间位（前日/前周 high/low）；swing 落在 OB ±0.2 ATR 内合并为 swing+OB；报警侧按同价/同向合并跨周期与结构+反应，图面再合并同价标签并限 5 条/面板。
- 背景层（`bias_model.py`）：默认顺 1H 结构趋势；进入 4H/1D 关键区域后暂停 1H 顺势，等 1H 明确反转（收盘破 swing ±0.2ATR + 下一根 hold + 新反向 pivot）；4H 为 range 时向 1D 要方向；1H 已与 HTF 同向则 `HTF_aligned`，逆 HTF 才等 `HTF_reversal_confirmed`；1D 区域优先；时间位不算 HTF 区域。输出 `item["background"]` 的 bias/bias_source/decision/zone。
- 区域选择（`setup_model.py`）：只选与 bias 同向、4 ATR 内、宽度 ≤3 ATR 的活跃区域；结构+OB/FVG > 结构+反应 > 纯 OB/FVG > 纯反应（2 触反应位只在没有结构/OB 时当主区域）；主区域先按距离，备选为同侧更外侧；时间位只做 confluence。输出 `item["setup"]` 的主/备选。
- 推送过滤（`config.yaml` 的 `alerts.setup_filter`，`setup_model.filter_warns`）：只推与 `bias` 同向、且落在 setup 主/备区域 ±0.6 ATR 内的预警；主/备都还是 `armed` 时不报；背景中性只留 L3/结构穿透；无方向的状态类预警（布林/量能）丢弃；价格首次进入主区域单独推一条“进入区域”（`_SETUP_STATE` 去重）。被过滤事件仍可在图上看到。
- 机会分与排序（`setup_model.score` / `main._select_pushes`）：方向 25%（bias 来源/decision/三周期同向）+ 区域质量 25%（结构+OB 最高）+ 就位 20%（inside/approaching）+ RR 20%（目标=同周期最近反向位/SMC，没有才向更大周期找；更大周期的更远目标记 `ext_target` 只展示；止损=区域远端 + 0.5×主周期 ATR（1H 区域用 ATR1H，15M 用 ATR15），`_attach_rr`）+ 时效 10%；A≥75 / B≥60 / C≥45 / D；`armed` 封顶 C，RR<1 封顶 B、RR<0.5 封顶 C。推送门槛：A 全推、B 仅 `inside`；多空各 ≤5 张图（`feishu_image.max_per_side`）；L3 穿透只作文本附注。目标耗时 `约N根≈h` 只作持仓计划参考，不参与评分/排序；`alerts.holding_budget_hours`（默认 4h）只用于显示 `超` 标记。
- 标的层质量（`relative_strength.py`，`item["rs"]`）：按资产类别分别比较（币 vs BTC、股 vs SPY、金属 vs XAU）；所有收益先按自身波动归一（`z = 收益/(σ·√h)`，避免高波动标的天然排前），再对基准算 1D/3D/7D/14D 加权超额（`mom_pct`）与残差动量（`resid_pct`），对同类等权篮子算上下捕获率差（`asym_pct`，抗跌性）；`div` 分 真强/跟涨/抗跌/双弱。方向对齐分 `dir_score`：多头 0.5×mom+0.5×asym，空头 0.35×(100−mom)+0.65×(100−asym)，`verdict` 分 有利/中性/不利。**只展示，暂不进评分**——需先用历史库验证同 pattern 下的分层胜率。
- 板块/资金流（`sectors.py` / `flow.py` / `data/sectors.json`）：仅保留给 c87 复跑。c87 结论：全样本横截面预测力≈0，仅高流动性有弱顺势/拥挤效应（多重校正后不成立）。**生产不接入**（不展示、不 veto、不进评分）。
- 每日候选池（`screener.py` + `config.yaml` 的 `universe`）：每天 UTC 00:00 后从 OKX USDT 永续按 24h 成交额取前 `scan_n`（默认 250），只留币——显式排除股票/金属/商品 + 无 USDT 现货且与 BTC 相关性 <0.6 的剔除；再剔除 24h 成交额 < `min_turnover`（默认 2M USDT）、5m 空心 bar 占比 > `max_5m_empty`（0.05）与 1H 覆盖率 < `min_bars_coverage`（0.98）的合约（OKX 给无成交分钟补平盘 bar，缺 bar 检查抓不到，要看空心占比）；拉 300 根 1H 算波动归一 RS，选多/空各 `long_n`/`short_n`（默认 20）写入 `data/universe.json`。监控标的 = 当日池子，换池后自动预填缓存、重订阅 WS、清理旧标的。池方向必须与 `bias` 一致才推；池外信号只记 `[shadow]`。
- 推送节奏：每 5 分钟扫描；只在状态变化（等待→接近 L1、接近→区内 L2）或区域内新事件时推；`armed` 等待区每小时一条摘要（`alerts.watch_digest_minutes`），不带图。
- 加信号：在 `signals.py` 写 `_check_*` 并在 `SIGNALS` 注册；富化标记集中在 `_enrich_alert`。
- `config.yaml` 管自选/指标参数/持仓监控（`position.enabled` 默认 false，需 OKX API key）。
- 美股代币仅美盘 UTC 13:30-21:00 推送，金属/币 24h；显示时间为北京时间。
- `README.md` 的信号清单已过时，以 `signals.py` + `docs/LIVE_SYSTEM.md` 的运行规格为准。`docs/LIVE_SYSTEM.md` 中的胜率/edge 数字来自 2026-08-12 前作废批次，不得引用。

## 研究与回测（重点）
- 权威文档 = `research/PLAN.md`。旧 A/B 系列 29 项因未来函数/口径违规于 2026-08-12 整体作废，在 `research/archive/`，**数字一律不得引用**。
- `docs/RESEARCH_C_SERIES_SUMMARY.md` 只是 2026-08-13 的阶段性快照（c12-c19/c2x）；之后的学习级研究延续到 c68，最新结论在 `research/notes/*.conclusion.md`，以 notes + PLAN 表格为准。
- **两档协议**（PLAN §学习级）：
  - **学习级**（c32 起，docstring 标 `[学习级]`）：按 PLAN **不跑 pytest、不跑 check_study**（脚本 docstring 明写）。仍须 docstring 预注册冻结、内置 GBM null/GATE、因果纪律、dev 先行、`.out` 数字引用；结论不得作交易依据。对这些脚本跑 `check_study` 会 FAIL，属预期，不要"修"成通过。
  - **研究级**：`pytest research/tests` → `check_study` → 发布门槛全绿；20 标的 × 分年，MIN_N=200。
- **未来函数是第一禁忌**：K 线时间戳 = bar 开盘；只用已收盘 bar；MTF 对齐走 `research/ctx.make_ctx`（内部 `iloc[warmup:]`）；结构检测必须在线聚类 + 冻结（全样本聚类 = 未来函数）；特征分位必须 `causal.rolling_percentile/rolling_rank`，禁止 `np.percentile/quantile` 作用于特征；禁止手动价格数组切片；禁止研究脚本互 import。
- **发布门槛**：任何"正期望/edge/有效/可交易"必须 真实 − GBM（≥30 固定种子）> 0 + 分年稳定 + n ≥ MIN_N（条件层再加 GATE≈50%、净效应、成本行；策略层加成本核算）。每个数字标 `(.out:L行号)`。
- 目录：脚本 `research/studies/`，结论 + `.out` 放 `research/notes/`（成对）；模板 `_TEMPLATE.py` / `_TEMPLATE.conclusion.md`。
- 数据：`data/backtest.db`（20 标的 × 5m/1h/4h × 2023-08~2026-08，约 690 万行 / 1GB，gitignored，但回测与回放必需）；`data/control.db` 传统市场对照（gitignored）。
- 纪律：改脚本 = 重跑 + 重写结论（`.out` 头 sha256 校验）；每研究一个 commit；禁止脏工作树运行；负结果同等归档。
- **`research/levels.py` 是 live 生产依赖，不得归档**（main.py 图表路径 → `key_levels.py` → `research.levels.cluster_levels`）。

## live_trader（纸面/模拟盘）
- `STRATEGY.md` 是顺趋势均值回归 v1.0 规格；`live_trader/config.yaml` 参数必须与 `research/backtest_bb_strategy.py` 一致，改参数 = 重跑回测 + 更新文档。
- 结构：`main.py`（单策略 Trader）/ `unified.py`（多策略×品种）/ `signal_base.py`（引擎注册表 + action 协议）/ `signals.py` / `rules_signal.py`（压测规则引擎）/ `risk.py` / `executor.py`（PaperBroker / OkxBroker）/ `state.py` / `recorder.py` / `data_feed.py`（ReplayFeed / OkxFeed）。
- 新策略：实现 `from_json` / `on_bar` / `snapshot`（可选 `add_bar` / `TWO_PHASE` / `reject_open`）并在 `signal_base` 注册，config 用 `engine` 名引用。**同 symbol 同一时刻只能挂一个策略**（OKX 单向持仓单槽）。
- 成交语义与回测一致：挂单价被前一根已收盘 bar 的 high/low 覆盖即成交；BB60/BBML 是两拍执行（信号 t 收盘 → t+1 open）。
- `bb60_long/`（规格 + frozen model）与 `bb_ml_reversion/`（第三方，gitignored）是只读参考；生产侧的 `live_trader/bb*_signal.py` 是自包含移植，**不要直接 import 策略包内部函数**。`bb_ml_reversion/V1` 的 15M 桶有轻微桶内未来（见 `research/notes/BBML_15M_BUCKET_EDGE_ISSUE_20260903.md`），live 侧按已收盘桶严格因果，不追求与其逐笔对齐。
- state 目录：`live_trader/state*`；交易记录在 `state_unified/trades.jsonl`（含 signal_px/fill_px/slip_bp/order_id/latency）。

## 注意
- `secrets.yaml` / `live_trader/secrets_*.yaml` 均为 gitignored；勿提交 `data/*.db`、`logs/*`。
- 无 lint/typecheck；验证 = 跑上述测试/回放脚本读输出。
- 提交前缀：`research:` / `live:` / `fix:` / `docs:`；每逻辑项一个 commit，只 stage 相关文件。
- 已作废、不得引用其研究数字：`docs/SESSION_SUMMARY.md`、`docs/MARKET_STATE_STRATEGY_MAP.md`，以及 `docs/LIVE_SYSTEM.md` 中的研究数字段落（运行规格仍有效）。
