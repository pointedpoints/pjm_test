# EU ETS 5-Day Path Quantile Forecasting Protocol

## 目标与任务定义

本实验线的主目标从单点 `h1` 价格预测，转为 **5-day path probabilistic forecasting**（5日路径概率预测）：

- **forecast origin（预测起点）**：交易日 `t` 收盘后，允许使用 `t` 当日已实现的 OHLCV、拍卖状态、电力和基本面特征。
- **forecast path（预测路径）**：直接预测 `y_{t+1}, y_{t+2}, y_{t+3}, y_{t+4}, y_{t+5}`，即未来 1 到 5 个交易日的 EUA 价格路径。
- **quantile forecast（分位数预测）**：至少输出 `q10/q50/q90`。其中 `q50` 是中位数点预测，`q10-q90` 是不确定性区间。
- **target（目标变量）**：主线使用 EUA secondary / closest-December futures EOD proxy（日终连续交易代理），当前数据为 Stooq `CK.F` 连续 EUA futures close。EEX auction price 保留为官方事件特征与稳健性对照，不作为主线连续价格目标。
- **main scientific claim（主论文主张）**：不是简单追求 `h1` 是否每次优于 `y_t`，而是在 horizon-safe rolling-origin 设置下，评估模型是否能同时改善 5日路径的点预测与不确定性刻画。

当前仓库状态已经支持这一协议的核心代码：

- `src/pjm_forecast/eu_ets_forecast_protocol.py`：统一 horizon-safe target 与 `level/direct_delta/log_return` 还原逻辑。
- `src/pjm_forecast/eu_ets_path_quantile.py`：统一 pinball loss、q50 MAE/RMSE/SMAPE、coverage、interval width、Winkler score。
- `scripts/experiments/run_eu_ets_path_quantile_baselines.py`：树模型分位数 baseline CLI。

旧的 `2026_06_27_probe30` h2-h5 结果不得引用为结论，因为旧链路存在多步 horizon 训练泄漏。后续只允许引用 horizon-safe 修正后的 run。

## 数据协议

### 当前主数据

当前 Stooq futures manifest 显示：

- raw source：`data/raw/eu_ets/stooq/ck_f_stooq_html_20190101_20260626_complete_normalized.csv`
- processed target：`data/processed/eu_ets/eua_futures_stooq_ck_f_daily_target_2019_2026.csv`
- supervised h5：`data/processed/eu_ets/eua_futures_stooq_ck_f_auction_supervised_h5_model_ready_2019_2026.csv`
- supervised date range：`2019-01-30` 到 `2026-06-18`
- supervised rows：`1894`
- split counts：train `1256`，validation `248`，test `383`，gap `7`

这些数字应由 preflight audit 每次重新读取并写入 run manifest，不应手写进最终实验结论。

### Feature availability policy（特征可用性规则）

按照 `day t after close` 协议：

- 允许：`t` 当日 OHLCV、`t` 及以前的 price lag / return / rolling volatility、同日已发生 auction 的价格/成交/cover ratio、电力日前价格或已经在 `t` 时点可观察的电力日度聚合。
- 允许：未来 5 日 auction calendar（拍卖日历、是否有拍卖、计划量），因为拍卖日程属于可提前知道的 calendar exogenous variable（已知未来外生变量）。
- 禁止：未来 auction clearing price、未来 cover ratio、未来 bid amount、未来成交量中的实际未知部分。
- 谨慎：volume/open interest 若来源是 day-end 数据，只能用于 `t+1..t+5`，不能用于同日 target。
- 禁止：任何用全样本拟合的 scaler、feature selection、decomposition、denoising、conformal calibration。

## Horizon-Safe Training Rule

多步预测最容易出错的地方是 h2-h5 的训练样本边界。对 origin index `i` 和 horizon `h`，训练样本 `j` 必须满足：

```text
j + h <= i
```

也就是说，训练集中每个样本的 target 必须已经在预测起点 `i` 之前实现。当前代码中的规则是：

```python
safe_train_end = origin_index - horizon + 1
train_frame = frame.iloc[:safe_train_end].tail(train_window_rows)
```

这个规则保留了 `h1` 的常规行为，也防止 `h2-h5` 把预测起点之后才知道的 target 混入训练。

## Target Modes

主线优先级如下：

1. **direct_delta（直接预测增量）**：目标是 `y_{t+h} - y_t`，每个 horizon 独立训练，预测后还原为 `origin_y + delta_pred`。这是主线，因为它避免 recursive daily-delta（递归逐日增量）在 h4/h5 累积误差。
2. **level（直接预测价格水平）**：目标是 `y_{t+h}`。作为对照，适合验证 tree/neural 是否只是在学习价格水平惯性。
3. **log_return（对数收益率）**：目标是 `log(y_{t+h}/y_t)`。适合作为稳健性对照，尤其在价格水平变化较大时。

如果模型预测的是逐日 `t+1` 增量并递归滚到 `t+5`，必须单独标记为 recursive path，不得混入 direct-horizon 结果。

## Evaluation Protocol

### Rolling-Origin Evaluation（滚动预测起点评估）

采用 rolling-origin / time-series cross-validation（滚动起点评估），每个 validation/test origin 都重新用过去样本训练或更新模型，然后预测固定 horizon path。这个设置与 Hyndman 的 time-series cross-validation 说明一致：预测起点随时间向前滚动，误差在多个 test sets 上平均。

我们的实际聚合单位是 forecast grid：

```text
(split, origin_ds, target_ds, horizon)
```

overall 指标默认对 h1-h5 等权平均；同时必须报告 horizon-level 指标，不能只看 overall。

### Point Metrics（点预测指标）

只对 `q50` 计算：

- MAE：平均绝对误差，主点预测指标。
- RMSE：均方根误差，对大错更敏感。
- SMAPE：相对比例误差，用于辅助比较不同价格水平期。
- skill vs persistence：`1 - model_mae / persistence_mae`。大于 0 才代表打过 `y_pred=y_t` 的路径持平基线。

如果 q50 在 test 上不能打过 persistence，需要如实写成负结果，不能用 quantile 指标掩盖点预测失败。

### Probabilistic Metrics（概率预测指标）

对所有 quantiles 计算：

- mean pinball loss：分位数预测的主 scoring rule（评分规则）。
- coverage：`q10-q90` 区间覆盖率。名义覆盖率是 80%。
- mean interval width：平均区间宽度，越窄越 sharp（锐利），但不能牺牲覆盖率。
- Winkler score：同时惩罚区间过宽和未覆盖。
- quantile crossing rate：若 `q10 > q50` 或 `q50 > q90`，说明分位数不单调，需要后处理或模型约束。

文献依据上，probabilistic forecast 应使用 proper scoring rules（适当评分规则），M5 Uncertainty competition 也采用多分位数预测来评估不确定性，而不是只看点预测误差。

## Baseline Ladder

实验必须按从弱到强的 baseline ladder（基线阶梯）推进：

### Tier 0: Naive Baselines

- **path persistence**：所有 horizon 都预测 `y_t`。这是最重要的 floor（下限基线）。
- **rolling empirical quantile**：只用过去窗口内的 direct_delta/log_return 分布生成 q10/q50/q90。
- **rolling mean / median delta**：作为 q50 的简单变体，可选。

### Tier 1: Statistical Baselines

- **ARIMA**：只基于价格历史的经典时间序列模型。
- **ARIMAX**：ARIMA + 少量外生变量，比如 lagged power spread、auction schedule、volatility。
- **GARCH / EGARCH**：更适合波动率和 interval baseline，不一定适合 q50。
- **LASSO / Ridge / Elastic Net**：线性可解释 baseline，尤其适合验证特征是否真的有边际贡献。

### Tier 2: Tree Quantile Models

- **LightGBM quantile**：当前主 baseline，训练成本低，适合 tabular exogenous features。
- **XGBoost quantile**：若本地版本稳定支持 quantile objective，可作为对照。
- 特征组必须做 ablation（消融）：price/OHLCV、auction、electricity、fundamentals、combined。

### Tier 3: Neural Quantile Models

- **NHITS / NBEATSx quantile**：作为 neural path model（神经网络路径模型）验证。
- 仅当 tree + statistical 已经形成可靠基线后再扩大训练。
- 对小样本日频金融序列，neural 不应默认优于 tree/statistical；它的论文价值应来自多尺度结构、path/quantile joint output、或与电力特征的结构化融合。

### Tier 4: Calibration and Ensemble

- **conformal calibration / CQR（保序/分位数校准）**：只用 validation residual 校准 q10/q90，不得用 test。
- **family-balanced ensemble（家族均衡集成）**：tree/statistical/neural/persistence 按家族控制权重，防止同类模型数量多而支配 ensemble。
- **quantile stacking（分位数堆叠）**：仅在 validation 样本足够、且 crossing/coverage 明确改善时进入主线。

## Decomposition / Denoising Policy

碳价文献中常见 CEEMDAN、VMD、ICEEMDAN、wavelet 等 decomposition/denoising（分解/降噪）方法，也常与 LSTM、ELM、GARCH、tree/deep learning 集成。它们可以借鉴，但不能直接全样本预处理。

合格做法：

- decomposition 必须在每个 rolling origin 的训练窗口内拟合。
- 如果需要对未来 horizon 生成分解特征，必须说明该特征在 `t` 时点是否可计算。
- 可以先用 rolling volatility、rolling return、rolling high-low range、wavelet-like rolling features 作为轻量替代。
- decomposition branch 应单开实验线，不进入第一轮主结论。

不合格做法：

- 对 `2019-2026` 全样本一次性 CEEMDAN/VMD，然后把分量喂给 validation/test。
- 用 validation/test 信息选择 decomposition level、重构阈值或 denoising 参数。
- 只报告复杂 hybrid model 优于弱 baseline，而不报告 persistence、ARIMA/LASSO、tree quantile。

## Model Selection Rule

模型选择只看 validation：

1. 首要指标：validation mean pinball loss。
2. 硬约束：validation q50 MAE skill vs persistence 不应明显为负。
3. Tie-breaker：coverage 更接近 80%，Winkler 更低，interval width 更合理。
4. 稳健性：horizon-level 不应只靠 h5 或某一个异常区间拉动。
5. test 只用于最终汇报，不允许用于筛选特征、窗口、模型、校准参数。

推荐 acceptance bar：

- 若 test q50 skill > 0 且 pinball/coverage 也改善：可以主张 point + uncertainty improvement。
- 若 test q50 skill <= 0 但 pinball/coverage 改善：只能主张 uncertainty forecasting 有价值，不能主张点预测更准。
- 若 validation 好、test 坏：标记 overfit，进入诊断，不扩大模型。
- 若所有复杂模型都打不过 persistence：论文可以写成 carbon path forecasting 的 hard-to-beat naive result，同时展示不确定性建模与特征诊断，但不要硬包装误差降低。

## Diagnostics

每次正式 run 必须输出：

- horizon metrics：h1-h5 的 MAE/RMSE/SMAPE、pinball、coverage、width、Winkler。
- regime metrics：low/mid/high absolute move，up/down/flat direction，high volatility period。
- trend-gap diagnostics：重点检查类似 `2025-12` 到 `2026-01` 的持续趋势偏离期。
- lag-copy diagnostics：比较 `y_pred` 与 `origin_y`、`y_{t-1}`、`y_{t+h-1}` 的距离，证明模型不是机械后移曲线。
- residual autocorrelation：检查误差是否有系统滞后。
- feature ablation：price/OHLCV、auction、电力、fundamental、combined。
- quantile diagnostics：crossing rate、coverage by horizon、coverage by regime。

## Preflight Audit Before Full Matrix

在正式数小时训练前，应先新增一个轻量 preflight script，输出 `preflight_report.md/json`：

- dataset source、date range、row counts、split counts。
- 每个 horizon 的有效 origin 数和 target 缺失数。
- 对每个 `(origin, horizon)` 验证 `j+h<=i` 的训练边界。
- 检查 feature availability：是否存在未来价格、未来成交、全样本 scaler/selector。
- 检查 q50 MAE 与 pinball loss 是否分开计算。
- 检查 persistence baseline 是否与每个模型使用同一 forecast grid。
- 列出 merge-induced sample loss（因为接入电力/auction/fundamental 后减少了多少行）。

## Recommended Execution Stages

### Stage A: Protocol Lock

- 保存本文档。
- 新增 preflight audit script 和测试。
- 不启动大训练。

### Stage B: Safe Baseline Refresh

- 全量 rerun path persistence 和 rolling empirical quantile。
- 跑 LASSO/Ridge/ARIMA/ARIMAX/GARCH 的 h1-h5 direct-horizon 对照。
- 跑 LightGBM/XGBoost quantile 的小矩阵。

### Stage C: Feature and Window Selection

- feature sets：price/OHLCV、auction、electricity、fundamentals、combined。
- train window：120、240、400、600。
- target modes：direct_delta 主线，level/log_return 对照。
- selection：validation pinball + q50 skill 约束。

### Stage D: Neural Path Quantile

- NHITS/NBEATSx 只跑 validation 选出的少量 feature/window。
- 如果 neural q50/pinball 都不优于 tree/statistical，则 neural 作为结构对照，不进最终 ensemble 主线。
- 如果 neural 在某个 horizon/regime 有稳定优势，可作为 specialist（专家模型）进入 horizon-specific ensemble。

### Stage E: Calibration and Final Report

- 在 validation 上做 conformal/CQR 校准。
- test 输出最终 summary tables 和 plots。
- 若 coverage 改善以更宽 interval 为代价，必须在 Winkler score 和 width 中如实体现。

## Reporting Tables

最终论文或实验报告至少包含：

- `dataset_audit_table.csv`
- `point_skill_table.csv`
- `quantile_score_table.csv`
- `coverage_width_table.csv`
- `horizon_diagnostics.csv`
- `regime_diagnostics.csv`
- `feature_ablation_table.csv`
- `lag_copy_diagnostics.csv`
- `calibration_diagnostics.csv`

主图建议：

- h1-h5 q50 trajectory vs actual vs persistence。
- horizon-level MAE skill heatmap。
- pinball loss by model family。
- coverage-width tradeoff plot。
- 2025-12 到 2026-01 trend-gap zoom plot。
- predicted move vs actual move scatter。

## Immediate Code Optimization Targets

下一步最应该做的是流程优化，而不是扩大模型：

1. 新增 `scripts/experiments/audit_eu_ets_path_quantile_protocol.py`。
2. 新增 `src/pjm_forecast/eu_ets_quantile_summary.py`，统一汇总 selected runs。
3. 给 `quantile_metric_rows()` 增加 quantile crossing rate。
4. 给 path quantile CLI 输出 `preflight_report.json` 和 `dataset_audit_table.csv`。
5. 给 tests 增加 persistence grid alignment、feature availability、crossing rate、merge sample loss 覆盖。
6. 将 old leaky artifact 在 summary 中标记为 invalid，不用于报告。

## Methodology References

- Hyndman and Athanasopoulos, Forecasting: Principles and Practice, time series cross-validation / rolling forecasting origin: https://otexts.com/fpp3/tscv.html
- Rob Hyndman, Cross-validation for time series, including multi-step errors: https://robjhyndman.com/hyndsight/tscv/
- Gneiting and Raftery (2007), Strictly Proper Scoring Rules, Prediction, and Estimation: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
- M5 Uncertainty Competition paper, multi-quantile probabilistic forecasting: https://www.sciencedirect.com/science/article/pii/S0169207021001722
- Romano, Patterson, and Candes (2019), Conformalized Quantile Regression: https://papers.neurips.cc/paper/8613-conformalized-quantile-regression
- Carbon price forecasting examples using decomposition, multi-source information, and quantile/deep learning should be treated as method candidates, not leakage-safe protocol by default:
  - https://pmc.ncbi.nlm.nih.gov/articles/PMC12140658/
  - https://www.sciencedirect.com/science/article/abs/pii/S0952197622002792
  - https://www.sciencedirect.com/science/article/abs/pii/S0959652623036661
  - https://arxiv.org/pdf/2305.03224
