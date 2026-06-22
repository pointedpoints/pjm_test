# EU ETS EUA 碳价基础模型报告

## 研究任务

本实验预测 `EUA secondary-market EOD price proxy / closest-December EUA futures EOD proxy`。中文表述为：EUA 二级市场日终价格代理，近似最近 12 月交割合约的日终价格代理。它不是官方现货 spot price，因此论文中不要直接写成 spot。

预测设定：

- `forecast origin`：预测起点，设为 day `t` 收盘后。
- `horizon`：预测步长，固定为 `h=5`，即预测 `t+1` 到 `t+5` 五个 secondary trading days。
- `rolling backtest`：滚动回测，每个预测日只用该日之前的训练样本训练模型。
- `ablation`：消融实验，逐步加入 auction 特征，判断外生变量是否带来增益。

## 数据预处理

预处理从两个本地 CSV 重建模型数据，不把已生成的 model-ready 表当作事实来源：

- `secondary target`：主目标价格序列，字段为 `ds` 和 `y`。
- `EEX auction daily`：官方 auction 日频聚合数据，提供 auction 外生变量。

输出：

- `feature panel`：审计用全量特征面板，允许边界处存在缺失。
- `supervised h5 model-ready`：传统基础模型使用的监督学习表。
- `neuralforecast model-ready`：后续 NHITS/NBEATSx 使用的长表。
- `manifest`：记录来源、行数、切分、特征组和泄漏约束。

数据预处理阶段不做全局归一化或标准化。原因是全局 scaling 容易把 test 分布泄漏到 train，同时原始单位更方便论文解释和审计。

## 特征分组

`price_history`：价格历史特征。

- `y_lag1`, `y_lag5`, `y_lag10`：滞后价格。
- `y_return_1d_lag1`, `y_return_5d_lag1`：滞后收益率。
- `y_roll5/10/20_mean_lag1`：滞后滚动均值。
- `y_roll5/10/20_std_lag1`：滞后滚动波动率。

`hist_exog`：历史外生变量，预测起点已经知道。

- `auction_today`：当天是否有 auction。
- `auction_events`：当天 auction 场次数。
- `auction_price_vwap_today`：当天 auction 成交价 VWAP。
- `auction_volume_today_tco2`：当天 auction 成交量。
- `auction_cover_ratio_today`：当天 bid cover ratio。
- `last_auction_*`：最近一次 auction 的价格、成交量和 cover ratio。
- `days_since_last_auction_*`：距离最近一次 auction 的时间间隔。
- `auction_*_roll5_*`：过去 5 个交易日的 auction 状态。

`futr_exog`：未来已知外生变量。

- `dayofweek_sin/cos`, `month_sin/cos`：日历周期编码。
- `is_month_start`, `is_month_end`：月初/月末。
- `futr_auction_h1...h5`：未来第 1 到第 5 个预测日是否有 auction。
- `futr_auction_volume_h1...h5_tco2`：未来 auction volume schedule proxy。
- `futr_auction_count_next5`：未来 5 日 auction 次数。
- `futr_auction_volume_next5_tco2`：未来 5 日 auction 排期量。
- `has_next_auction_within5`：未来 5 日内是否有 auction。
- `days_to_next_auction_trading_within5`：未来 5 日内下一次 auction 的交易日距离。

禁止进入 `futr_exog` 的变量：

- future auction price
- future cover ratio
- future bid amount
- future number of bids

中文解释：这些是未来 auction 实现后才知道的结果，预测时不可见，使用会造成 leakage，也就是数据泄漏。

## 基础模型

`random_walk`：随机游走。

用 day `t` 的价格预测未来 `h1...h5`。这是金融时间序列中最基本、最重要的对照。

`moving_average_5`：5 日移动均值。

用滞后的过去 5 日均值预测未来价格，检验短期平滑是否优于随机游走。

`moving_average_20`：20 日移动均值。

用滞后的过去约一个月均值预测未来价格，检验中期趋势平滑。

`ridge_price_only`：岭回归价格历史模型。

使用价格历史和日历特征。`Ridge` 是带 L2 正则的线性回归，适合共线性较强的特征。

`ridge_price_auction_realized`：岭回归 + 已实现 auction 状态。

在 price-only 基础上加入 day `t` EOD 已知的 auction 信息。

`ridge_price_auction_schedule`：岭回归 + 已知 auction 排期。

进一步加入未来 5 日内已知的 auction schedule / volume proxy。

`xgboost_price_only`：XGBoost 价格历史模型。

使用 XGBoost 作为主 tree baseline。中文解释：梯度提升树模型，能够拟合非线性关系，不需要特征标准化。

`xgboost_price_auction`：XGBoost + auction 外生变量。

使用价格历史、已实现 auction 状态和未来已知 auction 排期。

## 归一化策略

- model-ready CSV 保留原始单位，不做全局 normalization。
- Ridge 使用 `Pipeline(StandardScaler, Ridge)`。
- `StandardScaler` 中文解释：标准化，把训练窗口内的特征转为均值约 0、标准差约 1。
- scaler 只在当前 rolling train window 内 `fit`，再对当前预测行 `transform`。
- XGBoost 不使用 scaler。
- `y_h1...y_h5` 暂不标准化，指标直接用 EUR/tCO2 解释。

## 评估协议

- validation 用于小范围选择参数。
- 参数选择指标为 `overall MAE`。
- 参数锁定后，在 test split 上滚动回测。
- test 回测时允许训练窗口包含 validation 年份，因为对 2025 之后的预测而言，2024 已经是历史数据。
- 每个 horizon 单独训练模型，不使用 recursive forecasting。

输出指标：

- `MAE`：平均绝对误差，主指标。
- `RMSE`：均方根误差，对大误差更敏感。
- `sMAPE`：对称平均百分比误差。
- `direction_accuracy`：方向准确率，比较预测涨跌方向与真实涨跌方向。
