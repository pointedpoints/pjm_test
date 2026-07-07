# EU ETS 5-Day Quantile Forecasting Academic Rigor Checklist

这份清单不追求工业化流程完整性，只用于保证论文实验结论严谨、可解释、不过度包装。

## 1. 任务表述

- 明确预测起点是 `day t after close`，不是盘中实时预测。
- 明确目标是 `t+1` 到 `t+5` 的交易日价格路径。
- 明确 `q50` 是点预测，`q10-q90` 是不确定性区间，两类结果不能混讲。
- 明确主目标是 EUA secondary / closest-December futures EOD proxy，auction price 是官方事件特征或对照，不是同一个连续交易目标。

## 2. 数据与可复现性

- 报告 target 数据来源、下载方式、日期范围、split 范围和样本数。
- 报告 EEX auction 数据如何从 event-level 聚合到 daily-level。
- 报告 Stooq `CK.F` 是连续期货代理，不是交易所官方结算价；论文中应称为 proxy。
- 不把付费、非公开、无法复现的数据混入主实验。

## 3. 泄漏控制

- h2-h5 的训练样本必须满足 `j + h <= i`。
- scaler、feature selection、calibration、decomposition 只能用 train/validation 的过去信息。
- 禁止全样本 CEEMDAN/VMD/wavelet 后再切 validation/test。
- 未来 auction calendar 可以用；未来 auction price、cover ratio、bid amount 不可用。
- 同日 OHLCV 只能用于 `t+1..t+5`，不能用于同日预测。

## 4. Baseline 公平性

- 必须报告 path persistence：所有 horizon 都预测 `y_t`。
- 必须报告 rolling empirical quantile，作为最简单概率预测 baseline。
- 若加入 ARIMA/ARIMAX/GARCH/LASSO/Ridge，需要说明它们的目标空间是 level、direct_delta 还是 log_return。
- Tree、statistical、neural 的训练窗口、split 和 horizon-safe 规则必须一致。

## 5. 指标解释

- q50 MAE/RMSE/SMAPE 只用于点预测。
- mean pinball loss 用于整体分位数质量，不等于 MAE。
- coverage 必须和 interval width、Winkler score 一起看，不能只说覆盖率高。
- `quantile_crossing_rate` 必须报告；若 crossing 高，区间解释需要谨慎或做后处理。
- overall h1-h5 是等权聚合；必须同时报告 h1、h2、h3、h4、h5。

## 6. 结论门槛

- 如果 test q50 MAE 没有打过 persistence，不能写“点预测更准确”。
- 如果 pinball/coverage 好但 q50 MAE 差，只能写“不确定性预测有改进”。
- 如果 validation 好、test 坏，应写成 overfitting 或 regime shift，不应继续调 test。
- 如果只有某个 horizon 或 regime 改善，应写成 horizon/regime-specific finding。
- 如果所有复杂模型都打不过 persistence，可以写成负结果；负结果比错误包装更可靠。

## 7. 图表必须支持的判断

- `q50` trajectory vs actual vs persistence。
- h1-h5 MAE skill heatmap。
- pinball loss by model family。
- coverage-width tradeoff。
- quantile crossing by model。
- 2025-12 到 2026-01 trend-gap zoom。
- predicted move vs actual move。

## 8. 最小可接受实验包

一组可以写进论文的最小实验必须包含：

- 数据审计表。
- persistence / rolling empirical / LASSO or Ridge / ARIMA or ARIMAX / LightGBM quantile。
- q50 point metrics 和 probabilistic metrics 分表。
- h1-h5 分 horizon 结果。
- feature ablation：price/OHLCV、auction、electricity、combined。
- test 只汇报，不参与选择。

## 9. 不应声称的内容

- 不应声称 Stooq proxy 等价于 ICE/EEX official settlement。
- 不应声称 quantile interval 改善等价于点预测改善。
- 不应声称 decomposition 方法有效，除非它在 rolling-origin 内严格无泄漏。
- 不应声称 neural 一定更先进；若结果不优，只能作为结构对照。
- 不应隐藏 persistence baseline。
