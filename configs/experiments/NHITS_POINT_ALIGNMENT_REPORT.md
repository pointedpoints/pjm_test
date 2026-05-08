# NHITS Point-Aligned Config — Alignment Report

## 新文件
- `configs/experiments/pjm_current_full_compare_nhits_point.yaml`

## ✅ 与 TFT/TiDE fast_compare 对齐的部分

| 维度 | TFT/TiDE (fast_compare) | NHITS Point (新) | 对齐？ |
|------|------------------------|------------------|--------|
| processed_data_dir | `data/processed_tft_full_fast` | `data/processed_tft_full_fast` | ✅ 同一份数据 |
| future_exog | system_load, zonal_load | system_load, zonal_load | ✅ |
| price_lags | [24, 168] | [24, 168] | ✅ |
| load_lags | [24, 168] | [24, 168] | ✅ |
| cyclical | hour/dow/doy/month | 同上 | ✅ |
| holiday_country | US | US | ✅ |
| years_test | 2 | 2 | ✅ |
| validation_days | 182 | 182 | ✅ |
| rolling_window_days | 728 | 728 | ✅ |
| retrain_weekday | 0 (MON) | 0 (MON) | ✅ |
| target_transform | asinh_q95 | asinh_q95 | ✅ |
| exog_scaler | zscore | zscore | ✅ |
| scaler_type | identity (TFT: robust) | identity | ✅ |
| loss | MAE (point forecast) | MAE | ✅ |
| early_stop_patience | 5 | 5 | ✅ |
| val_check_steps | 100 | 100 | ✅ |
| validation_size | 168 | 168 | ✅ |
| primary_metric | mae | mae | ✅ |
| auxiliary_metrics | rmse, smape | rmse, smape, hourly_mae, dm | ✅ (多加了2个，不影响) |
| include_high_volatility | false | false | ✅ |
| weather / derived | 无 | 无 | ✅ |

## ⚠️ 仍有差异的部分

| 维度 | TFT/TiDE | NHITS Point | 原因 |
|------|----------|-------------|------|
| input_size | 168 | 168 | ✅ 对齐 |
| batch_size | 256 (TFT: 128) | 256 | 接近TiDE；NHITS无128batch训练验证故取256 |
| max_steps | 500 | 500 | ✅ 对齐 |
| learning_rate | 0.001 | 0.001 | ✅ 对齐 |
| windows_batch_size | 1024 (TFT: 512) | 1024 | 对齐TiDE |
| 网络结构 (stack_types/mlp_units) | N/A (TFT/TiDE各有自己架构) | 3层stack, 512x512每层 | 保留NHITS原有结构；无法"对齐" |
| ensemble_members | 无ensemble (TFT/TiDE单模型) | 2成员 (seed 0, 11) | 保留了NHITS小而稳的集成；保持原NHITS习惯 |
| tune_n_trials | 1 | 1 | ✅ 对齐 |
| tuning search_space | input_size [168] | input_size [168] | ✅ 对齐 |
| 无 tuning 其他维度 | — | 保留dropout/learning_rate等search_space? | config只放input_size [168] 简化 |

## 🔑 与原版 NHITS full_compare 的关键区别

| 维度 | NHITS 原版 (quantile) | NHITS Point (新) |
|------|----------------------|------------------|
| 特征集 | 8个 weather + derived features | 只有 system_load + zonal_load (同TFT) |
| price_lags | [24] | [24, 168] |
| 其他 lags | source_lags [24] (zonal_load) | load_lags [24, 168] (同TFT) |
| loss | huber_mqloss (13-quantile) | MAE (point) |
| years_test | 1 | 2 |
| batch_size | 16 | 256 |
| max_steps | 600 | 500 |
| learning_rate | 0.0005 | 0.001 |
| early_stop | patience 10, check 50 | patience 5, check 100 |
| primary_metric | pinball | mae |
| ensemble | 2 members | 2 members |
| tuning | 5 trials, 4 dims | 1 trial, 1dim (input_size) |
| report quantile_postproc | enabled (CQR) | removed |
| report scenario_eval | enabled (student_t) | removed |

## 📋 需要跑的命令

### 1. 准备数据（先确保 processed_tft_full_fast 就绪）
```bash
cd /mnt/d/pjm_remaster
python scripts/prepare_data.py --config configs/experiments/pjm_current_full_compare_nhits_point.yaml
```

### 2. 跑 NHITS point 实验
```bash
# 先 tune（1 trial，快速验证）
python scripts/tune_nhits.py --config configs/experiments/pjm_current_full_compare_nhits_point.yaml

# 再 rolling backtest
python scripts/backtest_all_models.py --config configs/experiments/pjm_current_full_compare_nhits_point.yaml --split test

# 评估
python scripts/evaluate_and_plot.py --config configs/experiments/pjm_current_full_compare_nhits_point.yaml --split test
```

### 3. 后续对比（与已有 TFT/TiDE 结果）
```bash
# 已有的 TFT/TiDE 结果在 artifacts_tide_tft_fast_compare/
# 新 NHITS point 结果在 artifacts_experiments/full_compare_nhits_point/
# 需要修改 evaluate_and_plot 或手动对比两个 artifact 目录的 metrics CSV
```

## ⚡ 对齐风险

1. **processed_tft_full_fast 数据目录为空**：必须先 prepare_data 生成数据。如果 TFT/TiDE 的 processed_data pipeline 和 NHITS 期望的 panel 格式有差异，可能会报错。需要先用 `--split test --smoke` 验证。

2. **input_size=168 对 NHITS 可能太小**：NHITS 原版用 336，而 TFT/TiDE fast_compare 用 168。NHITS 的池化下采样架构依赖 `n_pool_kernel_size [2, 2, 1]` + `n_freq_downsample [4, 2, 1]`，168 输入对 24 步预测是够的（池化后还有信息），但要注意如果 n_freq_downsample 乘积超过 input_size 会有数值问题。验证一下实际训练不报错。

3. **无 tune 状态下的超参**：当前 config 硬编码的超参（batch_size=256, lr=0.001, dropout=0.1, mlp_units=512x512）是参考 TiDE 风格设置的，没有经过 NHITS 的 tune。预期性能可能不如 tune 过的原版 NHITS——但这正是对比的意义：对齐口径后 fair comparison。

4. **NHITS 本身没有"天气特征"**：对齐后 NHITS 不再使用 weather features，与 TFT/TiDE 在 feature set 上公平对比。但这也意味着 NHITS 失去了它在高维特征上的优势（池化下采样对多特征天生友好），这个差异在分析结果时要指出。
