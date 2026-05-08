# NHITS Point-Align to TFT/TiDE compare 口径 — 对齐说明

## 对齐项（与 tide_tft_fast_compare 完全一致）

| 项目 | 值 | 状态 |
|------|-----|------|
| processed_data_dir | data/processed_tft_full_fast | ✅ |
| years_test | 2 | ✅ |
| validation_days | 182 | ✅ |
| rolling_window_days | 728 | ✅ |
| retrain_weekday | 0 (MON) | ✅ |
| future_exog | system_load_forecast, zonal_load_forecast | ✅ |
| price_lags | 24, 168 | ✅ |
| load_lags | 24, 168 | ✅ |
| cyclical | hour, day_of_week, day_of_year, month | ✅ |
| holiday_country | US | ✅ |
| target_transform | asinh_q95 | ✅ |
| exog_scaler | zscore | ✅ |
| max_steps | 500（与 tide 一致，tft 200） | ✅ |
| batch_size | 256（与 tide 一致） | ✅ |
| learning_rate | 0.001 | ✅ |
| early_stop_patience_steps | 5 | ✅ |
| val_check_steps | 100 | ✅ |
| validation_size | 168 | ✅ |
| windows_batch_size | 1024 | ✅ |
| scaler_type | identity | ✅ |

## 自然差异（不可对齐项，由 NHITS 架构决定）

| 项目 | NHITS (point) | 说明 |
|------|--------------|------|
| model 结构 | 3-stack, identity, 3 MLP layers | NHITS 自己的 hierarchical interpolation |
| mlp_units | [512,512] x3 vs tide 的 hidden_size=256 | 完全架构差异，没法也不该对齐 |
| dropout_prob_theta | 0.05 (NHITS 特有) | TFT/TiDE 没有这个参数 |
| n_blocks / n_pool_kernel_size / n_freq_downsample | [1,1,1] / [2,2,1] / [4,2,1] | NHITS 特有结构参数 |
| loss | MAE | 与 quantile 口径对不齐，但这是 point 所需的 |

## ✅ 已从原 nhits_full_compare 中移除的内容

- **Weather 特征**（weather_temp_mean, weather_temp_spread 等 9 列）— 全部移除
- **derived_features**（degree_day, multiply, load_cooling_pressure）— 全部移除
- **spike_score** — 未使用
- **quantiles 13 个** — 改为 MAE point forecast
- **ensemble_members 2 个** — 改为单成员
- **loss=huber_mqloss** — 改为 MAE
- **tuning 相关** — n_trials=1, no ensemble in tuning

## ⚠️ 对齐风险

1. **processed_data_dir 复用**：使用了 tide_tft_fast_compare 的 `data/processed_tft_full_fast`。这个目录的数据是只含基础特征的 version。如果用户之前跑过并生成了包含 weather 特征的 processed data，需要确认这个目录确实只有 compare 口径的特征。否则重新 prepare_data。
2. **input_size=168**：与 tide 一致，但 nhits_full_compare 原版在 tuning 里搜 168~672。这里是硬设定为 168。
3. **mlp_units=[512,512]x3**：原版是 [768,768]x3，这里降到 512 更接近 tide 的 hidden_size=256（平衡参数量）。如有必要可以调回 768。
4. **单 seed + 无 ensemble**：匹配 compare 口径，但 NHITS 有随机性。如要更稳定可加 ensemble 但会偏离 compare。
5. **是否需要先 prepare_data**：如果 `data/processed_tft_full_fast` 不存在或 schema 不对，需要先跑 `prepare_data.py`。
