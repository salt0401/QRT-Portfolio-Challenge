# QRT Portfolio Challenge - 專案狀態

> 最後更新: 2026-02-20
> Challenge: #167 Asset Allocation Performance Forecasting
> 平台: https://challengedata.ens.fr/participants/challenges/167/

---

## 目前最佳成績

| 指標 | 數值 |
|------|------|
| **最佳公開分數** | **0.5159** |
| 最佳提交檔 | `submission_v2_cls_multi_seed.csv` |
| 最佳模型 | V2 LightGBM binary, 5 seeds 平均 |
| 排名第一分數 | 0.5241 |
| 與第一名差距 | 0.0082 (約 262 個預測) |
| Benchmark 分數 | 0.5079 |

---

## 資料夾結構

```
QRT Portfolio challenge/
├── CHALLENGE_INFO.md      # 挑戰詳細說明 (中文)
├── PROJECT_STATUS.md      # 本文件
├── data/                  # 原始資料
│   ├── X_train_9xQjqvZ.csv      (527,073 rows x 44 cols)
│   ├── X_test_1zTtEnD.csv       (31,870 rows x 43 cols)
│   ├── y_train_Ppwhaz8.csv      (527,073 rows, target: float)
│   ├── sample_submission_SpGVFuH.csv
│   └── benchmark_submission.ipynb
├── scripts/               # 程式碼
│   ├── run_eda.py                # EDA 統計分析
│   ├── 01_EDA.ipynb              # EDA notebook (未執行)
│   ├── 02_modeling.py            # V1 基礎模型
│   ├── 03_improved_model.py      # V2 改進模型 ★ 目前最佳
│   ├── 04_v3_model.py            # V3 跨截面特徵 (退步)
│   ├── 05_regime_analysis.py     # Regime 分析
│   ├── 06_extreme_regime.py      # V4 極端 regime (退步)
│   ├── 07_v5_tuning.py           # V5 超參數調整 + CV 比較
│   └── 07b_submit.py             # V5 提交檔產生器
├── figures/               # 分析圖表
│   ├── fig_daily_pos_ratio.png
│   ├── fig_allocation_pos_ratio.png
│   ├── fig_regime_prediction.png
│   └── fig_extreme_regime.png
└── submissions/           # 所有提交檔 (22 個)
```

---

## 資料集關鍵特性

| 特性 | 數值 |
|------|------|
| 訓練樣本數 | 527,073 |
| 測試樣本數 | 31,870 |
| 特徵數 | 44 (RET_1-20, SIGNED_VOLUME_1-20, TURNOVER, GROUP) |
| 訓練/測試日期重疊 | **0** (完全不重疊) |
| ALLOCATION 重疊 | 278/278 (100%) |
| GROUP | 4 個 (全部重疊) |
| 目標正比例 | 50.72% |
| SIGNED_VOLUME_1 缺失率 | 73.52% |
| 目標分布 | mean≈0, kurtosis=7.74 (厚尾) |
| 最強單一特徵 | RET_1 (corr=0.085 with target) |

---

## 模型演進歷史

### V1: 基礎模型 (`02_modeling.py`)
- **特徵**: RET 基礎統計, volume, turnover, group, ALLOCATION 歷史統計
- **模型**: LGBM binary, LGBM regression, Ridge, Logistic
- **CV**: LGBM cls 52.40%
- **公開分數**: LGBM cls **0.5128**, Ridge 0.5105, Ensemble 0.5098

### V2: 改進模型 (`03_improved_model.py`) ★ 目前最佳
- **新增特徵**: skew, kurtosis, max/min/range, sharpe, streak, vol_ret_agreement, alloc_sharpe, ret_normalized, cross-allocation market features
- **改進**: 多 seed 平均 (5 seeds), early stopping
- **CV**: 52.64%
- **公開分數**: multi-seed **0.5159** ★

### V3: 跨截面排名特徵 (`04_v3_model.py`) ❌ 退步
- **新增**: 跨截面 rank 特徵, 移除 mkt_n_allocs
- **公開分數**: 0.5121 (比 V2 差)
- **教訓**: 低 SNR 問題中，更多特徵 = 更多噪音

### V4: Regime 特徵 (`06_extreme_regime.py`) ❌ 退步
- **新增**: 25+ regime 相關特徵 (極端日偵測, 市場狀態)
- **CV**: 52.57% (比 V2 差)
- **公開分數**: 未獨立提交，全集成 0.5121
- **教訓**: 極端日信號太弱太少，無法穩定預測

### V5: 超參數調整 + 多模型比較 (`07_v5_tuning.py`) ❌ 未超越 V2
- **比較 6 種 LightGBM 配置**:
  - #1 dart: CV 52.74% ± 0.24%
  - #2 deep_reg: CV 52.71% ± 0.19%
  - #3 regression (MSE): CV 52.66% ± 0.36%
  - #4 v2_orig: CV 52.64% ± 0.25%
  - #5 per_group: CV 52.57% ± 0.13% (最穩定)
- **公開分數**: dart 0.5133, top_combo 0.5132 (都比 V2 差)
- **教訓**: CV 排名不等於公開分數排名; DART 可能輕微過擬合

---

## 所有提交分數記錄

| 版本 | 提交檔 | 公開分數 | 備註 |
|------|--------|---------|------|
| V1 | submission_lgbm_cls.csv | 0.5128 | |
| V1 | submission_ridge.csv | 0.5105 | |
| V1 | submission_ensemble.csv | 0.5098 | |
| **V2** | **submission_v2_cls_multi_seed.csv** | **0.5159** | **★ 最佳** |
| V3 | submission_v3_full_ens.csv | 0.5121 | |
| V5 | submission_v5_dart_only.csv | 0.5133 | |
| V5 | submission_v5_top_combo.csv | 0.5132 | |

未提交: V2 其他, V3 其他, V4 全部, V5 其他 5 個

---

## 關鍵發現

### 有效的策略
1. **ALLOCATION 歷史統計** (alloc_win_rate) — LightGBM 最重要的特徵
2. **多 seed 平均** — 穩定預測，從 0.5128 提升到 0.5159
3. **時間序列 CV** (25-day gap) — 比隨機 CV 更真實
4. **Binary classification > Regression** — 直接學分類比回歸轉換更好

### 無效的策略
1. **增加更多特徵** (V3, V4) — 噪音大於信號
2. **Regime 預測** — 日正比例自相關接近 0，無法預測
3. **不同 LightGBM 配置** (V5) — CV 改善沒有轉化為公開分數改善
4. **DART boosting** — CV 虛高，公開分數更差

### 已知問題
- **預測過度樂觀**: 所有模型 pos_rate 56-60%, 實際 ~50.7%
- **CV-Public gap**: CV 52.6% vs Public 51.6%, 差 ~1%
- **SIGNED_VOLUME_1** 73% 缺失，幾乎無法使用

---

## 待嘗試方向

1. **閾值調整** — 將切分閾值從 0.5 上調，糾正預測正比例偏差
2. **特徵篩選** — 只保留 top-N 重要特徵，減少噪音
3. **Stacking** — 用 out-of-fold 預測建構二階模型
