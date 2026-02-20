"""
極端 Regime 分析與建模:
1. 從 cross-sectional 特徵偵測極端日
2. 極端日對後續幾天的影響
3. 整合到模型中
"""
import pandas as pd
import numpy as np
import lightgbm as lgbm
from sklearn.metrics import accuracy_score
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')

print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission_SpGVFuH.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)
ret_cols = [f'RET_{i}' for i in range(1, 21)]

# ============================================================
# Part 1: 從 RET 歷史窗口重建過去每天的 cross-sectional 狀態
# ============================================================
print('\n=== Part 1: 重建歷史日的市場狀態 ===')

# 對於每個 TS 日期，RET_1 是前一天的收益，RET_2 是前兩天...
# 所以我們可以對 RET_k 做 cross-sectional 統計，得到 "k 天前的市場狀態"

def compute_daily_cross_sectional(df, ret_cols):
    """計算每天每個 lag 的 cross-sectional 統計"""
    results = {}
    for lag in range(1, 21):
        col = f'RET_{lag}'
        ts_stats = df.groupby('TS')[col].agg(['mean', 'std', 'median',
                                               lambda x: (x > 0).mean()])
        ts_stats.columns = [f'mkt_mean_lag{lag}', f'mkt_std_lag{lag}',
                           f'mkt_median_lag{lag}', f'mkt_posrate_lag{lag}']
        results[lag] = ts_stats
    return results

mkt_stats = compute_daily_cross_sectional(train, ret_cols)

# 合併所有 lag 的市場統計
daily = train.groupby('TS').agg(
    true_pos_rate=('sign', 'mean'),
    n_allocs=('ALLOCATION', 'nunique'),
    mean_target=('target', 'mean'),
).sort_index()

for lag in range(1, 21):
    daily = daily.join(mkt_stats[lag])

daily = daily.reset_index()

# 極端日標記
daily['extreme_low'] = (daily['true_pos_rate'] < 0.35).astype(int)
daily['extreme_high'] = (daily['true_pos_rate'] > 0.65).astype(int)
daily['extreme_any'] = (daily['extreme_low'] | daily['extreme_high']).astype(int)
daily['regime'] = 0  # normal
daily.loc[daily['extreme_low'] == 1, 'regime'] = -1  # extreme low
daily.loc[daily['extreme_high'] == 1, 'regime'] = 1  # extreme high

print(f'極端低日: {daily["extreme_low"].sum()} ({daily["extreme_low"].mean()*100:.1f}%)')
print(f'極端高日: {daily["extreme_high"].sum()} ({daily["extreme_high"].mean()*100:.1f}%)')
print(f'正常日:   {(~daily["extreme_any"].astype(bool)).sum()}')

# ============================================================
# Part 2: 「前一天是否極端」vs 今天的正比例
# ============================================================
print('\n=== Part 2: 前幾天的市場狀態 vs 今天的正比例 ===')

# mkt_posrate_lag1 = 前一天所有配置中 RET_1>0 的比例
# 但注意: mkt_posrate_lag1 是 "RET_1 的正比例"，不是真正的 "前一天 target 正比例"
# 我們沒辦法直接知道前一天的 target 正比例，但 RET_1 的 cross-sectional 分布
# 就是前一天的實際收益分布

# 用多個 lag 的市場狀態特徵來預測今天是否極端
lag_features = []
for lag in range(1, 16):
    lag_features.extend([
        f'mkt_mean_lag{lag}', f'mkt_std_lag{lag}',
        f'mkt_posrate_lag{lag}'
    ])

# 也加入這些 lag 特徵的組合
for lag in range(1, 6):
    daily[f'mkt_mean_cumsum_{lag}'] = sum(daily[f'mkt_mean_lag{i}'] for i in range(1, lag+1))
    lag_features.append(f'mkt_mean_cumsum_{lag}')

# 波動率變化
daily['mkt_std_change'] = daily['mkt_std_lag1'] - daily['mkt_std_lag5']
daily['mkt_mean_change'] = daily['mkt_mean_lag1'] - daily['mkt_mean_lag5']
daily['mkt_posrate_change'] = daily['mkt_posrate_lag1'] - daily['mkt_posrate_lag5']
lag_features.extend(['mkt_std_change', 'mkt_mean_change', 'mkt_posrate_change'])

# 過去幾天是否有極端日 (用 mkt_posrate_lagN 判斷)
for lag in range(1, 11):
    daily[f'was_extreme_low_lag{lag}'] = (daily[f'mkt_posrate_lag{lag}'] < 0.35).astype(int)
    daily[f'was_extreme_high_lag{lag}'] = (daily[f'mkt_posrate_lag{lag}'] > 0.65).astype(int)
    lag_features.extend([f'was_extreme_low_lag{lag}', f'was_extreme_high_lag{lag}'])

# 連續極端天數
daily['extreme_streak_low'] = 0
daily['extreme_streak_high'] = 0
for lag in range(1, 6):
    daily['extreme_streak_low'] += daily[f'was_extreme_low_lag{lag}']
    daily['extreme_streak_high'] += daily[f'was_extreme_high_lag{lag}']
lag_features.extend(['extreme_streak_low', 'extreme_streak_high'])

print(f'市場狀態特徵數: {len(lag_features)}')

# ============================================================
# Part 3: 極端日後的回歸分析
# ============================================================
print('\n=== Part 3: 極端日之後的行為 ===')

# 看極端日之後 1-5 天的正比例
# 注意: 我們用 mkt_posrate_lag1 來判斷前一天是否極端

for extreme_type, threshold, direction in [
    ('極端低', 0.35, 'low'),
    ('極端高', 0.65, 'high')
]:
    print(f'\n--- {extreme_type} (lag-1 pos_rate {"<" if direction=="low" else ">"} {threshold}) ---')

    if direction == 'low':
        mask_lag1 = daily['mkt_posrate_lag1'] < threshold
    else:
        mask_lag1 = daily['mkt_posrate_lag1'] > threshold

    days_after_extreme = daily[mask_lag1]
    days_normal = daily[~mask_lag1]

    print(f'  符合天數: {len(days_after_extreme)}')
    print(f'  這些天的平均正比例: {days_after_extreme["true_pos_rate"].mean():.4f} '
          f'(vs 正常日 {days_normal["true_pos_rate"].mean():.4f})')
    print(f'  這些天的極端高比例: {days_after_extreme["extreme_high"].mean():.3f}')
    print(f'  這些天的極端低比例: {days_after_extreme["extreme_low"].mean():.3f}')

# 更深入: 多 lag 分析
print('\n--- 極端低日之後 N 天的平均正比例 ---')
for n_lag in range(1, 11):
    col = f'mkt_posrate_lag{n_lag}'
    mask = daily[col] < 0.35
    if mask.sum() > 10:
        avg_pos = daily.loc[mask, 'true_pos_rate'].mean()
        print(f'  極端低日後第{n_lag}天 → 平均正比例: {avg_pos:.4f} (n={mask.sum()})')

print('\n--- 極端高日之後 N 天的平均正比例 ---')
for n_lag in range(1, 11):
    col = f'mkt_posrate_lag{n_lag}'
    mask = daily[col] > 0.65
    if mask.sum() > 10:
        avg_pos = daily.loc[mask, 'true_pos_rate'].mean()
        print(f'  極端高日後第{n_lag}天 → 平均正比例: {avg_pos:.4f} (n={mask.sum()})')

# ============================================================
# Part 4: 用市場狀態預測極端日
# ============================================================
print('\n=== Part 4: 預測極端日 ===')

# 三分類: -1 (極端低), 0 (正常), 1 (極端高)
# 但先做二分類: 極端 vs 非極端

# 也嘗試直接預測 pos_rate 的回歸
X_daily = daily[lag_features].fillna(0).values.astype(np.float32)
y_extreme = daily['extreme_any'].values
y_regime = daily['regime'].values
y_posrate = daily['true_pos_rate'].values

# 簡單 train/test split (前 80% 訓練，後 20% 測試)
split = int(len(daily) * 0.8)
X_d_tr, X_d_te = X_daily[:split], X_daily[split:]
y_ext_tr, y_ext_te = y_extreme[:split], y_extreme[split:]
y_reg_tr, y_reg_te = y_regime[:split], y_regime[split:]
y_pos_tr, y_pos_te = y_posrate[:split], y_posrate[split:]

# 極端日二分類
ds = lgbm.Dataset(X_d_tr, label=y_ext_tr)
ds_v = lgbm.Dataset(X_d_te, label=y_ext_te)
m_ext = lgbm.train({
    "objective": "binary", "metric": "binary_logloss",
    "verbosity": -1, "learning_rate": 0.05, "max_depth": 3,
    "num_leaves": 8, "min_data_in_leaf": 30,
    "lambda_l2": 1.0, "feature_fraction": 0.7,
}, ds, 500, valid_sets=[ds_v], callbacks=[lgbm.early_stopping(30, verbose=False)])

p_ext = m_ext.predict(X_d_te)
# 不同閾值
for thresh in [0.1, 0.15, 0.2, 0.3]:
    pred = (p_ext > thresh).astype(int)
    if pred.sum() > 0:
        precision = y_ext_te[pred == 1].mean()
        recall = y_ext_te[pred == 1].sum() / y_ext_te.sum() if y_ext_te.sum() > 0 else 0
        print(f'  閾值 {thresh:.2f}: 預測極端={pred.sum()}, '
              f'真的極端={y_ext_te[pred==1].sum()}, '
              f'precision={precision:.3f}, recall={recall:.3f}')

# 直接預測 pos_rate (回歸)
ds_r = lgbm.Dataset(X_d_tr, label=y_pos_tr)
ds_vr = lgbm.Dataset(X_d_te, label=y_pos_te)
m_pos = lgbm.train({
    "objective": "mse", "metric": "mse",
    "verbosity": -1, "learning_rate": 0.05, "max_depth": 3,
    "num_leaves": 8, "min_data_in_leaf": 30,
    "lambda_l2": 2.0, "feature_fraction": 0.7,
}, ds_r, 500, valid_sets=[ds_vr], callbacks=[lgbm.early_stopping(30, verbose=False)])

pred_posrate = m_pos.predict(X_d_te)
corr = np.corrcoef(pred_posrate, y_pos_te)[0, 1]
mse = np.mean((pred_posrate - y_pos_te) ** 2)
print(f'\n直接預測 pos_rate:')
print(f'  Corr(predicted, actual): {corr:.4f}')
print(f'  MSE: {mse:.6f} (baseline MSE (guess mean): {np.var(y_pos_te):.6f})')

# 用預測的 pos_rate 來判斷方向
pred_direction = (pred_posrate > 0.5).astype(int)
actual_direction = (y_pos_te > 0.5).astype(int)
acc = accuracy_score(actual_direction, pred_direction)
print(f'  預測今天 >50% 的準確率: {acc:.4f} (baseline: {actual_direction.mean():.4f})')

# Feature importance for pos_rate prediction
imp = pd.Series(m_pos.feature_importance(importance_type='gain'), index=lag_features)
imp = imp.sort_values(ascending=False)
print(f'\nTop 15 features for predicting daily pos_rate:')
for name, val in imp.head(15).items():
    print(f'  {name:30s}: {val:.1f}')

# ============================================================
# Part 5: 視覺化
# ============================================================
fig, axes = plt.subplots(3, 2, figsize=(16, 14))

# 5a: 極端低日後 N 天的正比例
lags = list(range(1, 11))
means_after_low = []
means_after_high = []
means_normal = []
for n_lag in lags:
    col = f'mkt_posrate_lag{n_lag}'
    low_mask = daily[col] < 0.35
    high_mask = daily[col] > 0.65
    normal_mask = ~(low_mask | high_mask)
    means_after_low.append(daily.loc[low_mask, 'true_pos_rate'].mean() if low_mask.sum() > 0 else np.nan)
    means_after_high.append(daily.loc[high_mask, 'true_pos_rate'].mean() if high_mask.sum() > 0 else np.nan)
    means_normal.append(daily.loc[normal_mask, 'true_pos_rate'].mean())

axes[0, 0].plot(lags, means_after_low, 'o-', color='#e74c3c', label='After Extreme Low', linewidth=2)
axes[0, 0].plot(lags, means_after_high, 's-', color='#2ecc71', label='After Extreme High', linewidth=2)
axes[0, 0].plot(lags, means_normal, 'x--', color='gray', label='After Normal', linewidth=1)
axes[0, 0].axhline(0.507, color='black', linestyle=':', alpha=0.3)
axes[0, 0].set_xlabel('Days After Extreme Event')
axes[0, 0].set_ylabel('Average Positive Ratio')
axes[0, 0].set_title('Positive Ratio N Days After Extreme Events')
axes[0, 0].legend()
axes[0, 0].set_ylim(0.47, 0.55)

# 5b: 極端低日後的正比例分布 vs 正常日
from_extreme_low = daily.loc[daily['mkt_posrate_lag1'] < 0.35, 'true_pos_rate']
from_extreme_high = daily.loc[daily['mkt_posrate_lag1'] > 0.65, 'true_pos_rate']
from_normal = daily.loc[(daily['mkt_posrate_lag1'] >= 0.35) &
                        (daily['mkt_posrate_lag1'] <= 0.65), 'true_pos_rate']

axes[0, 1].hist(from_normal, bins=40, alpha=0.5, density=True, label='After Normal', color='gray')
axes[0, 1].hist(from_extreme_low, bins=25, alpha=0.6, density=True, label='After Extreme Low', color='#e74c3c')
axes[0, 1].hist(from_extreme_high, bins=25, alpha=0.6, density=True, label='After Extreme High', color='#2ecc71')
axes[0, 1].set_title('Pos Ratio Distribution: Day After Extreme vs Normal')
axes[0, 1].legend()

# 5c: 預測 vs 實際 pos_rate
axes[1, 0].scatter(pred_posrate, y_pos_te, alpha=0.2, s=10, color='steelblue')
axes[1, 0].plot([0.3, 0.7], [0.3, 0.7], 'r--', alpha=0.3)
axes[1, 0].set_xlabel('Predicted Pos Rate')
axes[1, 0].set_ylabel('Actual Pos Rate')
axes[1, 0].set_title(f'Predicted vs Actual Daily Pos Rate (corr={corr:.3f})')

# 5d: 預測 pos_rate 的殘差分布
residuals = y_pos_te - pred_posrate
axes[1, 1].hist(residuals, bins=50, alpha=0.7, color='#9b59b6')
axes[1, 1].axvline(0, color='red', linestyle='--')
axes[1, 1].set_title(f'Residuals: std={residuals.std():.4f}')

# 5e: mkt_posrate_lag1 vs true_pos_rate (所有天)
axes[2, 0].scatter(daily['mkt_posrate_lag1'], daily['true_pos_rate'],
                   alpha=0.15, s=5, color='steelblue')
c = daily['mkt_posrate_lag1'].corr(daily['true_pos_rate'])
axes[2, 0].set_title(f'Lag-1 Market Pos Rate vs Today Pos Rate (corr={c:.3f})')
axes[2, 0].set_xlabel('Yesterday Pos Rate (from RET_1)')
axes[2, 0].set_ylabel('Today True Pos Rate')
axes[2, 0].axhline(0.5, color='red', linestyle='--', alpha=0.3)

# 5f: 多 lag 的 cross-correlation
cross_corrs = []
for lag in range(1, 21):
    col = f'mkt_posrate_lag{lag}' if lag <= 15 else f'mkt_mean_lag{lag}'
    if col in daily.columns:
        c = daily[col].corr(daily['true_pos_rate'])
        cross_corrs.append(c)
    else:
        cross_corrs.append(np.nan)

axes[2, 1].bar(range(1, 21), cross_corrs[:20], color='steelblue', alpha=0.7)
axes[2, 1].axhline(0, color='black', linewidth=0.5)
axes[2, 1].axhline(1.96/np.sqrt(len(daily)), color='red', linestyle='--', alpha=0.5)
axes[2, 1].axhline(-1.96/np.sqrt(len(daily)), color='red', linestyle='--', alpha=0.5)
axes[2, 1].set_xlabel('Lag (days)')
axes[2, 1].set_ylabel('Correlation with Today Pos Rate')
axes[2, 1].set_title('Cross-correlation: Lag-N Market Pos Rate vs Today Pos Rate')

plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_extreme_regime.png', dpi=150, bbox_inches='tight')
plt.close()
print('\n已儲存: fig_extreme_regime.png')

# ============================================================
# Part 6: 整合到主模型 — 加入 regime 信號
# ============================================================
print('\n=== Part 6: 將 regime 信號整合到主模型 ===')

def compute_alloc_stats(df):
    return df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'),
        mean_ret=('target', 'mean'),
        std_ret=('target', 'std'),
        count=('target', 'size')
    )

def build_features_v4(df, alloc_stats=None):
    """V4: V2 特徵 + 極端 regime 信號"""
    feat = pd.DataFrame(index=df.index)
    ret_arr = df[ret_cols].values

    # ======== RET 基礎 ========
    for i in [1, 2, 3, 4, 5]:
        feat[f'ret_{i}'] = df[f'RET_{i}'].values

    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = np.nanmean(ret_arr[:, :w], axis=1)

    for w in [5, 10, 20]:
        feat[f'ret_std_{w}'] = np.nanstd(ret_arr[:, :w], axis=1, ddof=1)

    feat['ret_sum_5'] = np.nansum(ret_arr[:, :5], axis=1)
    feat['ret_sum_20'] = np.nansum(ret_arr, axis=1)

    # 高階
    ret_df = df[ret_cols]
    feat['ret_skew'] = ret_df.skew(axis=1).values
    feat['ret_kurtosis'] = ret_df.kurtosis(axis=1).values
    feat['ret_max'] = np.nanmax(ret_arr, axis=1)
    feat['ret_min'] = np.nanmin(ret_arr, axis=1)
    feat['ret_range'] = feat['ret_max'].values - feat['ret_min'].values
    feat['sharpe_5'] = feat['ret_mean_5'].values / (feat['ret_std_5'].values + 1e-8)
    feat['sharpe_20'] = feat['ret_mean_20'].values / (feat['ret_std_20'].values + 1e-8)

    # 動量
    pos_mask = (ret_arr > 0)
    feat['pos_day_ratio'] = np.nansum(pos_mask, axis=1) / 20
    feat['pos_day_5'] = np.nansum(pos_mask[:, :5], axis=1) / 5
    feat['momentum_5v15'] = feat['ret_mean_5'].values - np.nanmean(ret_arr[:, 5:], axis=1)

    # 連勝
    signs = (ret_arr > 0)
    first_sign = signs[:, 0]
    streak = np.ones(len(df))
    for d in range(1, 20):
        same_dir = (signs[:, d] == first_sign)
        still_going = (streak == d)
        streak[same_dir & still_going] += 1
    streak[~first_sign] *= -1
    feat['streak'] = streak
    feat['ret_1_sign'] = (df['RET_1'].values > 0).astype(int)
    feat['ret_1_abs'] = np.abs(df['RET_1'].values)

    # Volume
    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]
    feat['vol_mean'] = np.nanmean(df[safe_vol].values, axis=1)
    feat['vol_mean_5'] = np.nanmean(df[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].values, axis=1)

    # Turnover
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER'].values
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'].values)

    # GROUP
    feat['group'] = df['GROUP'].values

    # ======== 跨配置特徵 ========
    ts = df['TS'].values
    helper = pd.DataFrame({
        '_ts': ts, 'RET_1': df['RET_1'].values,
        'ret_mean_5': feat['ret_mean_5'].values,
        'ret_mean_20': feat['ret_mean_20'].values,
        'ret_std_20': feat['ret_std_20'].values,
    })
    ts_agg = helper.groupby('_ts').agg(
        mkt_avg_ret_1=('RET_1', 'mean'),
        mkt_std_ret_1=('RET_1', 'std'),
        mkt_median_ret_1=('RET_1', 'median'),
        mkt_pos_ratio=('RET_1', lambda x: (x > 0).mean()),
        mkt_avg_5=('ret_mean_5', 'mean'),
        mkt_avg_20=('ret_mean_20', 'mean'),
        mkt_avg_std=('ret_std_20', 'mean'),
    ).reset_index()
    merged = helper[['_ts']].merge(ts_agg, on='_ts', how='left')
    for c in ts_agg.columns:
        if c != '_ts':
            feat[c] = merged[c].values

    feat['alloc_vs_mkt_1'] = df['RET_1'].values - feat['mkt_avg_ret_1'].values
    feat['alloc_vs_mkt_5'] = feat['ret_mean_5'].values - feat['mkt_avg_5'].values
    feat['alloc_vs_mkt_20'] = feat['ret_mean_20'].values - feat['mkt_avg_20'].values

    # ======== 新增: 極端 Regime 信號 ========
    # 用 cross-sectional 統計重建過去每天的 pos_rate
    # 每個 lag 的 cross-sectional pos_rate
    regime_helper = pd.DataFrame({'_ts': ts})
    for lag in [1, 2, 3, 5, 10]:
        col = f'RET_{lag}'
        lag_posrate = df.groupby('TS')[col].transform(lambda x: (x > 0).mean())
        lag_mean = df.groupby('TS')[col].transform('mean')
        lag_std = df.groupby('TS')[col].transform('std')

        feat[f'mkt_posrate_lag{lag}'] = lag_posrate.values
        feat[f'mkt_ret_mean_lag{lag}'] = lag_mean.values
        feat[f'mkt_ret_std_lag{lag}'] = lag_std.values

        # 極端日標記
        feat[f'extreme_low_lag{lag}'] = (lag_posrate.values < 0.35).astype(np.float32)
        feat[f'extreme_high_lag{lag}'] = (lag_posrate.values > 0.65).astype(np.float32)

    # 過去幾天連續極端天數
    feat['extreme_low_streak'] = sum(feat[f'extreme_low_lag{lag}'] for lag in [1, 2, 3, 5])
    feat['extreme_high_streak'] = sum(feat[f'extreme_high_lag{lag}'] for lag in [1, 2, 3, 5])

    # 過去幾天的平均 pos_rate
    feat['mkt_posrate_avg_3'] = np.mean([feat[f'mkt_posrate_lag{lag}'].values for lag in [1, 2, 3]], axis=0)
    feat['mkt_posrate_avg_5'] = np.mean([feat[f'mkt_posrate_lag{lag}'].values for lag in [1, 2, 3, 5]], axis=0)

    # 波動率 regime
    feat['mkt_vol_regime'] = feat['mkt_ret_std_lag1'].values / (feat['mkt_ret_std_lag{}'.format(5)].values + 1e-8)

    # ======== ALLOCATION 歷史統計 ========
    if alloc_stats is not None:
        alloc_map = df['ALLOCATION']
        feat['alloc_win_rate'] = alloc_map.map(alloc_stats['win_rate']).values
        feat['alloc_mean_ret'] = alloc_map.map(alloc_stats['mean_ret']).values
        feat['alloc_std_ret'] = alloc_map.map(alloc_stats['std_ret']).values
        feat['alloc_sharpe'] = feat['alloc_mean_ret'] / (feat['alloc_std_ret'] + 1e-8)
        feat['alloc_count'] = alloc_map.map(alloc_stats['count']).values
        feat['alloc_pos_diff'] = feat['pos_day_ratio'] - feat['alloc_win_rate']
        feat['ret_vs_alloc_mean'] = df['RET_1'].values - feat['alloc_mean_ret']
        feat['ret_normalized'] = df['RET_1'].values / (feat['alloc_std_ret'] + 1e-8)

    return feat


# ============================================================
# Part 7: CV 訓練
# ============================================================
GAP_DAYS = 25
all_dates = sorted(train['TS'].unique())

def time_series_cv(dates, n_splits=5, val_size=252, gap=GAP_DAYS):
    splits = []
    n = len(dates)
    for i in range(n_splits):
        val_end = n - i * (val_size // 3)
        val_start = val_end - val_size
        train_end = val_start - gap
        if train_end < val_size:
            break
        splits.append((dates[:train_end], dates[val_start:val_end]))
    return splits

cv_splits = time_series_cv(all_dates)

lgbm_params = {
    "objective": "binary", "metric": "binary_logloss",
    "seed": 42, "verbosity": -1,
    "learning_rate": 0.01, "max_depth": 4, "num_leaves": 15,
    "min_data_in_leaf": 300, "feature_fraction": 0.6,
    "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0,
}

lgbm_params_conservative = {
    "objective": "binary", "metric": "binary_logloss",
    "seed": 777, "verbosity": -1,
    "learning_rate": 0.008, "max_depth": 3, "num_leaves": 8,
    "min_data_in_leaf": 800, "feature_fraction": 0.5,
    "bagging_fraction": 0.7, "bagging_freq": 5,
    "lambda_l1": 0.5, "lambda_l2": 2.0,
}

lgbm_params_reg = {
    "objective": "mse", "metric": "mse",
    "seed": 2024, "verbosity": -1,
    "learning_rate": 0.01, "max_depth": 3, "num_leaves": 8,
    "min_data_in_leaf": 500, "feature_fraction": 0.6,
    "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0,
}

NUM_BOOST = 2000

results = {k: [] for k in ['lgbm_a', 'lgbm_b', 'lgbm_reg', 'ens']}
best_iters = {'a': [], 'b': [], 'reg': []}

alloc_stats_full = compute_alloc_stats(train)

print('\n開始 CV 訓練 (V4)...\n')

for fold_i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'--- Fold {fold_i+1}/{len(cv_splits)} ---')
    tr_mask = train['TS'].isin(set(tr_dates))
    va_mask = train['TS'].isin(set(va_dates))
    tr_data = train[tr_mask]
    va_data = train[va_mask]

    fold_alloc = compute_alloc_stats(tr_data)
    X_tr = build_features_v4(tr_data, fold_alloc).fillna(0).astype(np.float32)
    X_va = build_features_v4(va_data, fold_alloc).fillna(0).astype(np.float32)

    if fold_i == 0:
        feature_cols = list(X_tr.columns)
        print(f'特徵數: {len(feature_cols)}')

    y_tr_cls = tr_data['sign'].values
    y_va_cls = va_data['sign'].values
    y_tr_reg = tr_data['target'].values

    # LGBM A
    ds = lgbm.Dataset(X_tr.values, label=y_tr_cls)
    ds_v = lgbm.Dataset(X_va.values, label=y_va_cls, reference=ds)
    m_a = lgbm.train(lgbm_params, ds, NUM_BOOST, valid_sets=[ds_v],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_a = m_a.predict(X_va.values)
    best_iters['a'].append(m_a.best_iteration)

    # LGBM B (conservative)
    ds2 = lgbm.Dataset(X_tr.values, label=y_tr_cls)
    ds_v2 = lgbm.Dataset(X_va.values, label=y_va_cls, reference=ds2)
    m_b = lgbm.train(lgbm_params_conservative, ds2, NUM_BOOST, valid_sets=[ds_v2],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_b = m_b.predict(X_va.values)
    best_iters['b'].append(m_b.best_iteration)

    # LGBM Reg
    ds_r = lgbm.Dataset(X_tr.values, label=y_tr_reg)
    ds_vr = lgbm.Dataset(X_va.values, label=va_data['target'].values, reference=ds_r)
    m_r = lgbm.train(lgbm_params_reg, ds_r, NUM_BOOST, valid_sets=[ds_vr],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_r = m_r.predict(X_va.values)
    p_r_prob = 1 / (1 + np.exp(-p_r * 500))
    best_iters['reg'].append(m_r.best_iteration)

    acc_a = accuracy_score(y_va_cls, (p_a > 0.5).astype(int))
    acc_b = accuracy_score(y_va_cls, (p_b > 0.5).astype(int))
    acc_r = accuracy_score(y_va_cls, (p_r > 0).astype(int))

    results['lgbm_a'].append(acc_a)
    results['lgbm_b'].append(acc_b)
    results['lgbm_reg'].append(acc_r)

    # Ensemble
    ens = p_a * 0.4 + p_b * 0.35 + p_r_prob * 0.25
    acc_ens = accuracy_score(y_va_cls, (ens > 0.5).astype(int))
    results['ens'].append(acc_ens)

    print(f'  A: {acc_a:.4f}({m_a.best_iteration}) | B: {acc_b:.4f}({m_b.best_iteration}) | '
          f'Reg: {acc_r:.4f}({m_r.best_iteration}) | Ens: {acc_ens:.4f}')

print('\n' + '=' * 60)
print('CV 結果 (V4 with Regime)')
print('=' * 60)
for name, scores in results.items():
    m = np.mean(scores) * 100
    s = np.std(scores) * 100
    print(f'{name:12s}: {m:.2f}% +/- {s:.2f}%')

# ============================================================
# Part 8: 最終模型 + 提交
# ============================================================
print('\n訓練最終模型...')

X_train_feat = build_features_v4(train, alloc_stats_full).fillna(0).astype(np.float32)
X_test_feat = build_features_v4(X_test, alloc_stats_full).fillna(0).astype(np.float32)

feature_cols = list(X_train_feat.columns)
X_tr_all = X_train_feat.values
X_te_all = X_test_feat.values
y_cls = train['sign'].values
y_reg = train['target'].values

iter_a = int(np.median(best_iters['a']))
iter_b = int(np.median(best_iters['b']))
iter_reg = int(np.median(best_iters['reg']))
print(f'Iterations - A: {iter_a}, B: {iter_b}, Reg: {iter_reg}')

# 多 seed
seeds = [42, 777, 2024, 12345, 99, 314, 628]
preds_a_all = []
preds_b_all = []
for seed in seeds:
    pa = lgbm_params.copy(); pa['seed'] = seed
    ma = lgbm.train(pa, lgbm.Dataset(X_tr_all, label=y_cls), iter_a)
    preds_a_all.append(ma.predict(X_te_all))

    pb = lgbm_params_conservative.copy(); pb['seed'] = seed
    mb = lgbm.train(pb, lgbm.Dataset(X_tr_all, label=y_cls), iter_b)
    preds_b_all.append(mb.predict(X_te_all))

pred_a = np.mean(preds_a_all, axis=0)
pred_b = np.mean(preds_b_all, axis=0)

# Reg
m_reg = lgbm.train(lgbm_params_reg, lgbm.Dataset(X_tr_all, label=y_reg), iter_reg)
pred_reg = m_reg.predict(X_te_all)
pred_reg_prob = 1 / (1 + np.exp(-pred_reg * 500))

# Ensembles
ens_ab = pred_a * 0.55 + pred_b * 0.45
ens_full = pred_a * 0.4 + pred_b * 0.35 + pred_reg_prob * 0.25

# Feature importance
print('\n--- Feature Importance (Top 20) ---')
imp = pd.Series(ma.feature_importance(importance_type='gain'), index=feature_cols)
imp = imp.sort_values(ascending=False)
for name, val in imp.head(20).items():
    print(f'  {name:30s}: {val:.1f}')

submissions = {
    'submission_v4_a_multi.csv': (pred_a > 0.5).astype(int),
    'submission_v4_ab_mix.csv': (ens_ab > 0.5).astype(int),
    'submission_v4_full_ens.csv': (ens_full > 0.5).astype(int),
}

for fname, preds in submissions.items():
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    print(f'{fname}: pos_rate={preds.mean():.4f}')

print('\n完成!')
