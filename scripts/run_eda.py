"""EDA 探索性分析 - Challenge 167: 資產配置績效預測"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')

print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)

ret_cols = [f'RET_{i}' for i in range(1, 21)]
vol_cols = [f'SIGNED_VOLUME_{i}' for i in range(1, 21)]

print('=' * 60)
print('1. 基本資訊')
print('=' * 60)
print(f'訓練集: {X_train.shape}')
print(f'測試集: {X_test.shape}')
print(f'記憶體: {X_train.memory_usage(deep=True).sum() / 1e6:.1f} MB')

print(f'\n欄位型態:')
print(X_train.dtypes.value_counts().to_string())

print('\n--- 缺失值 ---')
missing = X_train.isnull().sum()
missing_pct = (missing / len(X_train) * 100).round(2)
missing_df = pd.DataFrame({'缺失數': missing, '缺失%': missing_pct})
has_missing = missing_df[missing_df['缺失數'] > 0]
if len(has_missing) > 0:
    print(has_missing.to_string())
else:
    print('無缺失值!')
print(f'無缺失欄位: {(missing == 0).sum()} / {len(missing)}')

print('\n' + '=' * 60)
print('2. 目標變數分析')
print('=' * 60)
print(f'正收益比例: {train["sign"].mean():.4f}')
print(f'負收益比例: {1 - train["sign"].mean():.4f}')
print(f'正收益筆數: {train["sign"].sum():,}')
print(f'負收益筆數: {(1 - train["sign"]).sum():,.0f}')
print(f'平均收益: {train["target"].mean():.6f}')
print(f'收益中位數: {train["target"].median():.6f}')
print(f'收益標準差: {train["target"].std():.6f}')
print(f'收益最小值: {train["target"].min():.6f}')
print(f'收益最大值: {train["target"].max():.6f}')
print(f'偏態: {train["target"].skew():.4f}')
print(f'峰態: {train["target"].kurtosis():.4f}')

print('\n' + '=' * 60)
print('3. 類別特徵分析')
print('=' * 60)
print(f'GROUP 數量: {train["GROUP"].nunique()}')
print(f'ALLOCATION 數量: {train["ALLOCATION"].nunique()}')
print(f'日期(TS) 數量: {train["TS"].nunique()}')

print('\n--- GROUP 分布 ---')
group_stats = train.groupby('GROUP').agg(
    count=('target', 'size'),
    mean_ret=('target', 'mean'),
    std_ret=('target', 'std'),
    pos_rate=('sign', 'mean')
).sort_values('pos_rate', ascending=False)
group_stats['count_pct'] = (group_stats['count'] / len(train) * 100).round(1)
print(group_stats.to_string())

print('\n--- ALLOCATION 統計 ---')
alloc_stats = train.groupby('ALLOCATION').agg(
    count=('target', 'size'),
    mean_ret=('target', 'mean'),
    pos_rate=('sign', 'mean'),
    group=('GROUP', 'first')
)
print(f'每個 ALLOCATION 出現次數: min={alloc_stats["count"].min()}, '
      f'median={alloc_stats["count"].median():.0f}, max={alloc_stats["count"].max()}')
print(f'正收益比例: min={alloc_stats["pos_rate"].min():.3f}, '
      f'median={alloc_stats["pos_rate"].median():.3f}, max={alloc_stats["pos_rate"].max():.3f}')

print('\n--- 訓練/測試集 重疊度 ---')
train_allocs = set(train['ALLOCATION'].unique())
test_allocs = set(X_test['ALLOCATION'].unique())
train_groups = set(train['GROUP'].unique())
test_groups = set(X_test['GROUP'].unique())
train_ts = set(train['TS'].unique())
test_ts = set(X_test['TS'].unique())

print(f'ALLOCATION: 訓練={len(train_allocs)}, 測試={len(test_allocs)}, '
      f'重疊={len(train_allocs & test_allocs)}, '
      f'僅訓練={len(train_allocs - test_allocs)}, 僅測試={len(test_allocs - train_allocs)}')
print(f'GROUP: 訓練={train_groups}, 測試={test_groups}, '
      f'僅訓練={train_groups - test_groups}, 僅測試={test_groups - train_groups}')
print(f'TS: 訓練={len(train_ts)}, 測試={len(test_ts)}, '
      f'重疊={len(train_ts & test_ts)}, '
      f'僅訓練={len(train_ts - test_ts)}, 僅測試={len(test_ts - train_ts)}')

print('\n' + '=' * 60)
print('4. RET 特徵 vs TARGET 相關性')
print('=' * 60)
ret_target_corr = train[ret_cols + ['target']].corr()['target'].drop('target')
for col in ret_cols:
    print(f'  {col:8s}: {ret_target_corr[col]:+.5f}')

print('\n' + '=' * 60)
print('5. SIGNED_VOLUME 特徵 vs TARGET 相關性')
print('=' * 60)
vol_target_corr = train[vol_cols + ['target']].corr()['target'].drop('target')
for col in vol_cols:
    print(f'  {col:20s}: {vol_target_corr[col]:+.5f}')

print('\n--- SIGNED_VOLUME 缺失率 ---')
vol_missing = train[vol_cols].isnull().mean() * 100
for col in vol_cols:
    if vol_missing[col] > 0:
        print(f'  {col:20s}: {vol_missing[col]:.2f}%')
if vol_missing.sum() == 0:
    print('  無缺失!')

print('\n' + '=' * 60)
print('6. MEDIAN_DAILY_TURNOVER 分析')
print('=' * 60)
mdt = train['MEDIAN_DAILY_TURNOVER']
print(f'均值: {mdt.mean():.6f}')
print(f'中位數: {mdt.median():.6f}')
print(f'標準差: {mdt.std():.6f}')
print(f'最小值: {mdt.min():.6f}')
print(f'最大值: {mdt.max():.6f}')
print(f'vs TARGET 相關: {mdt.corr(train["target"]):.5f}')
print(f'vs sign 相關: {mdt.corr(train["sign"]):.5f}')

print('\n--- Turnover 十分位 vs 正收益比例 ---')
train['t_bin'] = pd.qcut(mdt, q=10, duplicates='drop')
t_pos = train.groupby('t_bin', observed=True)['sign'].mean()
for i, (interval, rate) in enumerate(t_pos.items()):
    print(f'  Q{i+1:2d} {str(interval):30s}: {rate:.4f}')
train.drop(columns='t_bin', inplace=True)

print('\n' + '=' * 60)
print('7. 手動特徵工程 vs TARGET 相關性')
print('=' * 60)
feat = pd.DataFrame(index=train.index)
feat['ret_sum_5']  = train[[f'RET_{i}' for i in range(1, 6)]].sum(axis=1)
feat['ret_sum_10'] = train[[f'RET_{i}' for i in range(1, 11)]].sum(axis=1)
feat['ret_sum_20'] = train[ret_cols].sum(axis=1)
feat['momentum_diff'] = feat['ret_sum_5'] - (feat['ret_sum_20'] - feat['ret_sum_5']) / 3
feat['ret_std_5']  = train[[f'RET_{i}' for i in range(1, 6)]].std(axis=1)
feat['ret_std_20'] = train[ret_cols].std(axis=1)
feat['pos_day_ratio'] = (train[ret_cols] > 0).sum(axis=1) / 20
feat['ret_1'] = train['RET_1']
feat['vol_mean_5'] = train[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].mean(axis=1)
feat['vol_mean_20'] = train[vol_cols].mean(axis=1)
feat['turnover'] = train['MEDIAN_DAILY_TURNOVER']

feat['target'] = train['target']
feat['sign'] = train['sign']

feat_corr = feat.corr()['target'].drop(['target', 'sign']).sort_values(ascending=False)
sign_corr = feat.corr()['sign'].drop(['target', 'sign']).sort_values(ascending=False)

result = pd.DataFrame({'vs_target': feat_corr, 'vs_sign': sign_corr}).sort_values('vs_sign', ascending=False)
print(result.to_string(float_format='{:+.5f}'.format))

print('\n' + '=' * 60)
print('8. 時間維度分析')
print('=' * 60)
daily_stats = train.groupby('TS').agg(
    n_allocs=('ALLOCATION', 'nunique'),
    mean_ret=('target', 'mean'),
    pos_rate=('sign', 'mean'),
    std_ret=('target', 'std')
)
print(f'每日配置數: min={daily_stats["n_allocs"].min()}, '
      f'median={daily_stats["n_allocs"].median():.0f}, max={daily_stats["n_allocs"].max()}')
print(f'每日正收益比例: mean={daily_stats["pos_rate"].mean():.4f}, std={daily_stats["pos_rate"].std():.4f}')
print(f'每日平均收益: mean={daily_stats["mean_ret"].mean():.6f}, std={daily_stats["mean_ret"].std():.6f}')

# 正收益比例分布
pos_rate_bins = pd.cut(daily_stats['pos_rate'], bins=[0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0])
print(f'\n每日正收益比例分布:')
print(pos_rate_bins.value_counts().sort_index().to_string())

print('\n' + '=' * 60)
print('9. RET 欄位統計摘要')
print('=' * 60)
ret_summary = train[ret_cols].describe().T[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]
print(ret_summary.to_string(float_format='{:.6f}'.format))

print('\n' + '=' * 60)
print('10. 總結')
print('=' * 60)
print(f'訓練集大小: {len(train):,}')
print(f'測試集大小: {len(X_test):,}')
print(f'特徵數: {X_train.shape[1] - 1} (不含 ROW_ID)')
print(f'配置數: {train["ALLOCATION"].nunique()}')
print(f'日期數: {train["TS"].nunique()}')
print(f'GROUP 數: {train["GROUP"].nunique()}')
print(f'正收益比例: {train["sign"].mean():.4f}')
print(f'Baseline (全猜多數類): {max(train["sign"].mean(), 1-train["sign"].mean()):.4f}')
print(f'Benchmark (LightGBM): 0.5079')
