"""
Regime 分析:
1. 每天正比例的時間序列
2. 正比例的變動幅度
3. 是否可以用前一天的特徵預測今天的正比例
4. 每個 ALLOCATION 的總正比例分布
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False
from pathlib import Path

DATA_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')

print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)

ret_cols = [f'RET_{i}' for i in range(1, 21)]

# ============================================================
# 1. 每天的正比例時間序列
# ============================================================
daily = train.groupby('TS').agg(
    n_allocs=('ALLOCATION', 'nunique'),
    pos_rate=('sign', 'mean'),
    mean_ret=('target', 'mean'),
    std_ret=('target', 'std'),
    median_ret=('target', 'median'),
    mean_ret_1=('RET_1', 'mean'),   # 前一天的平均收益
    mean_ret_5=('RET_5', 'mean'),
    mean_vol=('SIGNED_VOLUME_5', lambda x: x.mean()),
).sort_index()

# 日期排序 (TS 是匿名的，但我們可以按名字排序看趨勢)
daily = daily.reset_index()
daily['day_idx'] = range(len(daily))

print(f'總天數: {len(daily)}')
print(f'正比例: mean={daily["pos_rate"].mean():.4f}, std={daily["pos_rate"].std():.4f}')
print(f'正比例: min={daily["pos_rate"].min():.4f}, max={daily["pos_rate"].max():.4f}')

# 正比例的每日變動
daily['pos_rate_diff'] = daily['pos_rate'].diff()
daily['pos_rate_lag1'] = daily['pos_rate'].shift(1)
daily['mean_ret_1_lag1'] = daily['mean_ret_1'].shift(1)

print(f'\n正比例日變動: mean={daily["pos_rate_diff"].mean():.5f}, '
      f'std={daily["pos_rate_diff"].std():.4f}')

# ============================================================
# 圖 1: 每天正比例時間序列
# ============================================================
fig, axes = plt.subplots(4, 1, figsize=(18, 16))

# 1a: 正比例時間序列
axes[0].plot(daily['day_idx'], daily['pos_rate'], linewidth=0.5, alpha=0.7, color='steelblue')
axes[0].axhline(0.5, color='red', linestyle='--', alpha=0.7, label='50%')
axes[0].axhline(daily['pos_rate'].mean(), color='green', linestyle='--', alpha=0.7,
                label=f'Mean={daily["pos_rate"].mean():.3f}')
axes[0].fill_between(daily['day_idx'],
                     daily['pos_rate'].mean() - daily['pos_rate'].std(),
                     daily['pos_rate'].mean() + daily['pos_rate'].std(),
                     alpha=0.1, color='green')
axes[0].set_title('Daily Positive Ratio (per day)')
axes[0].set_ylabel('Positive Ratio')
axes[0].legend()
axes[0].set_ylim(0.15, 0.85)

# 1b: 正比例日變動
axes[1].bar(daily['day_idx'], daily['pos_rate_diff'].fillna(0), width=1, alpha=0.5, color='coral')
axes[1].axhline(0, color='black', linewidth=0.5)
axes[1].set_title('Daily Change in Positive Ratio')
axes[1].set_ylabel('Delta Pos Ratio')

# 1c: 正比例分布直方圖
axes[2].hist(daily['pos_rate'], bins=60, edgecolor='none', alpha=0.7, color='steelblue', density=True)
axes[2].axvline(0.5, color='red', linestyle='--', label='50%')
axes[2].axvline(daily['pos_rate'].mean(), color='green', linestyle='--',
                label=f'Mean={daily["pos_rate"].mean():.3f}')
axes[2].set_title('Distribution of Daily Positive Ratio')
axes[2].set_xlabel('Positive Ratio')
axes[2].legend()

# 1d: 正比例 lag-1 自相關散佈圖
valid = daily.dropna(subset=['pos_rate_lag1'])
axes[3].scatter(valid['pos_rate_lag1'], valid['pos_rate'], alpha=0.15, s=5, color='steelblue')
corr_lag1 = valid['pos_rate_lag1'].corr(valid['pos_rate'])
axes[3].set_title(f'Positive Ratio: Day t vs Day t-1 (corr={corr_lag1:.3f})')
axes[3].set_xlabel('Day t-1 Positive Ratio')
axes[3].set_ylabel('Day t Positive Ratio')
axes[3].plot([0.2, 0.8], [0.2, 0.8], 'r--', alpha=0.3)

plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_daily_pos_ratio.png', dpi=150, bbox_inches='tight')
plt.close()
print('\n已儲存: fig_daily_pos_ratio.png')

# ============================================================
# 圖 2: 每個 ALLOCATION 的總正比例分布
# ============================================================
alloc_stats = train.groupby('ALLOCATION').agg(
    pos_rate=('sign', 'mean'),
    count=('target', 'size'),
    mean_ret=('target', 'mean'),
    std_ret=('target', 'std'),
    group=('GROUP', 'first')
).sort_values('pos_rate')

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 2a: 每個 ALLOCATION 的正比例 (排序柱狀圖)
colors = ['#e74c3c' if x < 0.5 else '#2ecc71' for x in alloc_stats['pos_rate']]
axes[0, 0].bar(range(len(alloc_stats)), alloc_stats['pos_rate'], color=colors, width=1, alpha=0.7)
axes[0, 0].axhline(0.5, color='black', linestyle='--', alpha=0.5)
axes[0, 0].set_title(f'Per-Allocation Positive Ratio (n={len(alloc_stats)})')
axes[0, 0].set_xlabel('Allocation (sorted)')
axes[0, 0].set_ylabel('Positive Ratio')

# 2b: 正比例直方圖
axes[0, 1].hist(alloc_stats['pos_rate'], bins=40, edgecolor='none', alpha=0.7, color='#3498db')
axes[0, 1].axvline(0.5, color='red', linestyle='--')
axes[0, 1].axvline(alloc_stats['pos_rate'].mean(), color='green', linestyle='--',
                   label=f'Mean={alloc_stats["pos_rate"].mean():.3f}')
axes[0, 1].set_title('Distribution of Allocation Positive Ratios')
axes[0, 1].set_xlabel('Positive Ratio')
axes[0, 1].legend()

# 2c: 按 GROUP 分色
group_colors = {1: '#e74c3c', 2: '#3498db', 3: '#2ecc71', 4: '#f39c12'}
for grp in sorted(alloc_stats['group'].unique()):
    subset = alloc_stats[alloc_stats['group'] == grp]
    axes[1, 0].scatter(subset['count'], subset['pos_rate'],
                       alpha=0.6, label=f'Group {grp} (n={len(subset)})',
                       color=group_colors.get(grp, 'gray'), s=30)
axes[1, 0].axhline(0.5, color='black', linestyle='--', alpha=0.3)
axes[1, 0].set_title('Allocation Positive Ratio vs Sample Count (by Group)')
axes[1, 0].set_xlabel('Sample Count')
axes[1, 0].set_ylabel('Positive Ratio')
axes[1, 0].legend(fontsize=9)

# 2d: Allocation 正比例 vs 平均收益散佈圖
axes[1, 1].scatter(alloc_stats['mean_ret'], alloc_stats['pos_rate'],
                   alpha=0.5, s=20, color='steelblue')
axes[1, 1].set_title('Allocation: Mean Return vs Positive Ratio')
axes[1, 1].set_xlabel('Mean Return')
axes[1, 1].set_ylabel('Positive Ratio')
axes[1, 1].axhline(0.5, color='red', linestyle='--', alpha=0.3)
axes[1, 1].axvline(0, color='red', linestyle='--', alpha=0.3)
corr_mp = alloc_stats['mean_ret'].corr(alloc_stats['pos_rate'])
axes[1, 1].set_title(f'Mean Return vs Positive Ratio (corr={corr_mp:.3f})')

plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_allocation_pos_ratio.png', dpi=150, bbox_inches='tight')
plt.close()
print('已儲存: fig_allocation_pos_ratio.png')

# ============================================================
# 圖 3: Regime 預測可能性分析
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 3a: 前一天 RET_1 均值 vs 今天正比例
valid2 = daily.dropna(subset=['mean_ret_1_lag1'])
axes[0, 0].scatter(valid2['mean_ret_1_lag1'], valid2['pos_rate'], alpha=0.15, s=5, color='steelblue')
corr_r1 = valid2['mean_ret_1_lag1'].corr(valid2['pos_rate'])
axes[0, 0].set_title(f'Lag-1 Market Avg RET_1 vs Today Pos Ratio (corr={corr_r1:.3f})')
axes[0, 0].set_xlabel('Yesterday Market Avg RET_1')
axes[0, 0].set_ylabel('Today Positive Ratio')

# 3b: 今天 RET_1 均值 vs 今天正比例
axes[0, 1].scatter(daily['mean_ret_1'], daily['pos_rate'], alpha=0.15, s=5, color='coral')
corr_same = daily['mean_ret_1'].corr(daily['pos_rate'])
axes[0, 1].set_title(f'Same-Day Market Avg RET_1 vs Pos Ratio (corr={corr_same:.3f})')
axes[0, 1].set_xlabel('Market Avg RET_1 (same day)')
axes[0, 1].set_ylabel('Positive Ratio')

# 3c: 每天正比例的滾動均值 (看是否有 regime)
for w in [5, 20, 50]:
    rolling = daily['pos_rate'].rolling(w, center=True).mean()
    axes[1, 0].plot(daily['day_idx'], rolling, label=f'Rolling {w}d', alpha=0.8)
axes[1, 0].axhline(0.5, color='red', linestyle='--', alpha=0.3)
axes[1, 0].set_title('Rolling Average of Daily Positive Ratio')
axes[1, 0].set_xlabel('Day Index')
axes[1, 0].legend()

# 3d: 正比例的自相關 (ACF)
from numpy import correlate
pos_centered = (daily['pos_rate'] - daily['pos_rate'].mean()).values
n = len(pos_centered)
acf = np.array([np.corrcoef(pos_centered[:n-lag], pos_centered[lag:])[0, 1]
                for lag in range(1, 31)])
axes[1, 1].bar(range(1, 31), acf, color='steelblue', alpha=0.7)
axes[1, 1].axhline(0, color='black', linewidth=0.5)
axes[1, 1].axhline(1.96 / np.sqrt(n), color='red', linestyle='--', alpha=0.5, label='95% CI')
axes[1, 1].axhline(-1.96 / np.sqrt(n), color='red', linestyle='--', alpha=0.5)
axes[1, 1].set_title('Autocorrelation of Daily Positive Ratio (lag 1-30)')
axes[1, 1].set_xlabel('Lag (days)')
axes[1, 1].set_ylabel('ACF')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(DATA_DIR / 'fig_regime_prediction.png', dpi=150, bbox_inches='tight')
plt.close()
print('已儲存: fig_regime_prediction.png')

# ============================================================
# 數字統計
# ============================================================
print('\n' + '=' * 60)
print('關鍵數據')
print('=' * 60)

print(f'\n--- 每日正比例統計 ---')
print(f'Mean:   {daily["pos_rate"].mean():.4f}')
print(f'Std:    {daily["pos_rate"].std():.4f}')
print(f'Min:    {daily["pos_rate"].min():.4f}')
print(f'Max:    {daily["pos_rate"].max():.4f}')
print(f'Q25:    {daily["pos_rate"].quantile(0.25):.4f}')
print(f'Q75:    {daily["pos_rate"].quantile(0.75):.4f}')

print(f'\n--- 正比例 lag-1 自相關 ---')
print(f'Corr(pos_rate_t, pos_rate_t-1): {corr_lag1:.4f}')
print(f'前 5 lag ACF: {acf[:5].round(4)}')

print(f'\n--- 正比例極端日 ---')
extreme_low = (daily['pos_rate'] < 0.35).sum()
extreme_high = (daily['pos_rate'] > 0.65).sum()
print(f'pos_rate < 35%: {extreme_low} days ({extreme_low/len(daily)*100:.1f}%)')
print(f'pos_rate > 65%: {extreme_high} days ({extreme_high/len(daily)*100:.1f}%)')

print(f'\n--- 每個 ALLOCATION 正比例統計 ---')
print(f'Mean:   {alloc_stats["pos_rate"].mean():.4f}')
print(f'Std:    {alloc_stats["pos_rate"].std():.4f}')
print(f'Min:    {alloc_stats["pos_rate"].min():.4f} ({alloc_stats["pos_rate"].idxmin()})')
print(f'Max:    {alloc_stats["pos_rate"].max():.4f} ({alloc_stats["pos_rate"].idxmax()})')
print(f'< 45%:  {(alloc_stats["pos_rate"] < 0.45).sum()} allocations')
print(f'> 55%:  {(alloc_stats["pos_rate"] > 0.55).sum()} allocations')
print(f'45-55%: {((alloc_stats["pos_rate"] >= 0.45) & (alloc_stats["pos_rate"] <= 0.55)).sum()} allocations')

print(f'\n--- Regime 預測相關性 ---')
print(f'Lag-1 Market Avg RET_1 vs Today Pos Ratio: {corr_r1:.4f}')
print(f'Same-Day Market Avg RET_1 vs Pos Ratio: {corr_same:.4f}')

# 用前一天的特徵簡單預測今天的正比例
daily['pos_rate_above50'] = (daily['pos_rate'] > 0.5).astype(int)
daily['lag1_above50'] = daily['pos_rate_above50'].shift(1)
valid3 = daily.dropna(subset=['lag1_above50'])
acc_naive = accuracy_score(valid3['pos_rate_above50'], valid3['lag1_above50'])
print(f'\n用前一天正比例方向預測今天方向的準確率: {acc_naive:.4f}')
# 永遠猜 > 0.5
always_pos = (valid3['pos_rate_above50'].mean())
print(f'永遠猜 >50% 的準確率: {always_pos:.4f}')

print('\n--- Allocation 正比例 Top 10 ---')
print(alloc_stats.sort_values('pos_rate', ascending=False).head(10)[['pos_rate', 'count', 'group']].to_string())

print('\n--- Allocation 正比例 Bottom 10 ---')
print(alloc_stats.sort_values('pos_rate', ascending=True).head(10)[['pos_rate', 'count', 'group']].to_string())
