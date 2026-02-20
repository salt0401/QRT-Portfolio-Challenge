"""
Challenge 167: 改進版模型
重點: 更豐富特徵 + early stopping + 分 GROUP 建模 + stacking
"""
import pandas as pd
import numpy as np
import lightgbm as lgbm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import accuracy_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')

# ============================================================
# 1. 載入資料
# ============================================================
print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission_SpGVFuH.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)

ret_cols = [f'RET_{i}' for i in range(1, 21)]
vol_cols = [f'SIGNED_VOLUME_{i}' for i in range(1, 21)]

print(f'訓練集: {X_train.shape}, 測試集: {X_test.shape}')

# ============================================================
# 2. 更豐富的特徵工程
# ============================================================
print('\n建構特徵 (V2)...')

def build_features_v2(df, alloc_stats=None):
    """改進版特徵工程"""
    feat = pd.DataFrame(index=df.index)

    # ======== RET 基礎 ========
    for i in [1, 2, 3, 4, 5]:
        feat[f'ret_{i}'] = df[f'RET_{i}']

    # 滾動均值
    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = df[[f'RET_{i}' for i in range(1, w+1)]].mean(axis=1)

    # 波動率
    for w in [5, 10, 20]:
        feat[f'ret_std_{w}'] = df[[f'RET_{i}' for i in range(1, w+1)]].std(axis=1)

    # 累積收益
    feat['ret_sum_5'] = df[[f'RET_{i}' for i in range(1, 6)]].sum(axis=1)
    feat['ret_sum_20'] = df[ret_cols].sum(axis=1)

    # ======== 新增: 高階統計 ========
    ret_arr = df[ret_cols].values
    feat['ret_skew'] = pd.DataFrame(ret_arr).skew(axis=1).values
    feat['ret_kurtosis'] = pd.DataFrame(ret_arr).kurtosis(axis=1).values
    feat['ret_max'] = df[ret_cols].max(axis=1)
    feat['ret_min'] = df[ret_cols].min(axis=1)
    feat['ret_range'] = feat['ret_max'] - feat['ret_min']

    # Sharpe-like: mean / std
    feat['sharpe_5'] = feat['ret_mean_5'] / (feat['ret_std_5'] + 1e-8)
    feat['sharpe_20'] = feat['ret_mean_20'] / (feat['ret_std_20'] + 1e-8)

    # ======== 新增: 動量/均值回歸 ========
    feat['pos_day_ratio'] = (df[ret_cols] > 0).sum(axis=1) / 20
    feat['pos_day_5'] = (df[[f'RET_{i}' for i in range(1, 6)]] > 0).sum(axis=1) / 5

    # 近期 vs 遠期
    feat['momentum_5v15'] = feat['ret_mean_5'] - df[[f'RET_{i}' for i in range(6, 21)]].mean(axis=1)

    # 連續正/負天數 (從 RET_1 開始)
    streak = np.zeros(len(df))
    for idx in range(len(df)):
        count = 0
        sign = 1 if df.iloc[idx][f'RET_1'] > 0 else -1
        for d in range(1, 21):
            if (df.iloc[idx][f'RET_{d}'] > 0 and sign == 1) or \
               (df.iloc[idx][f'RET_{d}'] <= 0 and sign == -1):
                count += 1
            else:
                break
        streak[idx] = count * sign
    feat['streak'] = streak

    # RET_1 的符號和大小排名
    feat['ret_1_sign'] = (df['RET_1'] > 0).astype(int)
    feat['ret_1_abs'] = df['RET_1'].abs()

    # ======== SIGNED_VOLUME (精簡) ========
    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]
    feat['vol_mean'] = df[safe_vol].mean(axis=1)
    feat['vol_std'] = df[safe_vol].std(axis=1)
    feat['vol_mean_5'] = df[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].mean(axis=1)

    # 量價一致性: RET 和 VOLUME 同方向的天數
    vol_ret_agree = 0
    for i in range(2, 21):
        vol_ret_agree += ((df[f'RET_{i}'] > 0) == (df[f'SIGNED_VOLUME_{i}'] > 0)).astype(int)
    feat['vol_ret_agreement'] = vol_ret_agree / 19

    # ======== TURNOVER ========
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER']
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'])

    # ======== GROUP ========
    feat['group'] = df['GROUP']

    # ======== 跨配置特徵 (市場日效應) ========
    feat['_ts'] = df['TS']

    # 市場平均 RET_1
    feat['mkt_avg_ret_1'] = df.groupby('TS')['RET_1'].transform('mean')
    feat['mkt_std_ret_1'] = df.groupby('TS')['RET_1'].transform('std')
    feat['mkt_median_ret_1'] = df.groupby('TS')['RET_1'].transform('median')
    feat['mkt_pos_ratio'] = df.groupby('TS')['RET_1'].transform(lambda x: (x > 0).mean())

    # 配置 vs 市場 (相對強弱)
    feat['alloc_vs_mkt_1'] = df['RET_1'] - feat['mkt_avg_ret_1']

    # 市場平均 5 天和 20 天
    for w in [5, 20]:
        col = f'ret_mean_{w}'
        feat[f'mkt_avg_{w}'] = feat.groupby('_ts')[col].transform('mean')
        feat[f'alloc_vs_mkt_{w}'] = feat[col] - feat[f'mkt_avg_{w}']

    # 市場平均波動率
    feat['mkt_avg_std'] = feat.groupby('_ts')['ret_std_20'].transform('mean')

    # 市場配置數量
    feat['mkt_n_allocs'] = df.groupby('TS')['ALLOCATION'].transform('count')

    # ======== ALLOCATION 歷史統計 ========
    if alloc_stats is not None:
        feat['alloc_win_rate'] = df['ALLOCATION'].map(alloc_stats['win_rate'])
        feat['alloc_mean_ret'] = df['ALLOCATION'].map(alloc_stats['mean_ret'])
        feat['alloc_std_ret'] = df['ALLOCATION'].map(alloc_stats['std_ret'])
        feat['alloc_sharpe'] = feat['alloc_mean_ret'] / (feat['alloc_std_ret'] + 1e-8)
        feat['alloc_count'] = df['ALLOCATION'].map(alloc_stats['count'])

        # 新增: 配置的歷史正天比例 vs 當前正天比例的差異
        feat['alloc_pos_diff'] = feat['pos_day_ratio'] - feat['alloc_win_rate']

        # 配置收益 vs 自身歷史均值 (正規化動量)
        feat['ret_vs_alloc_mean'] = df['RET_1'] - feat['alloc_mean_ret']
        feat['ret_normalized'] = df['RET_1'] / (feat['alloc_std_ret'] + 1e-8)

    # ======== GROUP 歷史統計 ========
    if alloc_stats is not None and 'group_win_rate' in alloc_stats.columns:
        pass  # will be handled separately

    feat.drop(columns='_ts', inplace=True)
    return feat


def compute_alloc_stats(df):
    stats = df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'),
        mean_ret=('target', 'mean'),
        std_ret=('target', 'std'),
        count=('target', 'size')
    )
    return stats


# ============================================================
# 3. 連勝天數計算太慢，改用向量化
# ============================================================
# 重寫 streak 計算
def compute_streak_vectorized(df, ret_cols):
    """向量化計算從 RET_1 開始的連續同方向天數"""
    signs = (df[ret_cols].values > 0)  # True = positive
    first_sign = signs[:, 0]  # RET_1 的方向

    streak = np.ones(len(df))
    for d in range(1, 20):
        same_dir = (signs[:, d] == first_sign)
        still_going = (streak == d)
        streak[same_dir & still_going] += 1

    # 如果 RET_1 是負的，streak 為負值
    streak[~first_sign] *= -1
    return streak


def build_features_v2_fast(df, alloc_stats=None):
    """改進版特徵工程 (向量化版)"""
    feat = pd.DataFrame(index=df.index)

    # ======== RET 基礎 ========
    for i in [1, 2, 3, 4, 5]:
        feat[f'ret_{i}'] = df[f'RET_{i}'].values

    ret_arr = df[ret_cols].values

    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = np.nanmean(ret_arr[:, :w], axis=1)

    for w in [5, 10, 20]:
        feat[f'ret_std_{w}'] = np.nanstd(ret_arr[:, :w], axis=1, ddof=1)

    feat['ret_sum_5'] = np.nansum(ret_arr[:, :5], axis=1)
    feat['ret_sum_20'] = np.nansum(ret_arr, axis=1)

    # ======== 高階統計 ========
    ret_df = df[ret_cols]
    feat['ret_skew'] = ret_df.skew(axis=1).values
    feat['ret_kurtosis'] = ret_df.kurtosis(axis=1).values
    feat['ret_max'] = np.nanmax(ret_arr, axis=1)
    feat['ret_min'] = np.nanmin(ret_arr, axis=1)
    feat['ret_range'] = feat['ret_max'] - feat['ret_min']

    std5 = feat['ret_std_5'].values
    std20 = feat['ret_std_20'].values
    feat['sharpe_5'] = feat['ret_mean_5'].values / (std5 + 1e-8)
    feat['sharpe_20'] = feat['ret_mean_20'].values / (std20 + 1e-8)

    # ======== 動量/均值回歸 ========
    pos_mask = (ret_arr > 0)
    feat['pos_day_ratio'] = np.nansum(pos_mask, axis=1) / 20
    feat['pos_day_5'] = np.nansum(pos_mask[:, :5], axis=1) / 5
    feat['momentum_5v15'] = feat['ret_mean_5'].values - np.nanmean(ret_arr[:, 5:], axis=1)

    # 連勝天數
    feat['streak'] = compute_streak_vectorized(df, ret_cols)

    feat['ret_1_sign'] = (df['RET_1'].values > 0).astype(int)
    feat['ret_1_abs'] = np.abs(df['RET_1'].values)

    # ======== SIGNED_VOLUME ========
    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]
    sv_arr = df[safe_vol].values
    feat['vol_mean'] = np.nanmean(sv_arr, axis=1)
    feat['vol_std'] = np.nanstd(sv_arr, axis=1, ddof=1)
    feat['vol_mean_5'] = np.nanmean(df[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].values, axis=1)

    # 量價一致性
    agree_count = np.zeros(len(df))
    for i in range(2, 21):
        r = df[f'RET_{i}'].values
        v = df[f'SIGNED_VOLUME_{i}'].values
        valid = ~(np.isnan(r) | np.isnan(v))
        agree_count[valid] += ((r[valid] > 0) == (v[valid] > 0)).astype(float)
    feat['vol_ret_agreement'] = agree_count / 19

    # ======== TURNOVER ========
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER'].values
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'].values)

    # ======== GROUP ========
    feat['group'] = df['GROUP'].values

    # ======== 跨配置特徵 ========
    feat['_ts'] = df['TS'].values
    feat_df = pd.DataFrame({'_ts': df['TS'].values, 'RET_1': df['RET_1'].values,
                            'ret_mean_5': feat['ret_mean_5'].values,
                            'ret_mean_20': feat['ret_mean_20'].values,
                            'ret_std_20': feat['ret_std_20'].values,
                            'ALLOCATION': df['ALLOCATION'].values})

    ts_stats = feat_df.groupby('_ts').agg(
        mkt_avg_ret_1=('RET_1', 'mean'),
        mkt_std_ret_1=('RET_1', 'std'),
        mkt_median_ret_1=('RET_1', 'median'),
        mkt_pos_ratio=('RET_1', lambda x: (x > 0).mean()),
        mkt_avg_5=('ret_mean_5', 'mean'),
        mkt_avg_20=('ret_mean_20', 'mean'),
        mkt_avg_std=('ret_std_20', 'mean'),
        mkt_n_allocs=('ALLOCATION', 'count')
    ).reset_index()

    feat_df2 = feat_df[['_ts']].merge(ts_stats, on='_ts', how='left')
    for c in ts_stats.columns:
        if c != '_ts':
            feat[c] = feat_df2[c].values

    feat['alloc_vs_mkt_1'] = df['RET_1'].values - feat['mkt_avg_ret_1'].values
    feat['alloc_vs_mkt_5'] = feat['ret_mean_5'].values - feat['mkt_avg_5'].values
    feat['alloc_vs_mkt_20'] = feat['ret_mean_20'].values - feat['mkt_avg_20'].values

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

    feat.drop(columns='_ts', inplace=True)
    return feat


# ============================================================
# 4. 時間序列 CV
# ============================================================
GAP_DAYS = 25

all_dates = sorted(train['TS'].unique())
n_dates = len(all_dates)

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
print(f'CV folds: {len(cv_splits)}')

# ============================================================
# 5. 訓練 + 比較
# ============================================================

# LightGBM 分類 (主模型，加 early stopping)
lgbm_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "seed": 42,
    "verbosity": -1,
    "learning_rate": 0.01,
    "max_depth": 4,
    "num_leaves": 15,
    "min_data_in_leaf": 300,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
}

# LightGBM 回歸
lgbm_reg_params = {
    "objective": "mse",
    "metric": "mse",
    "seed": 123,
    "verbosity": -1,
    "learning_rate": 0.01,
    "max_depth": 3,
    "num_leaves": 8,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
}

# 額外: 不同 seed 的 LightGBM 用於多樣性
lgbm_params_v2 = lgbm_params.copy()
lgbm_params_v2['seed'] = 777
lgbm_params_v2['feature_fraction'] = 0.5
lgbm_params_v2['max_depth'] = 3
lgbm_params_v2['num_leaves'] = 8

NUM_BOOST = 1500

results = {}
model_names = ['lgbm_cls', 'lgbm_cls_v2', 'lgbm_reg', 'ridge', 'ensemble_avg', 'ensemble_weighted']
for name in model_names:
    results[name] = []

# 存儲 OOF 預測用於 stacking
oof_preds = {}

alloc_stats_full = compute_alloc_stats(train)

print('\n開始訓練...\n')

test_pred_accum = {name: [] for name in model_names if name not in ['ensemble_avg', 'ensemble_weighted']}

for fold_i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'--- Fold {fold_i + 1}/{len(cv_splits)} ---')
    tr_mask = train['TS'].isin(set(tr_dates))
    va_mask = train['TS'].isin(set(va_dates))

    tr_data = train[tr_mask].copy()
    va_data = train[va_mask].copy()

    fold_alloc_stats = compute_alloc_stats(tr_data)

    X_tr = build_features_v2_fast(tr_data, alloc_stats=fold_alloc_stats)
    X_va = build_features_v2_fast(va_data, alloc_stats=fold_alloc_stats)

    feature_cols = list(X_tr.columns)
    X_tr_np = X_tr.fillna(0).values.astype(np.float32)
    X_va_np = X_va.fillna(0).values.astype(np.float32)
    y_tr_cls = tr_data['sign'].values
    y_va_cls = va_data['sign'].values
    y_tr_reg = tr_data['target'].values
    y_va_reg = va_data['target'].values

    # LightGBM 分類 (with early stopping)
    ds_tr = lgbm.Dataset(X_tr_np, label=y_tr_cls)
    ds_va = lgbm.Dataset(X_va_np, label=y_va_cls, reference=ds_tr)
    model_cls = lgbm.train(lgbm_params, ds_tr, num_boost_round=NUM_BOOST,
                           valid_sets=[ds_va],
                           callbacks=[lgbm.early_stopping(50, verbose=False)])
    pred_cls = model_cls.predict(X_va_np)
    acc_cls = accuracy_score(y_va_cls, (pred_cls > 0.5).astype(int))
    results['lgbm_cls'].append(acc_cls)
    best_iter_cls = model_cls.best_iteration
    print(f'  LGBM分類: {acc_cls:.4f} (best_iter={best_iter_cls})')

    # LightGBM 分類 v2 (不同 seed/params)
    ds_tr2 = lgbm.Dataset(X_tr_np, label=y_tr_cls)
    ds_va2 = lgbm.Dataset(X_va_np, label=y_va_cls, reference=ds_tr2)
    model_cls_v2 = lgbm.train(lgbm_params_v2, ds_tr2, num_boost_round=NUM_BOOST,
                               valid_sets=[ds_va2],
                               callbacks=[lgbm.early_stopping(50, verbose=False)])
    pred_cls_v2 = model_cls_v2.predict(X_va_np)
    acc_cls_v2 = accuracy_score(y_va_cls, (pred_cls_v2 > 0.5).astype(int))
    results['lgbm_cls_v2'].append(acc_cls_v2)
    print(f'  LGBM分類v2: {acc_cls_v2:.4f} (best_iter={model_cls_v2.best_iteration})')

    # LightGBM 回歸
    ds_tr_r = lgbm.Dataset(X_tr_np, label=y_tr_reg)
    ds_va_r = lgbm.Dataset(X_va_np, label=y_va_reg, reference=ds_tr_r)
    model_reg = lgbm.train(lgbm_reg_params, ds_tr_r, num_boost_round=NUM_BOOST,
                           valid_sets=[ds_va_r],
                           callbacks=[lgbm.early_stopping(50, verbose=False)])
    pred_reg = model_reg.predict(X_va_np)
    acc_reg = accuracy_score(y_va_cls, (pred_reg > 0).astype(int))
    results['lgbm_reg'].append(acc_reg)
    print(f'  LGBM回歸: {acc_reg:.4f} (best_iter={model_reg.best_iteration})')

    # Ridge
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_np, y_tr_reg)
    pred_ridge = ridge.predict(X_va_np)
    acc_ridge = accuracy_score(y_va_cls, (pred_ridge > 0).astype(int))
    results['ridge'].append(acc_ridge)
    print(f'  Ridge: {acc_ridge:.4f}')

    # 集成: 簡單平均
    pred_reg_prob = 1 / (1 + np.exp(-pred_reg * 500))
    pred_ridge_prob = 1 / (1 + np.exp(-pred_ridge * 500))
    pred_avg = (pred_cls + pred_cls_v2 + pred_reg_prob + pred_ridge_prob) / 4
    acc_avg = accuracy_score(y_va_cls, (pred_avg > 0.5).astype(int))
    results['ensemble_avg'].append(acc_avg)

    # 集成: 加權 (LGBM 分類權重更高)
    pred_weighted = pred_cls * 0.4 + pred_cls_v2 * 0.3 + pred_reg_prob * 0.2 + pred_ridge_prob * 0.1
    acc_weighted = accuracy_score(y_va_cls, (pred_weighted > 0.5).astype(int))
    results['ensemble_weighted'].append(acc_weighted)

    print(f'  集成平均: {acc_avg:.4f} | 集成加權: {acc_weighted:.4f}')

# ============================================================
# 6. CV 結果
# ============================================================
print('\n' + '=' * 60)
print('CV 結果彙整 (V2)')
print('=' * 60)
for name in model_names:
    scores = results[name]
    mean = np.mean(scores) * 100
    std = np.std(scores) * 100
    print(f'{name:20s}: {mean:.2f}% +/- {std:.2f}%')

# ============================================================
# 7. 最終模型 + 提交
# ============================================================
print('\n' + '=' * 60)
print('訓練最終模型')
print('=' * 60)

X_train_feat = build_features_v2_fast(train, alloc_stats=alloc_stats_full)
X_test_feat = build_features_v2_fast(X_test, alloc_stats=alloc_stats_full)

feature_cols = list(X_train_feat.columns)
X_tr_all = X_train_feat.fillna(0).values.astype(np.float32)
X_te_all = X_test_feat.fillna(0).values.astype(np.float32)
y_all_cls = train['sign'].values
y_all_reg = train['target'].values

print(f'特徵數: {len(feature_cols)}')

# 用 CV 最佳迭代次數的中位數
# 先訓練帶 validation 的最後一個 fold 來決定 best_iteration
tr_mask = train['TS'].isin(set(cv_splits[0][0]))
va_mask = train['TS'].isin(set(cv_splits[0][1]))
X_tr_last = X_train_feat[tr_mask].fillna(0).values.astype(np.float32)
X_va_last = X_train_feat[va_mask].fillna(0).values.astype(np.float32)
y_tr_last = train[tr_mask]['sign'].values
y_va_last = train[va_mask]['sign'].values

ds_tr_final = lgbm.Dataset(X_tr_last, label=y_tr_last)
ds_va_final = lgbm.Dataset(X_va_last, label=y_va_last, reference=ds_tr_final)
probe_model = lgbm.train(lgbm_params, ds_tr_final, num_boost_round=NUM_BOOST,
                         valid_sets=[ds_va_final],
                         callbacks=[lgbm.early_stopping(50, verbose=False)])
best_iter = probe_model.best_iteration
print(f'Best iteration from probe: {best_iter}')

# 用固定迭代次數訓練多個模型
final_iters = best_iter

# 多 seed 集成
seeds = [42, 777, 2024, 12345, 99]
test_preds_all = []

for seed in seeds:
    params = lgbm_params.copy()
    params['seed'] = seed

    ds = lgbm.Dataset(X_tr_all, label=y_all_cls)
    model = lgbm.train(params, ds, num_boost_round=final_iters)
    pred = model.predict(X_te_all)
    test_preds_all.append(pred)
    print(f'  Seed {seed}: 正比例 = {(pred > 0.5).mean():.4f}')

# 回歸模型
ds_reg = lgbm.Dataset(X_tr_all, label=y_all_reg)
ds_va_reg = lgbm.Dataset(X_va_last, label=train[va_mask]['target'].values, reference=ds_reg)

probe_reg = lgbm.train(lgbm_reg_params, lgbm.Dataset(X_tr_last, label=train[tr_mask]['target'].values),
                       num_boost_round=NUM_BOOST,
                       valid_sets=[lgbm.Dataset(X_va_last, label=train[va_mask]['target'].values)],
                       callbacks=[lgbm.early_stopping(50, verbose=False)])
best_iter_reg = probe_reg.best_iteration
print(f'Regression best iteration: {best_iter_reg}')

model_reg_final = lgbm.train(lgbm_reg_params, lgbm.Dataset(X_tr_all, label=y_all_reg),
                             num_boost_round=best_iter_reg)
test_pred_reg = model_reg_final.predict(X_te_all)
test_pred_reg_prob = 1 / (1 + np.exp(-test_pred_reg * 500))

# Ridge
ridge_final = Ridge(alpha=10.0)
ridge_final.fit(X_tr_all, y_all_reg)
test_pred_ridge = ridge_final.predict(X_te_all)
test_pred_ridge_prob = 1 / (1 + np.exp(-test_pred_ridge * 500))

# ======== 各種集成 ========

# A: 純 LGBM 分類多 seed 平均
test_cls_avg = np.mean(test_preds_all, axis=0)

# B: LGBM 分類 + 回歸 + Ridge
test_full_avg = (test_cls_avg * 0.6 + test_pred_reg_prob * 0.25 + test_pred_ridge_prob * 0.15)

# C: 純 LGBM 分類 (single best seed)
test_single = test_preds_all[0]

# Feature importance
print('\n--- Feature Importance (Top 20) ---')
importance = model.feature_importance(importance_type='gain')
feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False)
for name, val in feat_imp.head(20).items():
    print(f'  {name:25s}: {val:.1f}')

# 產生提交檔
submissions = {
    'submission_v2_cls_multi_seed.csv': (test_cls_avg > 0.5).astype(int),
    'submission_v2_full_ensemble.csv': (test_full_avg > 0.5).astype(int),
    'submission_v2_single.csv': (test_single > 0.5).astype(int),
}

for fname, preds in submissions.items():
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    print(f'\n已產生: {fname} (正比例: {preds.mean():.4f})')

print('\n' + '=' * 60)
print('完成！')
print('=' * 60)
