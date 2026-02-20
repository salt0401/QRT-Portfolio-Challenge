"""
Challenge 167: V3 模型
重點: cross-sectional rank + 閾值優化 + 移除過擬合特徵 + XGBoost 集成
"""
import pandas as pd
import numpy as np
import lightgbm as lgbm
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')

# ============================================================
# 1. 載入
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

# ============================================================
# 2. V3 特徵工程
# ============================================================
print('建構 V3 特徵...')

def compute_alloc_stats(df):
    return df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'),
        mean_ret=('target', 'mean'),
        std_ret=('target', 'std'),
        count=('target', 'size')
    )

def compute_group_stats(df):
    return df.groupby('GROUP').agg(
        grp_win_rate=('sign', 'mean'),
        grp_mean_ret=('target', 'mean'),
        grp_std_ret=('target', 'std'),
    )

def build_features_v3(df, alloc_stats=None, group_stats=None):
    feat = pd.DataFrame(index=df.index)
    ret_arr = df[ret_cols].values

    # ======== RET 基礎 ========
    for i in [1, 2, 3]:
        feat[f'ret_{i}'] = df[f'RET_{i}'].values

    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = np.nanmean(ret_arr[:, :w], axis=1)

    for w in [5, 20]:
        feat[f'ret_std_{w}'] = np.nanstd(ret_arr[:, :w], axis=1, ddof=1)

    feat['ret_sum_5'] = np.nansum(ret_arr[:, :5], axis=1)
    feat['ret_sum_20'] = np.nansum(ret_arr, axis=1)

    # ======== 高階統計 ========
    ret_df = df[ret_cols]
    feat['ret_skew'] = ret_df.skew(axis=1).values
    feat['ret_kurtosis'] = ret_df.kurtosis(axis=1).values
    feat['ret_max'] = np.nanmax(ret_arr, axis=1)
    feat['ret_min'] = np.nanmin(ret_arr, axis=1)
    feat['ret_range'] = feat['ret_max'].values - feat['ret_min'].values

    feat['sharpe_5'] = feat['ret_mean_5'].values / (feat['ret_std_5'].values + 1e-8)
    feat['sharpe_20'] = feat['ret_mean_20'].values / (feat['ret_std_20'].values + 1e-8)

    # ======== 動量 ========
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

    # ======== SIGNED_VOLUME (精簡) ========
    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]
    feat['vol_mean'] = np.nanmean(df[safe_vol].values, axis=1)
    feat['vol_mean_5'] = np.nanmean(df[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].values, axis=1)

    # ======== TURNOVER ========
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER'].values
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'].values)

    # ======== GROUP ========
    feat['group'] = df['GROUP'].values

    # ======== 跨配置特徵 (市場日效應) ========
    # 用 TS 做 groupby
    ts = df['TS'].values
    feat['_ts'] = ts

    helper = pd.DataFrame({
        '_ts': ts,
        'RET_1': df['RET_1'].values,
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

    # 配置 vs 市場 (相對強弱)
    feat['alloc_vs_mkt_1'] = df['RET_1'].values - feat['mkt_avg_ret_1'].values
    feat['alloc_vs_mkt_5'] = feat['ret_mean_5'].values - feat['mkt_avg_5'].values
    feat['alloc_vs_mkt_20'] = feat['ret_mean_20'].values - feat['mkt_avg_20'].values

    # ======== 新增: Cross-sectional RANK ========
    # 同一天內，將關鍵特徵轉成百分位排名 (0~1)
    rank_helper = pd.DataFrame({
        '_ts': ts,
        'RET_1': df['RET_1'].values,
        'ret_mean_5': feat['ret_mean_5'].values,
        'ret_sum_20': feat['ret_sum_20'].values,
        'ret_std_20': feat['ret_std_20'].values,
        'turnover': df['MEDIAN_DAILY_TURNOVER'].values,
    })

    for col in ['RET_1', 'ret_mean_5', 'ret_sum_20', 'ret_std_20', 'turnover']:
        rank_helper[f'rank_{col}'] = rank_helper.groupby('_ts')[col].rank(pct=True)
        feat[f'rank_{col}'] = rank_helper[f'rank_{col}'].values

    # Cross-sectional z-score for RET_1
    feat['zscore_ret_1'] = (df['RET_1'].values - feat['mkt_avg_ret_1'].values) / (feat['mkt_std_ret_1'].values + 1e-8)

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

    # ======== GROUP 歷史統計 ========
    if group_stats is not None:
        grp_map = df['GROUP']
        feat['grp_win_rate'] = grp_map.map(group_stats['grp_win_rate']).values
        feat['grp_mean_ret'] = grp_map.map(group_stats['grp_mean_ret']).values

    # 注意: 不用 mkt_n_allocs (可能洩漏日期信息導致過擬合)
    feat.drop(columns='_ts', inplace=True)
    return feat


# ============================================================
# 3. CV 框架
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
print(f'CV folds: {len(cv_splits)}')

# ============================================================
# 4. 模型參數
# ============================================================

# LightGBM 分類 - 主力
lgbm_params_a = {
    "objective": "binary", "metric": "binary_logloss",
    "seed": 42, "verbosity": -1,
    "learning_rate": 0.01, "max_depth": 4, "num_leaves": 15,
    "min_data_in_leaf": 300, "feature_fraction": 0.6,
    "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0,
}

# LightGBM 分類 - 變體 (更淺，更強正則)
lgbm_params_b = {
    "objective": "binary", "metric": "binary_logloss",
    "seed": 777, "verbosity": -1,
    "learning_rate": 0.008, "max_depth": 3, "num_leaves": 8,
    "min_data_in_leaf": 800, "feature_fraction": 0.5,
    "bagging_fraction": 0.7, "bagging_freq": 5,
    "lambda_l1": 0.5, "lambda_l2": 2.0,
}

# LightGBM 回歸
lgbm_params_reg = {
    "objective": "mse", "metric": "mse",
    "seed": 2024, "verbosity": -1,
    "learning_rate": 0.01, "max_depth": 3, "num_leaves": 8,
    "min_data_in_leaf": 500, "feature_fraction": 0.6,
    "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 1.0,
}

NUM_BOOST = 2000

# ============================================================
# 5. CV 訓練
# ============================================================
results = {k: [] for k in ['lgbm_a', 'lgbm_b', 'lgbm_reg', 'ridge',
                            'ens_avg', 'ens_w', 'ens_best_thresh']}

alloc_stats_full = compute_alloc_stats(train)
group_stats_full = compute_group_stats(train)

print('\n開始 CV 訓練...\n')

best_iters = {'a': [], 'b': [], 'reg': []}

for fold_i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'--- Fold {fold_i+1}/{len(cv_splits)} ---')

    tr_mask = train['TS'].isin(set(tr_dates))
    va_mask = train['TS'].isin(set(va_dates))
    tr_data = train[tr_mask]
    va_data = train[va_mask]

    fold_alloc = compute_alloc_stats(tr_data)
    fold_group = compute_group_stats(tr_data)

    X_tr = build_features_v3(tr_data, fold_alloc, fold_group).fillna(0).astype(np.float32)
    X_va = build_features_v3(va_data, fold_alloc, fold_group).fillna(0).astype(np.float32)

    if fold_i == 0:
        feature_cols = list(X_tr.columns)
        print(f'特徵數: {len(feature_cols)}')

    y_tr_cls = tr_data['sign'].values
    y_va_cls = va_data['sign'].values
    y_tr_reg = tr_data['target'].values

    X_tr_np = X_tr.values
    X_va_np = X_va.values

    # LGBM A
    ds = lgbm.Dataset(X_tr_np, label=y_tr_cls)
    ds_v = lgbm.Dataset(X_va_np, label=y_va_cls, reference=ds)
    m_a = lgbm.train(lgbm_params_a, ds, NUM_BOOST, valid_sets=[ds_v],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_a = m_a.predict(X_va_np)
    best_iters['a'].append(m_a.best_iteration)

    # LGBM B
    ds2 = lgbm.Dataset(X_tr_np, label=y_tr_cls)
    ds_v2 = lgbm.Dataset(X_va_np, label=y_va_cls, reference=ds2)
    m_b = lgbm.train(lgbm_params_b, ds2, NUM_BOOST, valid_sets=[ds_v2],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_b = m_b.predict(X_va_np)
    best_iters['b'].append(m_b.best_iteration)

    # LGBM Reg
    ds_r = lgbm.Dataset(X_tr_np, label=y_tr_reg)
    ds_vr = lgbm.Dataset(X_va_np, label=va_data['target'].values, reference=ds_r)
    m_r = lgbm.train(lgbm_params_reg, ds_r, NUM_BOOST, valid_sets=[ds_vr],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    p_r = m_r.predict(X_va_np)
    p_r_prob = 1 / (1 + np.exp(-p_r * 500))
    best_iters['reg'].append(m_r.best_iteration)

    # Ridge
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_np, y_tr_reg)
    p_ridge = ridge.predict(X_va_np)
    p_ridge_prob = 1 / (1 + np.exp(-p_ridge * 500))

    # 各模型 accuracy
    acc_a = accuracy_score(y_va_cls, (p_a > 0.5).astype(int))
    acc_b = accuracy_score(y_va_cls, (p_b > 0.5).astype(int))
    acc_r = accuracy_score(y_va_cls, (p_r > 0).astype(int))
    acc_ridge = accuracy_score(y_va_cls, (p_ridge > 0).astype(int))

    results['lgbm_a'].append(acc_a)
    results['lgbm_b'].append(acc_b)
    results['lgbm_reg'].append(acc_r)
    results['ridge'].append(acc_ridge)

    # 集成
    ens_avg = (p_a + p_b + p_r_prob + p_ridge_prob) / 4
    acc_avg = accuracy_score(y_va_cls, (ens_avg > 0.5).astype(int))
    results['ens_avg'].append(acc_avg)

    ens_w = p_a * 0.35 + p_b * 0.30 + p_r_prob * 0.20 + p_ridge_prob * 0.15
    acc_w = accuracy_score(y_va_cls, (ens_w > 0.5).astype(int))
    results['ens_w'].append(acc_w)

    # 閾值優化: 在集成上搜尋最佳閾值
    best_thresh = 0.5
    best_acc = acc_w
    for thresh in np.arange(0.45, 0.56, 0.005):
        acc_t = accuracy_score(y_va_cls, (ens_w > thresh).astype(int))
        if acc_t > best_acc:
            best_acc = acc_t
            best_thresh = thresh
    results['ens_best_thresh'].append(best_acc)

    print(f'  A: {acc_a:.4f}({m_a.best_iteration}) | B: {acc_b:.4f}({m_b.best_iteration}) | '
          f'Reg: {acc_r:.4f}({m_r.best_iteration}) | Ridge: {acc_ridge:.4f}')
    print(f'  Ens_avg: {acc_avg:.4f} | Ens_w: {acc_w:.4f} | '
          f'Best_thresh: {best_acc:.4f} (t={best_thresh:.3f})')

# ============================================================
# 6. CV 結果
# ============================================================
print('\n' + '=' * 60)
print('CV 結果 (V3)')
print('=' * 60)
for name, scores in results.items():
    m = np.mean(scores) * 100
    s = np.std(scores) * 100
    print(f'{name:20s}: {m:.2f}% +/- {s:.2f}%')

print(f'\nBest iterations - A: {best_iters["a"]}, B: {best_iters["b"]}, Reg: {best_iters["reg"]}')

# ============================================================
# 7. 最終模型
# ============================================================
print('\n' + '=' * 60)
print('訓練最終模型')
print('=' * 60)

X_train_feat = build_features_v3(train, alloc_stats_full, group_stats_full).fillna(0).astype(np.float32)
X_test_feat = build_features_v3(X_test, alloc_stats_full, group_stats_full).fillna(0).astype(np.float32)

feature_cols = list(X_train_feat.columns)
X_tr_all = X_train_feat.values
X_te_all = X_test_feat.values
y_cls = train['sign'].values
y_reg = train['target'].values

print(f'特徵數: {len(feature_cols)}')

# 使用 CV 最佳迭代次數的中位數
iter_a = int(np.median(best_iters['a']))
iter_b = int(np.median(best_iters['b']))
iter_reg = int(np.median(best_iters['reg']))
print(f'Iterations - A: {iter_a}, B: {iter_b}, Reg: {iter_reg}')

# 多 seed 訓練 LGBM A
seeds_a = [42, 777, 2024, 12345, 99, 314, 628]
preds_a = []
for seed in seeds_a:
    p = lgbm_params_a.copy()
    p['seed'] = seed
    m = lgbm.train(p, lgbm.Dataset(X_tr_all, label=y_cls), num_boost_round=iter_a)
    preds_a.append(m.predict(X_te_all))
    print(f'  A seed={seed}: pos_rate={( preds_a[-1] > 0.5).mean():.4f}')
pred_a_avg = np.mean(preds_a, axis=0)

# 多 seed LGBM B
seeds_b = [42, 777, 2024, 12345, 99]
preds_b = []
for seed in seeds_b:
    p = lgbm_params_b.copy()
    p['seed'] = seed
    m = lgbm.train(p, lgbm.Dataset(X_tr_all, label=y_cls), num_boost_round=iter_b)
    preds_b.append(m.predict(X_te_all))
pred_b_avg = np.mean(preds_b, axis=0)

# LGBM Reg
m_reg = lgbm.train(lgbm_params_reg, lgbm.Dataset(X_tr_all, label=y_reg), num_boost_round=iter_reg)
pred_reg = m_reg.predict(X_te_all)
pred_reg_prob = 1 / (1 + np.exp(-pred_reg * 500))

# Ridge
ridge = Ridge(alpha=10.0)
ridge.fit(X_tr_all, y_reg)
pred_ridge = ridge.predict(X_te_all)
pred_ridge_prob = 1 / (1 + np.exp(-pred_ridge * 500))

# Feature importance
print('\n--- Feature Importance (Top 20) ---')
last_model = lgbm.train(lgbm_params_a, lgbm.Dataset(X_tr_all, label=y_cls), num_boost_round=iter_a)
imp = pd.Series(last_model.feature_importance(importance_type='gain'), index=feature_cols)
imp = imp.sort_values(ascending=False)
for name, val in imp.head(20).items():
    print(f'  {name:25s}: {val:.1f}')

# ======== 產生提交 ========
# 方案 1: 純 LGBM A 多 seed
sub1 = (pred_a_avg > 0.5).astype(int)

# 方案 2: A + B 混合
sub2 = ((pred_a_avg * 0.6 + pred_b_avg * 0.4) > 0.5).astype(int)

# 方案 3: 全集成 (A + B + Reg + Ridge)
ens_full = pred_a_avg * 0.35 + pred_b_avg * 0.30 + pred_reg_prob * 0.20 + pred_ridge_prob * 0.15
sub3 = (ens_full > 0.5).astype(int)

# 方案 4: 全集成 + 閾值調整 (略微降低閾值)
sub4 = (ens_full > 0.49).astype(int)

# 方案 5: 全集成 + 閾值調整 (略微升高閾值)
sub5 = (ens_full > 0.51).astype(int)

submissions = {
    'submission_v3_a_multi.csv': sub1,
    'submission_v3_ab_mix.csv': sub2,
    'submission_v3_full_ens.csv': sub3,
    'submission_v3_ens_thresh49.csv': sub4,
    'submission_v3_ens_thresh51.csv': sub5,
}

for fname, preds in submissions.items():
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    print(f'{fname}: pos_rate={preds.mean():.4f}')

print('\n完成！')
