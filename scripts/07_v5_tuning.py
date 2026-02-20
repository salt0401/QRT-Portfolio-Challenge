"""
V5: 三個方向全部嘗試，基於 V2 特徵集
A) 超參數精調
B) 多樣集成 (不同結構/params)
C) Per-GROUP 模型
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
# 1. 載入 + V2 特徵 (我們最好的特徵集)
# ============================================================
print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission_SpGVFuH.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)
ret_cols = [f'RET_{i}' for i in range(1, 21)]

def compute_alloc_stats(df):
    return df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'),
        mean_ret=('target', 'mean'),
        std_ret=('target', 'std'),
        count=('target', 'size')
    )

def compute_streak(df):
    ret_arr = df[ret_cols].values
    signs = (ret_arr > 0)
    first_sign = signs[:, 0]
    streak = np.ones(len(df))
    for d in range(1, 20):
        streak[(signs[:, d] == first_sign) & (streak == d)] += 1
    streak[~first_sign] *= -1
    return streak

def build_features_v2(df, alloc_stats=None):
    """V2 特徵集 (公開 0.5159 的版本)"""
    feat = pd.DataFrame(index=df.index)
    ret_arr = df[ret_cols].values

    for i in [1, 2, 3, 4, 5]:
        feat[f'ret_{i}'] = df[f'RET_{i}'].values
    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = np.nanmean(ret_arr[:, :w], axis=1)
    for w in [5, 10, 20]:
        feat[f'ret_std_{w}'] = np.nanstd(ret_arr[:, :w], axis=1, ddof=1)
    feat['ret_sum_5'] = np.nansum(ret_arr[:, :5], axis=1)
    feat['ret_sum_20'] = np.nansum(ret_arr, axis=1)

    ret_df = df[ret_cols]
    feat['ret_skew'] = ret_df.skew(axis=1).values
    feat['ret_kurtosis'] = ret_df.kurtosis(axis=1).values
    feat['ret_max'] = np.nanmax(ret_arr, axis=1)
    feat['ret_min'] = np.nanmin(ret_arr, axis=1)
    feat['ret_range'] = feat['ret_max'].values - feat['ret_min'].values
    feat['sharpe_5'] = feat['ret_mean_5'].values / (feat['ret_std_5'].values + 1e-8)
    feat['sharpe_20'] = feat['ret_mean_20'].values / (feat['ret_std_20'].values + 1e-8)

    pos_mask = (ret_arr > 0)
    feat['pos_day_ratio'] = np.nansum(pos_mask, axis=1) / 20
    feat['pos_day_5'] = np.nansum(pos_mask[:, :5], axis=1) / 5
    feat['momentum_5v15'] = feat['ret_mean_5'].values - np.nanmean(ret_arr[:, 5:], axis=1)
    feat['streak'] = compute_streak(df)
    feat['ret_1_sign'] = (df['RET_1'].values > 0).astype(int)
    feat['ret_1_abs'] = np.abs(df['RET_1'].values)

    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]
    feat['vol_mean'] = np.nanmean(df[safe_vol].values, axis=1)
    feat['vol_std'] = np.nanstd(df[safe_vol].values, axis=1, ddof=1)
    feat['vol_mean_5'] = np.nanmean(df[[f'SIGNED_VOLUME_{i}' for i in range(2, 7)]].values, axis=1)

    agree_count = np.zeros(len(df))
    for i in range(2, 21):
        r = df[f'RET_{i}'].values; v = df[f'SIGNED_VOLUME_{i}'].values
        valid = ~(np.isnan(r) | np.isnan(v))
        agree_count[valid] += ((r[valid] > 0) == (v[valid] > 0)).astype(float)
    feat['vol_ret_agreement'] = agree_count / 19

    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER'].values
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'].values)
    feat['group'] = df['GROUP'].values

    ts = df['TS'].values
    helper = pd.DataFrame({'_ts': ts, 'RET_1': df['RET_1'].values,
                           'ret_mean_5': feat['ret_mean_5'].values,
                           'ret_mean_20': feat['ret_mean_20'].values,
                           'ret_std_20': feat['ret_std_20'].values,
                           'ALLOCATION': df['ALLOCATION'].values})
    ts_agg = helper.groupby('_ts').agg(
        mkt_avg_ret_1=('RET_1', 'mean'), mkt_std_ret_1=('RET_1', 'std'),
        mkt_median_ret_1=('RET_1', 'median'),
        mkt_pos_ratio=('RET_1', lambda x: (x > 0).mean()),
        mkt_avg_5=('ret_mean_5', 'mean'), mkt_avg_20=('ret_mean_20', 'mean'),
        mkt_avg_std=('ret_std_20', 'mean'), mkt_n_allocs=('ALLOCATION', 'count')
    ).reset_index()
    merged = helper[['_ts']].merge(ts_agg, on='_ts', how='left')
    for c in ts_agg.columns:
        if c != '_ts':
            feat[c] = merged[c].values

    feat['alloc_vs_mkt_1'] = df['RET_1'].values - feat['mkt_avg_ret_1'].values
    feat['alloc_vs_mkt_5'] = feat['ret_mean_5'].values - feat['mkt_avg_5'].values
    feat['alloc_vs_mkt_20'] = feat['ret_mean_20'].values - feat['mkt_avg_20'].values

    if alloc_stats is not None:
        am = df['ALLOCATION']
        feat['alloc_win_rate'] = am.map(alloc_stats['win_rate']).values
        feat['alloc_mean_ret'] = am.map(alloc_stats['mean_ret']).values
        feat['alloc_std_ret'] = am.map(alloc_stats['std_ret']).values
        feat['alloc_sharpe'] = feat['alloc_mean_ret'] / (feat['alloc_std_ret'] + 1e-8)
        feat['alloc_count'] = am.map(alloc_stats['count']).values
        feat['alloc_pos_diff'] = feat['pos_day_ratio'] - feat['alloc_win_rate']
        feat['ret_vs_alloc_mean'] = df['RET_1'].values - feat['alloc_mean_ret']
        feat['ret_normalized'] = df['RET_1'].values / (feat['alloc_std_ret'] + 1e-8)

    return feat

# ============================================================
# 2. CV 框架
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
# 3. 超參數候選集 (方向 A: 精調)
# ============================================================
param_configs = {
    # V2 原始 (baseline)
    'v2_orig': {
        "objective": "binary", "metric": "binary_logloss",
        "verbosity": -1, "learning_rate": 0.01,
        "max_depth": 4, "num_leaves": 15,
        "min_data_in_leaf": 300, "feature_fraction": 0.6,
        "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l1": 0.1, "lambda_l2": 1.0,
    },
    # 更淺更保守
    'shallow': {
        "objective": "binary", "metric": "binary_logloss",
        "verbosity": -1, "learning_rate": 0.008,
        "max_depth": 3, "num_leaves": 8,
        "min_data_in_leaf": 800, "feature_fraction": 0.5,
        "bagging_fraction": 0.7, "bagging_freq": 5,
        "lambda_l1": 0.5, "lambda_l2": 2.0,
    },
    # 更深但強正則
    'deep_reg': {
        "objective": "binary", "metric": "binary_logloss",
        "verbosity": -1, "learning_rate": 0.01,
        "max_depth": 5, "num_leaves": 20,
        "min_data_in_leaf": 500, "feature_fraction": 0.5,
        "bagging_fraction": 0.75, "bagging_freq": 3,
        "lambda_l1": 0.3, "lambda_l2": 3.0,
    },
    # 極淺 (接近線性)
    'ultra_shallow': {
        "objective": "binary", "metric": "binary_logloss",
        "verbosity": -1, "learning_rate": 0.005,
        "max_depth": 2, "num_leaves": 4,
        "min_data_in_leaf": 1500, "feature_fraction": 0.4,
        "bagging_fraction": 0.6, "bagging_freq": 5,
        "lambda_l1": 1.0, "lambda_l2": 5.0,
    },
    # 回歸版
    'regression': {
        "objective": "mse", "metric": "mse",
        "verbosity": -1, "learning_rate": 0.01,
        "max_depth": 3, "num_leaves": 8,
        "min_data_in_leaf": 500, "feature_fraction": 0.6,
        "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l1": 0.1, "lambda_l2": 1.0,
    },
    # dart (dropout)
    'dart': {
        "objective": "binary", "metric": "binary_logloss",
        "boosting_type": "dart", "drop_rate": 0.1,
        "verbosity": -1, "learning_rate": 0.02,
        "max_depth": 3, "num_leaves": 8,
        "min_data_in_leaf": 500, "feature_fraction": 0.6,
        "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l1": 0.1, "lambda_l2": 1.0,
    },
}

NUM_BOOST = 2000

# ============================================================
# 4. 全部跑一遍 CV
# ============================================================
alloc_stats_full = compute_alloc_stats(train)

print('\n' + '=' * 60)
print('方向 A + B: 超參數精調 + 多樣集成')
print('=' * 60)

all_results = {name: [] for name in param_configs}
all_results['ridge'] = []
all_results['per_group'] = []
best_iters_all = {name: [] for name in param_configs}

for fold_i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'\n--- Fold {fold_i+1}/{len(cv_splits)} ---')
    tr_mask = train['TS'].isin(set(tr_dates))
    va_mask = train['TS'].isin(set(va_dates))
    tr_data = train[tr_mask]
    va_data = train[va_mask]

    fold_alloc = compute_alloc_stats(tr_data)
    X_tr = build_features_v2(tr_data, fold_alloc).fillna(0).astype(np.float32)
    X_va = build_features_v2(va_data, fold_alloc).fillna(0).astype(np.float32)

    if fold_i == 0:
        feature_cols = list(X_tr.columns)
        print(f'特徵數: {len(feature_cols)}')

    y_tr_cls = tr_data['sign'].values
    y_va_cls = va_data['sign'].values
    y_tr_reg = tr_data['target'].values

    preds_fold = {}

    # --- A+B: 所有 LightGBM 參數配置 ---
    for name, params in param_configs.items():
        p = params.copy()
        p['seed'] = 42
        is_reg = (p.get('objective') == 'mse')

        ds = lgbm.Dataset(X_tr.values, label=y_tr_reg if is_reg else y_tr_cls)
        if is_reg:
            ds_v = lgbm.Dataset(X_va.values, label=va_data['target'].values, reference=ds)
        else:
            ds_v = lgbm.Dataset(X_va.values, label=y_va_cls, reference=ds)

        m = lgbm.train(p, ds, NUM_BOOST, valid_sets=[ds_v],
                       callbacks=[lgbm.early_stopping(50, verbose=False)])

        pred = m.predict(X_va.values)
        best_iters_all[name].append(m.best_iteration)

        if is_reg:
            acc = accuracy_score(y_va_cls, (pred > 0).astype(int))
            preds_fold[name] = 1 / (1 + np.exp(-pred * 500))
        else:
            acc = accuracy_score(y_va_cls, (pred > 0.5).astype(int))
            preds_fold[name] = pred

        all_results[name].append(acc)

    # --- Ridge ---
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr.values, y_tr_reg)
    pred_ridge = ridge.predict(X_va.values)
    acc_ridge = accuracy_score(y_va_cls, (pred_ridge > 0).astype(int))
    all_results['ridge'].append(acc_ridge)
    preds_fold['ridge'] = 1 / (1 + np.exp(-pred_ridge * 500))

    # --- C: Per-GROUP 模型 ---
    pred_per_group = np.zeros(len(X_va))
    groups = tr_data['GROUP'].unique()

    for grp in groups:
        tr_grp_mask = tr_data['GROUP'].values == grp
        va_grp_mask = va_data['GROUP'].values == grp

        if va_grp_mask.sum() == 0:
            continue

        X_tr_g = X_tr.values[tr_grp_mask]
        y_tr_g = y_tr_cls[tr_grp_mask]
        X_va_g = X_va.values[va_grp_mask]

        ds_g = lgbm.Dataset(X_tr_g, label=y_tr_g)
        ds_vg = lgbm.Dataset(X_va_g, label=y_va_cls[va_grp_mask], reference=ds_g)

        p_g = param_configs['v2_orig'].copy()
        p_g['seed'] = 42
        p_g['min_data_in_leaf'] = 200

        m_g = lgbm.train(p_g, ds_g, NUM_BOOST, valid_sets=[ds_vg],
                         callbacks=[lgbm.early_stopping(50, verbose=False)])
        pred_per_group[va_grp_mask] = m_g.predict(X_va_g)

    acc_pg = accuracy_score(y_va_cls, (pred_per_group > 0.5).astype(int))
    all_results['per_group'].append(acc_pg)
    preds_fold['per_group'] = pred_per_group

    # --- 打印單 fold 結果 ---
    line = '  '.join([f'{n}: {all_results[n][-1]:.4f}' for n in list(param_configs.keys())[:4]])
    print(f'  {line}')
    line2 = '  '.join([f'{n}: {all_results[n][-1]:.4f}' for n in list(param_configs.keys())[4:]])
    print(f'  {line2}  ridge: {acc_ridge:.4f}  per_group: {acc_pg:.4f}')

# ============================================================
# 5. CV 結果比較
# ============================================================
print('\n' + '=' * 60)
print('全部 CV 結果比較')
print('=' * 60)

summary = []
for name in list(param_configs.keys()) + ['ridge', 'per_group']:
    scores = all_results[name]
    m = np.mean(scores) * 100
    s = np.std(scores) * 100
    summary.append((name, m, s))
    print(f'{name:18s}: {m:.2f}% +/- {s:.2f}%  {[f"{x:.4f}" for x in scores]}')

summary.sort(key=lambda x: -x[1])
print(f'\n排名:')
for rank, (name, m, s) in enumerate(summary, 1):
    print(f'  #{rank} {name:18s}: {m:.2f}%')

# ============================================================
# 6. 集成組合搜尋
# ============================================================
print('\n' + '=' * 60)
print('集成組合搜尋')
print('=' * 60)

# 用最後一個 fold 的預測做集成搜尋
# 重新跑一遍最後一個 fold，保存所有預測
tr_dates, va_dates = cv_splits[0]  # 最大的 fold
tr_mask = train['TS'].isin(set(tr_dates))
va_mask = train['TS'].isin(set(va_dates))
tr_data = train[tr_mask]
va_data = train[va_mask]

fold_alloc = compute_alloc_stats(tr_data)
X_tr = build_features_v2(tr_data, fold_alloc).fillna(0).astype(np.float32)
X_va = build_features_v2(va_data, fold_alloc).fillna(0).astype(np.float32)
y_va_cls = va_data['sign'].values
y_tr_cls = tr_data['sign'].values
y_tr_reg = tr_data['target'].values

ens_preds = {}
for name, params in param_configs.items():
    p = params.copy(); p['seed'] = 42
    is_reg = (p.get('objective') == 'mse')
    ds = lgbm.Dataset(X_tr.values, label=y_tr_reg if is_reg else y_tr_cls)
    ds_v = lgbm.Dataset(X_va.values,
                        label=va_data['target'].values if is_reg else y_va_cls,
                        reference=ds)
    m = lgbm.train(p, ds, NUM_BOOST, valid_sets=[ds_v],
                   callbacks=[lgbm.early_stopping(50, verbose=False)])
    pred = m.predict(X_va.values)
    if is_reg:
        ens_preds[name] = 1 / (1 + np.exp(-pred * 500))
    else:
        ens_preds[name] = pred

# Ridge
ridge = Ridge(alpha=10.0)
ridge.fit(X_tr.values, y_tr_reg)
pred_r = ridge.predict(X_va.values)
ens_preds['ridge'] = 1 / (1 + np.exp(-pred_r * 500))

# Per-group
pred_pg = np.zeros(len(X_va))
for grp in tr_data['GROUP'].unique():
    tr_g = tr_data['GROUP'].values == grp
    va_g = va_data['GROUP'].values == grp
    if va_g.sum() == 0: continue
    p_g = param_configs['v2_orig'].copy(); p_g['seed'] = 42; p_g['min_data_in_leaf'] = 200
    ds_g = lgbm.Dataset(X_tr.values[tr_g], label=y_tr_cls[tr_g])
    ds_vg = lgbm.Dataset(X_va.values[va_g], label=y_va_cls[va_g], reference=ds_g)
    m_g = lgbm.train(p_g, ds_g, NUM_BOOST, valid_sets=[ds_vg],
                     callbacks=[lgbm.early_stopping(50, verbose=False)])
    pred_pg[va_g] = m_g.predict(X_va.values[va_g])
ens_preds['per_group'] = pred_pg

# 嘗試不同集成組合
model_names = list(ens_preds.keys())
n_models = len(model_names)

print(f'\n可用模型: {model_names}')

# 暴力搜尋 top-3 組合的最佳權重
best_combos = []

# 嘗試 2-4 個模型的組合
from itertools import combinations

for n_combo in [2, 3, 4]:
    for combo in combinations(model_names, n_combo):
        # 均勻權重
        avg = np.mean([ens_preds[n] for n in combo], axis=0)
        acc = accuracy_score(y_va_cls, (avg > 0.5).astype(int))
        best_combos.append((combo, 'equal', acc))

        # 嘗試幾組權重 (只做粗搜尋)
        if n_combo == 2:
            for w1 in np.arange(0.3, 0.8, 0.1):
                w = [w1, 1 - w1]
                mix = sum(ens_preds[combo[i]] * w[i] for i in range(2))
                acc = accuracy_score(y_va_cls, (mix > 0.5).astype(int))
                best_combos.append((combo, f'{w[0]:.1f}/{w[1]:.1f}', acc))

        if n_combo == 3:
            for w1 in np.arange(0.2, 0.6, 0.1):
                for w2 in np.arange(0.2, 0.6, 0.1):
                    w3 = 1 - w1 - w2
                    if w3 < 0.1: continue
                    mix = ens_preds[combo[0]]*w1 + ens_preds[combo[1]]*w2 + ens_preds[combo[2]]*w3
                    acc = accuracy_score(y_va_cls, (mix > 0.5).astype(int))
                    best_combos.append((combo, f'{w1:.1f}/{w2:.1f}/{w3:.1f}', acc))

best_combos.sort(key=lambda x: -x[2])
print(f'\nTop 10 集成組合:')
for i, (combo, weights, acc) in enumerate(best_combos[:10]):
    print(f'  #{i+1} {acc:.4f}  {combo}  weights={weights}')

# ============================================================
# 7. 最終模型訓練 + 提交
# ============================================================
print('\n' + '=' * 60)
print('最終模型訓練')
print('=' * 60)

X_train_feat = build_features_v2(train, alloc_stats_full).fillna(0).astype(np.float32)
X_test_feat = build_features_v2(X_test, alloc_stats_full).fillna(0).astype(np.float32)

feature_cols = list(X_train_feat.columns)
X_tr_all = X_train_feat.values
X_te_all = X_test_feat.values
y_cls = train['sign'].values
y_reg = train['target'].values

# 取 top 模型的中位數 iterations
print('Best iterations per config:')
for name in param_configs:
    iters = best_iters_all[name]
    med = int(np.median(iters))
    print(f'  {name:18s}: median={med}  {iters}')

# --- 方案 1: V2 原始多 seed (復刻 0.5159 的方案) ---
iter_orig = int(np.median(best_iters_all['v2_orig']))
seeds = [42, 777, 2024, 12345, 99, 314, 628]
preds_orig = []
for seed in seeds:
    p = param_configs['v2_orig'].copy(); p['seed'] = seed
    m = lgbm.train(p, lgbm.Dataset(X_tr_all, label=y_cls), iter_orig)
    preds_orig.append(m.predict(X_te_all))
pred_orig = np.mean(preds_orig, axis=0)
print(f'\n方案1 (V2 orig multi-seed): pos_rate={( pred_orig > 0.5).mean():.4f}')

# --- 方案 2: 最佳單一配置多 seed ---
best_single = max(summary, key=lambda x: x[1])
best_name = best_single[0]
print(f'CV 最佳單一配置: {best_name} ({best_single[1]:.2f}%)')

if best_name in param_configs:
    iter_best = int(np.median(best_iters_all[best_name]))
    if iter_best == 0:
        iter_best = 300  # fallback for dart
    preds_best = []
    for seed in seeds:
        p = param_configs[best_name].copy(); p['seed'] = seed
        is_reg = p.get('objective') == 'mse'
        m = lgbm.train(p, lgbm.Dataset(X_tr_all, label=y_reg if is_reg else y_cls), iter_best)
        pred = m.predict(X_te_all)
        preds_best.append(1/(1+np.exp(-pred*500)) if is_reg else pred)
    pred_best_single = np.mean(preds_best, axis=0)
    print(f'方案2 ({best_name} multi-seed): pos_rate={(pred_best_single > 0.5).mean():.4f}')

# --- 方案 3: Top 集成組合 ---
top_combo = best_combos[0]
print(f'最佳集成: {top_combo[0]}, weights={top_combo[1]}, fold_acc={top_combo[2]:.4f}')

# 訓練集成中所有模型
test_preds_all = {}
for name in set(n for combo in best_combos[:3] for n in combo[0]):
    if name == 'ridge':
        ridge_f = Ridge(alpha=10.0)
        ridge_f.fit(X_tr_all, y_reg)
        pr = ridge_f.predict(X_te_all)
        test_preds_all['ridge'] = 1 / (1 + np.exp(-pr * 500))
    elif name == 'per_group':
        pred_pg_test = np.zeros(len(X_te_all))
        for grp in train['GROUP'].unique():
            tr_g = train['GROUP'].values == grp
            te_g = X_test['GROUP'].values == grp
            if te_g.sum() == 0: continue
            p_g = param_configs['v2_orig'].copy(); p_g['seed'] = 42; p_g['min_data_in_leaf'] = 200
            iter_g = iter_orig
            m_g = lgbm.train(p_g, lgbm.Dataset(X_tr_all[tr_g], label=y_cls[tr_g]), iter_g)
            pred_pg_test[te_g] = m_g.predict(X_te_all[te_g])
        test_preds_all['per_group'] = pred_pg_test
    elif name in param_configs:
        itr = int(np.median(best_iters_all[name]))
        if itr == 0:
            itr = 300  # fallback for dart
        preds_m = []
        for seed in seeds:
            p = param_configs[name].copy(); p['seed'] = seed
            is_reg = p.get('objective') == 'mse'
            m = lgbm.train(p, lgbm.Dataset(X_tr_all, label=y_reg if is_reg else y_cls), itr)
            pred = m.predict(X_te_all)
            preds_m.append(1/(1+np.exp(-pred*500)) if is_reg else pred)
        test_preds_all[name] = np.mean(preds_m, axis=0)

# 組合 top-1
combo1, w1, _ = best_combos[0]
if '/' in str(w1):
    weights = [float(x) for x in w1.split('/')]
    pred_combo1 = sum(test_preds_all[combo1[i]] * weights[i] for i in range(len(combo1)))
else:
    pred_combo1 = np.mean([test_preds_all[n] for n in combo1], axis=0)
print(f'方案3 (top combo): pos_rate={(pred_combo1 > 0.5).mean():.4f}')

# --- 方案 4: 全模型大集成 ---
all_test_preds = [test_preds_all[n] for n in test_preds_all]
pred_mega = np.mean(all_test_preds, axis=0)
print(f'方案4 (mega ensemble): pos_rate={(pred_mega > 0.5).mean():.4f}')

# --- 方案 5: 只混合 top-3 配置 ---
top3 = [s[0] for s in summary[:3] if s[0] in test_preds_all]
pred_top3 = np.mean([test_preds_all[n] for n in top3], axis=0)
print(f'方案5 (top3 avg: {top3}): pos_rate={(pred_top3 > 0.5).mean():.4f}')

# 儲存
submissions = {
    'submission_v5_orig_multi.csv': (pred_orig > 0.5).astype(int),
    'submission_v5_top_combo.csv': (pred_combo1 > 0.5).astype(int),
    'submission_v5_mega_ens.csv': (pred_mega > 0.5).astype(int),
    'submission_v5_top3_avg.csv': (pred_top3 > 0.5).astype(int),
}

if best_name in param_configs:
    submissions['submission_v5_best_single.csv'] = (pred_best_single > 0.5).astype(int)

for fname, preds in submissions.items():
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    print(f'\n{fname}: pos_rate={preds.mean():.4f}')

print('\n' + '=' * 60)
print('完成！')
print('=' * 60)
