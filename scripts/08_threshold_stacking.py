"""
08: 閾值調整 + Stacking

Part 1: 測試集 Regime 估計
  - 訓練集: per-day aggregate features → actual positive ratio
  - 測試集: per-day aggregate features → estimated positive ratio
  - 貝氏結合: prior (訓練集) + evidence (regime estimate)

Part 2: CV + OOF 收集
  - 8-fold time-series CV (25-day gap)
  - 3 base models: LGBM cls, LGBM reg, Ridge
  - 閾值搜尋 + quantile matching 比較

Part 3: Stacking
  - Meta-learner (Logistic Regression) on OOF predictions

Part 4: 提交檔產生
  - 6 種方法: 固定閾值, quantile(prior), quantile(regime),
    per-day regime, stacking, stacking+regime
"""
import pandas as pd
import numpy as np
import lightgbm as lgbm
from sklearn.linear_model import Ridge, LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import accuracy_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(r'C:\Users\owen3\OneDrive\Desktop\Project\QRT Portfolio challenge')
DATA_DIR = BASE_DIR / 'data'
SUB_DIR = BASE_DIR / 'submissions'

print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission_SpGVFuH.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)
ret_cols = [f'RET_{i}' for i in range(1, 21)]

# ================================================================
# 特徵建構 (V2)
# ================================================================
def compute_alloc_stats(df):
    return df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'), mean_ret=('target', 'mean'),
        std_ret=('target', 'std'), count=('target', 'size'))

def build_features_v2(df, alloc_stats=None):
    feat = pd.DataFrame(index=df.index)
    ret_arr = df[ret_cols].values
    for i in [1,2,3,4,5]:
        feat[f'ret_{i}'] = df[f'RET_{i}'].values
    for w in [3,5,10,20]:
        feat[f'ret_mean_{w}'] = np.nanmean(ret_arr[:,:w], axis=1)
    for w in [5,10,20]:
        feat[f'ret_std_{w}'] = np.nanstd(ret_arr[:,:w], axis=1, ddof=1)
    feat['ret_sum_5'] = np.nansum(ret_arr[:,:5], axis=1)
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
    feat['pos_day_5'] = np.nansum(pos_mask[:,:5], axis=1) / 5
    feat['momentum_5v15'] = feat['ret_mean_5'].values - np.nanmean(ret_arr[:,5:], axis=1)
    signs = (ret_arr > 0); first_sign = signs[:,0]
    streak = np.ones(len(df))
    for d in range(1,20):
        streak[(signs[:,d]==first_sign)&(streak==d)] += 1
    streak[~first_sign] *= -1
    feat['streak'] = streak
    feat['ret_1_sign'] = (df['RET_1'].values > 0).astype(int)
    feat['ret_1_abs'] = np.abs(df['RET_1'].values)
    safe_vol = [f'SIGNED_VOLUME_{i}' for i in range(2,21)]
    feat['vol_mean'] = np.nanmean(df[safe_vol].values, axis=1)
    feat['vol_std'] = np.nanstd(df[safe_vol].values, axis=1, ddof=1)
    feat['vol_mean_5'] = np.nanmean(df[[f'SIGNED_VOLUME_{i}' for i in range(2,7)]].values, axis=1)
    agree = np.zeros(len(df))
    for i in range(2,21):
        r=df[f'RET_{i}'].values; v=df[f'SIGNED_VOLUME_{i}'].values
        ok=~(np.isnan(r)|np.isnan(v)); agree[ok]+=((r[ok]>0)==(v[ok]>0)).astype(float)
    feat['vol_ret_agreement'] = agree / 19
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER'].values
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'].values)
    feat['group'] = df['GROUP'].values
    ts = df['TS'].values
    h = pd.DataFrame({'_ts':ts,'RET_1':df['RET_1'].values,
        'ret_mean_5':feat['ret_mean_5'].values,'ret_mean_20':feat['ret_mean_20'].values,
        'ret_std_20':feat['ret_std_20'].values,'ALLOCATION':df['ALLOCATION'].values})
    ta = h.groupby('_ts').agg(
        mkt_avg_ret_1=('RET_1','mean'),mkt_std_ret_1=('RET_1','std'),
        mkt_median_ret_1=('RET_1','median'),
        mkt_pos_ratio=('RET_1',lambda x:(x>0).mean()),
        mkt_avg_5=('ret_mean_5','mean'),mkt_avg_20=('ret_mean_20','mean'),
        mkt_avg_std=('ret_std_20','mean'),mkt_n_allocs=('ALLOCATION','count')
    ).reset_index()
    mg = h[['_ts']].merge(ta,on='_ts',how='left')
    for c in ta.columns:
        if c!='_ts': feat[c]=mg[c].values
    feat['alloc_vs_mkt_1'] = df['RET_1'].values - feat['mkt_avg_ret_1'].values
    feat['alloc_vs_mkt_5'] = feat['ret_mean_5'].values - feat['mkt_avg_5'].values
    feat['alloc_vs_mkt_20'] = feat['ret_mean_20'].values - feat['mkt_avg_20'].values
    if alloc_stats is not None:
        am=df['ALLOCATION']
        feat['alloc_win_rate']=am.map(alloc_stats['win_rate']).values
        feat['alloc_mean_ret']=am.map(alloc_stats['mean_ret']).values
        feat['alloc_std_ret']=am.map(alloc_stats['std_ret']).values
        feat['alloc_sharpe']=feat['alloc_mean_ret']/(feat['alloc_std_ret']+1e-8)
        feat['alloc_count']=am.map(alloc_stats['count']).values
        feat['alloc_pos_diff']=feat['pos_day_ratio']-feat['alloc_win_rate']
        feat['ret_vs_alloc_mean']=df['RET_1'].values-feat['alloc_mean_ret']
        feat['ret_normalized']=df['RET_1'].values/(feat['alloc_std_ret']+1e-8)
    return feat

alloc_stats_full = compute_alloc_stats(train)
print('建構特徵...')
X_train_feat = build_features_v2(train, alloc_stats_full).fillna(0).astype(np.float32)
X_test_feat = build_features_v2(X_test, alloc_stats_full).fillna(0).astype(np.float32)

X_tr = X_train_feat.values
X_te = X_test_feat.values
y_cls = train['sign'].values
y_reg = train['target'].values

# ================================================================
# PART 1: 測試集 Regime 估計
# ================================================================
print('\n' + '='*60)
print('PART 1: Regime Estimation')
print('='*60)

def compute_daily_agg(df):
    """Per-day aggregate features (observable without labels)."""
    return df.groupby('TS').agg(
        n_allocs=('ALLOCATION', 'nunique'),
        mean_ret_1=('RET_1', 'mean'),
        std_ret_1=('RET_1', 'std'),
        median_ret_1=('RET_1', 'median'),
        mean_ret_2=('RET_2', 'mean'),
        mean_ret_3=('RET_3', 'mean'),
        mean_ret_5=('RET_5', 'mean'),
        mean_ret_10=('RET_10', 'mean'),
        mean_ret_20=('RET_20', 'mean'),
        pos_ret_1_ratio=('RET_1', lambda x: (x > 0).mean()),
        std_ret_5=('RET_5', 'std'),
        mean_turnover=('MEDIAN_DAILY_TURNOVER', 'mean'),
    ).reset_index()

# Training: daily agg + actual positive ratio
train_daily = compute_daily_agg(train)
train_pos = train.groupby('TS')['sign'].mean().reset_index().rename(columns={'sign': 'pos_rate'})
train_daily = train_daily.merge(train_pos, on='TS')

# Test: daily agg (no labels)
test_daily = compute_daily_agg(X_test)

print(f'Training days: {len(train_daily)}, Test days: {len(test_daily)}')
print(f'Training pos_rate: mean={train_daily["pos_rate"].mean():.4f}, '
      f'std={train_daily["pos_rate"].std():.4f}')

# Regime models: day features → positive ratio
day_feats = ['n_allocs', 'mean_ret_1', 'std_ret_1', 'median_ret_1',
             'mean_ret_2', 'mean_ret_3', 'mean_ret_5', 'mean_ret_10',
             'mean_ret_20', 'pos_ret_1_ratio', 'std_ret_5', 'mean_turnover']

X_day_tr = train_daily[day_feats].fillna(0).values
y_day_tr = train_daily['pos_rate'].values
X_day_te = test_daily[day_feats].fillna(0).values

# Evaluate regime models with leave-last-20% out (temporal)
n_day = len(train_daily)
cut = int(n_day * 0.8)
regime_results = {}
for name, model in [
    ('ridge', Ridge(alpha=1.0)),
    ('linear', LinearRegression()),
    ('gbr', GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                       learning_rate=0.05, random_state=42)),
]:
    model.fit(X_day_tr[:cut], y_day_tr[:cut])
    val_pred = model.predict(X_day_tr[cut:])
    val_pred = np.clip(val_pred, 0.2, 0.8)
    mae = np.mean(np.abs(y_day_tr[cut:] - val_pred))
    corr = np.corrcoef(y_day_tr[cut:], val_pred)[0, 1]
    regime_results[name] = {'mae': mae, 'corr': corr}
    print(f'  {name}: val MAE={mae:.4f}, corr={corr:.4f}')

# Refit on all training data → predict test
best_regime_name = max(regime_results, key=lambda k: regime_results[k]['corr'])
print(f'  Best regime model: {best_regime_name}')

regime_models_full = {
    'ridge': Ridge(alpha=1.0),
    'gbr': GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                      learning_rate=0.05, random_state=42),
}
for name, model in regime_models_full.items():
    model.fit(X_day_tr, y_day_tr)
    test_pred = np.clip(model.predict(X_day_te), 0.3, 0.7)
    test_daily[f'pred_pos_{name}'] = test_pred
    print(f'  {name} test: mean={test_pred.mean():.4f}, '
          f'std={test_pred.std():.4f}, range=[{test_pred.min():.3f}, {test_pred.max():.3f}]')

# Use ridge as primary (conservative)
test_daily['pred_pos_rate'] = test_daily['pred_pos_ridge']

# Prior from training
prior = train_daily['pos_rate'].mean()
evidence = test_daily['pred_pos_rate'].mean()

# Bayesian combination with varying prior weights
print(f'\nPrior (training): {prior:.4f}')
print(f'Evidence (regime): {evidence:.4f}')
for w in [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]:
    est = w * prior + (1 - w) * evidence
    print(f'  w_prior={w:.1f}: estimated pos_rate = {est:.4f}')

# We'll try multiple estimates
regime_estimate = 0.3 * prior + 0.7 * evidence  # trust evidence more
print(f'\nSelected regime estimate (w=0.3): {regime_estimate:.4f}')

# ================================================================
# PART 2: CV + OOF Collection + Threshold Search
# ================================================================
print('\n' + '='*60)
print('PART 2: CV + OOF + Threshold Search')
print('='*60)

# Time-series CV
ts_values = sorted(train['TS'].unique())
n_ts = len(ts_values)
K = 8
gap = 25
fold_size = n_ts // (K + 1)

folds = []
for k in range(K):
    val_start = fold_size + k * fold_size
    val_end = val_start + fold_size
    val_ts = set(ts_values[val_start:val_end])
    train_end = val_start - gap
    if train_end <= 0:
        continue
    train_ts = set(ts_values[:train_end])
    folds.append((train_ts, val_ts))

print(f'Folds: {len(folds)}')

# Model configs
v2_params = {"objective":"binary","metric":"binary_logloss","verbosity":-1,
    "learning_rate":0.01,"max_depth":4,"num_leaves":15,"min_data_in_leaf":300,
    "feature_fraction":0.6,"bagging_fraction":0.8,"bagging_freq":5,
    "lambda_l1":0.1,"lambda_l2":1.0,"seed":42}

reg_params = {"objective":"mse","metric":"mse","verbosity":-1,
    "learning_rate":0.01,"max_depth":3,"num_leaves":8,"min_data_in_leaf":500,
    "feature_fraction":0.6,"bagging_fraction":0.8,"bagging_freq":5,
    "lambda_l1":0.1,"lambda_l2":1.0,"seed":42}

# Storage
n_train = len(train)
model_names = ['lgbm_cls', 'lgbm_reg', 'ridge_reg']
oof_preds = {name: np.full(n_train, np.nan) for name in model_names}
test_preds_folds = {name: [] for name in model_names}

cv_results = {
    'std_0.5': [],        # standard threshold 0.5
    'best_fixed_thr': [], # best fixed threshold per fold
    'quantile_prior': [], # quantile matching with prior
}
cv_best_thresholds = []

for fi, (train_ts, val_ts) in enumerate(folds):
    tr_mask = train['TS'].isin(train_ts)
    va_mask = train['TS'].isin(val_ts)

    X_f = X_tr[tr_mask]; y_f_cls = y_cls[tr_mask]; y_f_reg = y_reg[tr_mask]
    X_v = X_tr[va_mask]; y_v_cls = y_cls[va_mask]; y_v_reg = y_reg[va_mask]

    # --- LGBM Classification ---
    ds_t = lgbm.Dataset(X_f, label=y_f_cls)
    ds_v = lgbm.Dataset(X_v, label=y_v_cls, reference=ds_t)
    m = lgbm.train(v2_params, ds_t, 1500, valid_sets=[ds_v],
                   callbacks=[lgbm.early_stopping(50), lgbm.log_evaluation(0)])
    p_cls = m.predict(X_v)
    oof_preds['lgbm_cls'][va_mask] = p_cls
    test_preds_folds['lgbm_cls'].append(m.predict(X_te))

    # --- LGBM Regression ---
    ds_t_r = lgbm.Dataset(X_f, label=y_f_reg)
    ds_v_r = lgbm.Dataset(X_v, label=y_v_reg, reference=ds_t_r)
    m_r = lgbm.train(reg_params, ds_t_r, 1500, valid_sets=[ds_v_r],
                     callbacks=[lgbm.early_stopping(50), lgbm.log_evaluation(0)])
    p_reg_raw = m_r.predict(X_v)
    p_reg = 1 / (1 + np.exp(-p_reg_raw * 500))
    oof_preds['lgbm_reg'][va_mask] = p_reg
    te_reg_raw = m_r.predict(X_te)
    test_preds_folds['lgbm_reg'].append(1 / (1 + np.exp(-te_reg_raw * 500)))

    # --- Ridge ---
    ridge_m = Ridge(alpha=10.0)
    ridge_m.fit(X_f, y_f_reg)
    p_ridge_raw = ridge_m.predict(X_v)
    p_ridge = 1 / (1 + np.exp(-p_ridge_raw * 500))
    oof_preds['ridge_reg'][va_mask] = p_ridge
    te_ridge_raw = ridge_m.predict(X_te)
    test_preds_folds['ridge_reg'].append(1 / (1 + np.exp(-te_ridge_raw * 500)))

    # --- Threshold search (on lgbm_cls) ---
    acc_std = accuracy_score(y_v_cls, (p_cls > 0.5).astype(int))

    best_thr, best_acc = 0.5, acc_std
    for thr in np.arange(0.48, 0.56, 0.001):
        acc = accuracy_score(y_v_cls, (p_cls > thr).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    # Quantile matching with prior
    thr_q = np.quantile(p_cls, 1 - prior)
    acc_q = accuracy_score(y_v_cls, (p_cls > thr_q).astype(int))

    cv_results['std_0.5'].append(acc_std)
    cv_results['best_fixed_thr'].append(best_acc)
    cv_results['quantile_prior'].append(acc_q)
    cv_best_thresholds.append(best_thr)

    pos_rate_pred = (p_cls > 0.5).mean()
    pos_rate_actual = y_v_cls.mean()
    print(f'  Fold {fi}: acc@0.5={acc_std:.4f}, acc@best({best_thr:.3f})={best_acc:.4f}, '
          f'acc@quantile={acc_q:.4f} | pred_pos={pos_rate_pred:.3f} actual_pos={pos_rate_actual:.3f}')

# Per-day quantile matching in CV
cv_perday_prior = []
cv_perday_regime = []
for fi, (train_ts, val_ts) in enumerate(folds):
    va_mask = train['TS'].isin(val_ts)
    y_v = y_cls[va_mask]
    p = oof_preds['lgbm_cls'][va_mask]
    val_ts_arr = train.loc[va_mask, 'TS'].values

    # Per-day with prior
    pred_adj = np.zeros_like(p)
    for ts in val_ts:
        m = val_ts_arr == ts
        if m.sum() == 0: continue
        thr = np.quantile(p[m], 1 - prior)
        pred_adj[m] = (p[m] > thr).astype(float)
    cv_perday_prior.append(accuracy_score(y_v, pred_adj))

    # Per-day with regime estimate (use fold training to estimate)
    fold_train_ts = train_ts
    fold_daily = train_daily[train_daily['TS'].isin(fold_train_ts)]
    if len(fold_daily) > 10:
        X_fd = fold_daily[day_feats].fillna(0).values
        y_fd = fold_daily['pos_rate'].values
        rm = Ridge(alpha=1.0)
        rm.fit(X_fd, y_fd)

        val_daily_sub = train_daily[train_daily['TS'].isin(val_ts)]
        X_vd = val_daily_sub[day_feats].fillna(0).values
        pred_pos = np.clip(rm.predict(X_vd), 0.3, 0.7)
        ts_to_pos = dict(zip(val_daily_sub['TS'], pred_pos))
    else:
        ts_to_pos = {}

    pred_adj2 = np.zeros_like(p)
    for ts in val_ts:
        m = val_ts_arr == ts
        if m.sum() == 0: continue
        target = ts_to_pos.get(ts, prior)
        thr = np.quantile(p[m], 1 - target)
        pred_adj2[m] = (p[m] > thr).astype(float)
    cv_perday_regime.append(accuracy_score(y_v, pred_adj2))

print(f'\n--- CV Summary ---')
for method, scores in cv_results.items():
    print(f'  {method:20s}: {np.mean(scores):.4f} +/- {np.std(scores):.4f}')
print(f'  {"perday_prior":20s}: {np.mean(cv_perday_prior):.4f} +/- {np.std(cv_perday_prior):.4f}')
print(f'  {"perday_regime":20s}: {np.mean(cv_perday_regime):.4f} +/- {np.std(cv_perday_regime):.4f}')
print(f'  Mean best threshold: {np.mean(cv_best_thresholds):.4f}')

# ================================================================
# PART 3: Stacking
# ================================================================
print('\n' + '='*60)
print('PART 3: Stacking')
print('='*60)

# Valid rows (have OOF predictions)
valid = ~np.isnan(oof_preds['lgbm_cls'])
X_stack_tr = np.column_stack([oof_preds[n][valid] for n in model_names])
y_stack_tr = y_cls[valid]

X_stack_te = np.column_stack([
    np.mean(test_preds_folds[n], axis=0) for n in model_names
])

print(f'Stacking train: {X_stack_tr.shape}, test: {X_stack_te.shape}')

# Model correlations
print('\nBase model OOF correlations:')
for i, n1 in enumerate(model_names):
    for j, n2 in enumerate(model_names):
        if j > i:
            corr = np.corrcoef(oof_preds[n1][valid], oof_preds[n2][valid])[0, 1]
            print(f'  {n1} vs {n2}: {corr:.4f}')

# Base model individual OOF accuracy
print('\nBase model OOF accuracy:')
for n in model_names:
    acc = accuracy_score(y_stack_tr, (oof_preds[n][valid] > 0.5).astype(int))
    pos = (oof_preds[n][valid] > 0.5).mean()
    print(f'  {n}: acc={acc:.4f}, pos_rate={pos:.4f}')

# Meta-learner: Logistic Regression
meta_lr = LogisticRegression(C=1.0, max_iter=1000)
meta_lr.fit(X_stack_tr, y_stack_tr)
print(f'\nMeta LR coefs: {dict(zip(model_names, meta_lr.coef_[0].round(4)))}')
print(f'Meta LR intercept: {meta_lr.intercept_[0]:.4f}')

meta_test_prob = meta_lr.predict_proba(X_stack_te)[:, 1]

# Stacking CV (leave-one-fold-out on OOF)
stack_cv = []
stack_cv_quantile = []
for fi, (train_ts, val_ts) in enumerate(folds):
    va_mask = train['TS'].isin(val_ts) & valid
    tr_mask = ~train['TS'].isin(val_ts) & valid
    if va_mask.sum() == 0 or tr_mask.sum() == 0:
        continue

    X_m_tr = np.column_stack([oof_preds[n][tr_mask] for n in model_names])
    y_m_tr = y_cls[tr_mask]
    X_m_va = np.column_stack([oof_preds[n][va_mask] for n in model_names])
    y_m_va = y_cls[va_mask]

    meta = LogisticRegression(C=1.0, max_iter=1000)
    meta.fit(X_m_tr, y_m_tr)
    prob = meta.predict_proba(X_m_va)[:, 1]

    acc = accuracy_score(y_m_va, (prob > 0.5).astype(int))
    stack_cv.append(acc)

    # Stacking + quantile matching
    thr = np.quantile(prob, 1 - prior)
    acc_q = accuracy_score(y_m_va, (prob > thr).astype(int))
    stack_cv_quantile.append(acc_q)

print(f'\nStacking CV:           {np.mean(stack_cv):.4f} +/- {np.std(stack_cv):.4f}')
print(f'Stacking+quantile CV: {np.mean(stack_cv_quantile):.4f} +/- {np.std(stack_cv_quantile):.4f}')

# ================================================================
# PART 4: Generate Submissions
# ================================================================
print('\n' + '='*60)
print('PART 4: Generate Submissions')
print('='*60)

# Full-data V2 model (multi-seed, same as best public submission)
seeds = [42, 777, 2024, 12345, 99, 314, 628]
full_preds = []
for seed in seeds:
    p = v2_params.copy(); p['seed'] = seed
    m = lgbm.train(p, lgbm.Dataset(X_tr, label=y_cls), 419)
    full_preds.append(m.predict(X_te))
v2_pred = np.mean(full_preds, axis=0)

mean_thr = np.mean(cv_best_thresholds)

# Build TS → predicted pos_rate map for test set
ts_pos_map = dict(zip(test_daily['TS'], test_daily['pred_pos_rate']))

# --- 6 submission methods ---
submissions = {}

# A: CV-optimal fixed threshold
submissions['v6_thr_cv'] = (v2_pred > mean_thr).astype(int)

# B: Quantile matching with training prior
thr_b = np.quantile(v2_pred, 1 - prior)
submissions['v6_q_prior'] = (v2_pred > thr_b).astype(int)

# C: Quantile matching with regime estimate (global)
thr_c = np.quantile(v2_pred, 1 - regime_estimate)
submissions['v6_q_regime'] = (v2_pred > thr_c).astype(int)

# D: Per-day quantile matching with regime estimate
sub_d = np.zeros(len(X_te), dtype=int)
for ts in X_test['TS'].unique():
    mask = X_test['TS'].values == ts
    day_p = v2_pred[mask]
    target = np.clip(ts_pos_map.get(ts, prior), 0.35, 0.65)
    thr = np.quantile(day_p, 1 - target)
    sub_d[mask] = (day_p > thr).astype(int)
submissions['v6_perday'] = sub_d

# E: Stacking
submissions['v6_stack'] = (meta_test_prob > 0.5).astype(int)

# F: Stacking + quantile regime
thr_f = np.quantile(meta_test_prob, 1 - regime_estimate)
submissions['v6_stack_regime'] = (meta_test_prob > thr_f).astype(int)

# Save all
print(f'\n{"Submission":<30s} {"pos_rate":>10s} {"method":>40s}')
print('-' * 82)
methods_desc = {
    'v6_thr_cv': f'V2 + fixed threshold ({mean_thr:.4f})',
    'v6_q_prior': f'V2 + quantile(prior={prior:.3f})',
    'v6_q_regime': f'V2 + quantile(regime={regime_estimate:.3f})',
    'v6_perday': f'V2 + per-day quantile(regime)',
    'v6_stack': f'Stacking (LR meta, thr=0.5)',
    'v6_stack_regime': f'Stacking + quantile(regime={regime_estimate:.3f})',
}

for name, preds in submissions.items():
    fname = f'submission_{name}.csv'
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(SUB_DIR / fname, index=False)
    print(f'{fname:<30s} {preds.mean():>10.4f} {methods_desc[name]:>40s}')

# ================================================================
# SUMMARY
# ================================================================
print('\n' + '='*60)
print('SUMMARY')
print('='*60)
print(f'\nRegime estimation:')
print(f'  Training prior:    {prior:.4f}')
print(f'  Regime evidence:   {evidence:.4f}')
print(f'  Bayesian estimate: {regime_estimate:.4f}')
print(f'\nCV comparison:')
print(f'  Standard (0.5):    {np.mean(cv_results["std_0.5"]):.4f}')
print(f'  Best fixed thr:    {np.mean(cv_results["best_fixed_thr"]):.4f} (thr={mean_thr:.4f})')
print(f'  Quantile(prior):   {np.mean(cv_results["quantile_prior"]):.4f}')
print(f'  Per-day(prior):    {np.mean(cv_perday_prior):.4f}')
print(f'  Per-day(regime):   {np.mean(cv_perday_regime):.4f}')
print(f'  Stacking:          {np.mean(stack_cv):.4f}')
print(f'  Stack+quantile:    {np.mean(stack_cv_quantile):.4f}')
print('\nDone!')
