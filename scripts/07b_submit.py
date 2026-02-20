"""
V5 最終提交: 基於 CV 結果產生提交檔
CV 排名:
  #1 dart:       52.74% +/- 0.24%
  #2 deep_reg:   52.71% +/- 0.19%
  #3 regression: 52.66% +/- 0.36%
  #4 v2_orig:    52.64% +/- 0.25%
  #5 per_group:  52.57% +/- 0.13% (最穩定!)
Top 集成: regression(0.3) + dart(0.5) + per_group(0.2)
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

print('載入資料...')
X_train = pd.read_csv(DATA_DIR / 'X_train_9xQjqvZ.csv')
y_train = pd.read_csv(DATA_DIR / 'y_train_Ppwhaz8.csv')
X_test  = pd.read_csv(DATA_DIR / 'X_test_1zTtEnD.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission_SpGVFuH.csv')

train = X_train.merge(y_train, on='ROW_ID')
train['sign'] = (train['target'] > 0).astype(int)
ret_cols = [f'RET_{i}' for i in range(1, 21)]

# V2 特徵 (複用)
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

feature_cols = list(X_train_feat.columns)
X_tr = X_train_feat.values
X_te = X_test_feat.values
y_cls = train['sign'].values
y_reg = train['target'].values

seeds = [42, 777, 2024, 12345, 99, 314, 628]

# ======== 模型配置 ========
configs = {
    'v2_orig': {"objective":"binary","metric":"binary_logloss","verbosity":-1,
        "learning_rate":0.01,"max_depth":4,"num_leaves":15,"min_data_in_leaf":300,
        "feature_fraction":0.6,"bagging_fraction":0.8,"bagging_freq":5,
        "lambda_l1":0.1,"lambda_l2":1.0},
    'deep_reg': {"objective":"binary","metric":"binary_logloss","verbosity":-1,
        "learning_rate":0.01,"max_depth":5,"num_leaves":20,"min_data_in_leaf":500,
        "feature_fraction":0.5,"bagging_fraction":0.75,"bagging_freq":3,
        "lambda_l1":0.3,"lambda_l2":3.0},
    'dart': {"objective":"binary","metric":"binary_logloss","boosting_type":"dart",
        "drop_rate":0.1,"verbosity":-1,"learning_rate":0.02,"max_depth":3,
        "num_leaves":8,"min_data_in_leaf":500,"feature_fraction":0.6,
        "bagging_fraction":0.8,"bagging_freq":5,"lambda_l1":0.1,"lambda_l2":1.0},
    'regression': {"objective":"mse","metric":"mse","verbosity":-1,
        "learning_rate":0.01,"max_depth":3,"num_leaves":8,"min_data_in_leaf":500,
        "feature_fraction":0.6,"bagging_fraction":0.8,"bagging_freq":5,
        "lambda_l1":0.1,"lambda_l2":1.0},
    'ultra_shallow': {"objective":"binary","metric":"binary_logloss","verbosity":-1,
        "learning_rate":0.005,"max_depth":2,"num_leaves":4,"min_data_in_leaf":1500,
        "feature_fraction":0.4,"bagging_fraction":0.6,"bagging_freq":5,
        "lambda_l1":1.0,"lambda_l2":5.0},
}

iters = {
    'v2_orig': 419, 'deep_reg': 400, 'dart': 300,
    'regression': 436, 'ultra_shallow': 1205,
}

# ======== 訓練所有模型 ========
test_preds = {}

for name, params in configs.items():
    is_reg = params.get('objective') == 'mse'
    preds_list = []
    for seed in seeds:
        p = params.copy(); p['seed'] = seed
        m = lgbm.train(p, lgbm.Dataset(X_tr, label=y_reg if is_reg else y_cls), iters[name])
        pred = m.predict(X_te)
        preds_list.append(1/(1+np.exp(-pred*500)) if is_reg else pred)
    test_preds[name] = np.mean(preds_list, axis=0)
    print(f'{name}: pos_rate={(test_preds[name] > 0.5).mean():.4f}')

# Per-group
pred_pg = np.zeros(len(X_te))
for grp in train['GROUP'].unique():
    tr_g = train['GROUP'].values == grp
    te_g = X_test['GROUP'].values == grp
    if te_g.sum() == 0: continue
    preds_g = []
    for seed in seeds[:3]:  # 3 seeds per group
        p = configs['v2_orig'].copy(); p['seed'] = seed; p['min_data_in_leaf'] = 200
        m_g = lgbm.train(p, lgbm.Dataset(X_tr[tr_g], label=y_cls[tr_g]), iters['v2_orig'])
        preds_g.append(m_g.predict(X_te[te_g]))
    pred_pg[te_g] = np.mean(preds_g, axis=0)
test_preds['per_group'] = pred_pg
print(f'per_group: pos_rate={(pred_pg > 0.5).mean():.4f}')

# Ridge
ridge = Ridge(alpha=10.0)
ridge.fit(X_tr, y_reg)
pr = ridge.predict(X_te)
test_preds['ridge'] = 1 / (1 + np.exp(-pr * 500))

# ======== 集成方案 ========
print('\n產生提交檔...')

# 方案 1: V2 orig 多 seed (復刻 0.5159)
sub1 = test_preds['v2_orig']

# 方案 2: top combo = regression(0.3) + dart(0.5) + per_group(0.2)
sub2 = test_preds['regression'] * 0.3 + test_preds['dart'] * 0.5 + test_preds['per_group'] * 0.2

# 方案 3: dart + per_group 等權
sub3 = (test_preds['dart'] + test_preds['per_group']) / 2

# 方案 4: deep_reg + dart 等權
sub4 = (test_preds['deep_reg'] + test_preds['dart']) / 2

# 方案 5: 全部 6 模型等權大集成
sub5 = np.mean([test_preds[n] for n in test_preds], axis=0)

# 方案 6: top-3 CV (dart + deep_reg + regression)
sub6 = (test_preds['dart'] + test_preds['deep_reg'] + test_preds['regression']) / 3

# 方案 7: dart 單獨
sub7 = test_preds['dart']

submissions = {
    'submission_v5_orig.csv': sub1,
    'submission_v5_top_combo.csv': sub2,
    'submission_v5_dart_pg.csv': sub3,
    'submission_v5_deep_dart.csv': sub4,
    'submission_v5_mega.csv': sub5,
    'submission_v5_top3.csv': sub6,
    'submission_v5_dart_only.csv': sub7,
}

for fname, pred_prob in submissions.items():
    preds = (pred_prob > 0.5).astype(int)
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    print(f'{fname}: pos_rate={preds.mean():.4f}')

print('\n完成！')
