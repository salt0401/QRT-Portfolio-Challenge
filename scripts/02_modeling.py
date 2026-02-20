"""
Challenge 167: 資產配置績效預測 — 建模腳本
策略：極簡特徵 + ALLOCATION 歷史統計 + 時間序列 CV + 集成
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
# 2. 特徵工程
# ============================================================
print('\n建構特徵...')

def build_features(df, alloc_stats=None, is_test=False):
    """建構特徵，保持極簡但穩健"""
    feat = pd.DataFrame(index=df.index)

    # --- RET 相關 ---
    feat['ret_1'] = df['RET_1']
    feat['ret_2'] = df['RET_2']
    feat['ret_3'] = df['RET_3']

    # 滾動平均收益
    for w in [3, 5, 10, 20]:
        feat[f'ret_mean_{w}'] = df[[f'RET_{i}' for i in range(1, w+1)]].mean(axis=1)

    # 波動率
    feat['ret_std_5']  = df[[f'RET_{i}' for i in range(1, 6)]].std(axis=1)
    feat['ret_std_20'] = df[ret_cols].std(axis=1)

    # 正天數比例
    feat['pos_day_ratio'] = (df[ret_cols] > 0).sum(axis=1) / 20

    # 近期 vs 遠期動量差
    ret_sum_5 = df[[f'RET_{i}' for i in range(1, 6)]].sum(axis=1)
    ret_sum_20 = df[ret_cols].sum(axis=1)
    feat['momentum_short_long'] = ret_sum_5 - (ret_sum_20 - ret_sum_5) / 3

    # RET_1 的符號
    feat['ret_1_sign'] = (df['RET_1'] > 0).astype(int)

    # --- SIGNED_VOLUME 精簡 ---
    # 只留均值（大部分和 target 相關性 < 0.01，減少噪音）
    safe_vol_cols = [f'SIGNED_VOLUME_{i}' for i in range(2, 21)]  # 排除缺失 73% 的 VOL_1
    feat['vol_mean'] = df[safe_vol_cols].mean(axis=1)
    feat['vol_std'] = df[safe_vol_cols].std(axis=1)

    # --- TURNOVER ---
    feat['turnover'] = df['MEDIAN_DAILY_TURNOVER']
    feat['log_turnover'] = np.log1p(df['MEDIAN_DAILY_TURNOVER'])

    # --- GROUP ---
    feat['group'] = df['GROUP']

    # --- 跨配置特徵 (市場日效應) ---
    feat['ts'] = df['TS']
    for w in [3, 5, 20]:
        col = f'ret_mean_{w}'
        feat[f'mkt_avg_ret_{w}'] = df.groupby('TS')[f'RET_1'].transform('mean') if w == 1 else \
            feat.groupby('ts')[col].transform('mean')
        feat[f'alloc_vs_mkt_{w}'] = feat[col] - feat[f'mkt_avg_ret_{w}']

    feat['mkt_avg_ret_1'] = df.groupby('TS')['RET_1'].transform('mean')
    feat['alloc_vs_mkt_1'] = df['RET_1'] - feat['mkt_avg_ret_1']

    feat['mkt_std_ret'] = df.groupby('TS')['RET_1'].transform('std')
    feat['mkt_pos_ratio'] = df.groupby('TS')['RET_1'].transform(lambda x: (x > 0).mean())

    # --- ALLOCATION 歷史統計 (target encoding) ---
    if alloc_stats is not None:
        feat['alloc_win_rate'] = df['ALLOCATION'].map(alloc_stats['win_rate'])
        feat['alloc_mean_ret'] = df['ALLOCATION'].map(alloc_stats['mean_ret'])
        feat['alloc_std_ret'] = df['ALLOCATION'].map(alloc_stats['std_ret'])
        feat['alloc_count'] = df['ALLOCATION'].map(alloc_stats['count'])

    # 清理
    feat.drop(columns='ts', inplace=True)

    return feat


def compute_alloc_stats(df):
    """計算 ALLOCATION 的歷史統計"""
    stats = df.groupby('ALLOCATION').agg(
        win_rate=('sign', 'mean'),
        mean_ret=('target', 'mean'),
        std_ret=('target', 'std'),
        count=('target', 'size')
    )
    return stats


# 計算全訓練集的 ALLOCATION 統計（用於最終測試集預測）
alloc_stats_full = compute_alloc_stats(train)

# 建構測試集特徵
X_test_feat = build_features(X_test, alloc_stats=alloc_stats_full)

print(f'特徵數: {X_test_feat.shape[1]}')
print(f'特徵列表: {list(X_test_feat.columns)}')

# ============================================================
# 3. 時間序列 CV
# ============================================================
print('\n' + '=' * 60)
print('時間序列交叉驗證')
print('=' * 60)

# 將日期排序
all_dates = sorted(train['TS'].unique())
n_dates = len(all_dates)
print(f'總日期數: {n_dates}')

# 時間序列分割: 5 folds，每次用前 N% 訓練，後面驗證
# 加入 gap 防止信息洩漏
GAP_DAYS = 25  # 緩衝天數（略大於 20 天的歷史窗口）

def time_series_cv(dates, n_splits=5, val_ratio=0.1, gap=GAP_DAYS):
    """時間序列 CV：滾動切分"""
    n = len(dates)
    val_size = max(int(n * val_ratio), 50)
    splits = []

    for i in range(n_splits):
        # 驗證集從後面往前取
        val_end = n - i * (val_size // 2)
        val_start = val_end - val_size
        if val_start - gap < val_size:
            break
        train_end = val_start - gap
        splits.append((
            dates[:train_end],
            dates[val_start:val_end]
        ))

    return splits

cv_splits = time_series_cv(all_dates, n_splits=5, val_ratio=0.1, gap=GAP_DAYS)
print(f'CV folds: {len(cv_splits)}')
for i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'  Fold {i+1}: 訓練 {len(tr_dates)} 天, 驗證 {len(va_dates)} 天, gap={GAP_DAYS}天')

# ============================================================
# 4. 訓練模型
# ============================================================

# --- 模型 A: LightGBM 回歸 (和 benchmark 相同目標) ---
lgbm_reg_params = {
    "objective": "mse",
    "metric": "mse",
    "seed": 42,
    "verbosity": -1,
    "learning_rate": 0.01,
    "max_depth": 3,
    "num_leaves": 8,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
}

# --- 模型 B: LightGBM 分類 ---
lgbm_cls_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "seed": 42,
    "verbosity": -1,
    "learning_rate": 0.01,
    "max_depth": 3,
    "num_leaves": 8,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
}

NUM_BOOST = 300

feature_cols = None  # will be set after first feature build

results = {
    'lgbm_reg': [], 'lgbm_cls': [], 'ridge': [], 'logistic': [], 'ensemble': []
}
test_preds = {
    'lgbm_reg': [], 'lgbm_cls': [], 'ridge': [], 'logistic': []
}

print('\n開始訓練...\n')

for fold_i, (tr_dates, va_dates) in enumerate(cv_splits):
    print(f'--- Fold {fold_i + 1}/{len(cv_splits)} ---')

    tr_mask = train['TS'].isin(set(tr_dates))
    va_mask = train['TS'].isin(set(va_dates))

    tr_data = train[tr_mask].copy()
    va_data = train[va_mask].copy()

    # 用訓練 fold 計算 ALLOCATION 統計 (防止洩漏)
    fold_alloc_stats = compute_alloc_stats(tr_data)

    # 建構特徵
    X_tr = build_features(tr_data, alloc_stats=fold_alloc_stats)
    X_va = build_features(va_data, alloc_stats=fold_alloc_stats)

    if feature_cols is None:
        feature_cols = list(X_tr.columns)
        print(f'特徵數: {len(feature_cols)}')

    y_tr_reg = tr_data['target'].values
    y_va_reg = va_data['target'].values
    y_tr_cls = tr_data['sign'].values
    y_va_cls = va_data['sign'].values

    X_tr_np = X_tr.fillna(0).values
    X_va_np = X_va.fillna(0).values

    # --- LightGBM 回歸 ---
    ds_tr = lgbm.Dataset(X_tr_np, label=y_tr_reg)
    model_reg = lgbm.train(lgbm_reg_params, ds_tr, num_boost_round=NUM_BOOST)
    pred_reg = model_reg.predict(X_va_np)
    acc_reg = accuracy_score(y_va_cls, (pred_reg > 0).astype(int))
    results['lgbm_reg'].append(acc_reg)

    # --- LightGBM 分類 ---
    ds_tr_cls = lgbm.Dataset(X_tr_np, label=y_tr_cls)
    model_cls = lgbm.train(lgbm_cls_params, ds_tr_cls, num_boost_round=NUM_BOOST)
    pred_cls = model_cls.predict(X_va_np)  # probabilities
    acc_cls = accuracy_score(y_va_cls, (pred_cls > 0.5).astype(int))
    results['lgbm_cls'].append(acc_cls)

    # --- Ridge 回歸 ---
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_np, y_tr_reg)
    pred_ridge = ridge.predict(X_va_np)
    acc_ridge = accuracy_score(y_va_cls, (pred_ridge > 0).astype(int))
    results['ridge'].append(acc_ridge)

    # --- Logistic 回歸 ---
    lr = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs')
    lr.fit(X_tr_np, y_tr_cls)
    pred_lr = lr.predict_proba(X_va_np)[:, 1]
    acc_lr = accuracy_score(y_va_cls, (pred_lr > 0.5).astype(int))
    results['logistic'].append(acc_lr)

    # --- 集成 (簡單平均) ---
    # 將所有預測統一到 0-1 概率尺度
    pred_reg_norm = 1 / (1 + np.exp(-pred_reg * 500))  # sigmoid rescale
    pred_ridge_norm = 1 / (1 + np.exp(-pred_ridge * 500))

    pred_ensemble = (pred_reg_norm + pred_cls + pred_ridge_norm + pred_lr) / 4
    acc_ens = accuracy_score(y_va_cls, (pred_ensemble > 0.5).astype(int))
    results['ensemble'].append(acc_ens)

    print(f'  LGBM回歸: {acc_reg:.4f} | LGBM分類: {acc_cls:.4f} | '
          f'Ridge: {acc_ridge:.4f} | Logistic: {acc_lr:.4f} | 集成: {acc_ens:.4f}')

# ============================================================
# 5. CV 結果彙整
# ============================================================
print('\n' + '=' * 60)
print('CV 結果彙整')
print('=' * 60)

for name, scores in results.items():
    mean = np.mean(scores) * 100
    std = np.std(scores) * 100
    print(f'{name:12s}: {mean:.2f}% +/- {std:.2f}%  (folds: {[f"{s:.4f}" for s in scores]})')

# ============================================================
# 6. 最終模型訓練 + 提交
# ============================================================
print('\n' + '=' * 60)
print('訓練最終模型（全訓練集）')
print('=' * 60)

# 建構全訓練集特徵
X_train_feat = build_features(train, alloc_stats=alloc_stats_full)
X_test_feat = build_features(X_test, alloc_stats=alloc_stats_full)

X_tr_all = X_train_feat.fillna(0).values
X_te_all = X_test_feat.fillna(0).values
y_tr_all_reg = train['target'].values
y_tr_all_cls = train['sign'].values

# LightGBM 回歸
ds_full = lgbm.Dataset(X_tr_all, label=y_tr_all_reg)
final_reg = lgbm.train(lgbm_reg_params, ds_full, num_boost_round=NUM_BOOST)
test_pred_reg = final_reg.predict(X_te_all)

# LightGBM 分類
ds_full_cls = lgbm.Dataset(X_tr_all, label=y_tr_all_cls)
final_cls = lgbm.train(lgbm_cls_params, ds_full_cls, num_boost_round=NUM_BOOST)
test_pred_cls = final_cls.predict(X_te_all)

# Ridge
final_ridge = Ridge(alpha=10.0)
final_ridge.fit(X_tr_all, y_tr_all_reg)
test_pred_ridge = final_ridge.predict(X_te_all)

# Logistic
final_lr = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs')
final_lr.fit(X_tr_all, y_tr_all_cls)
test_pred_lr = final_lr.predict_proba(X_te_all)[:, 1]

# 集成
test_reg_norm = 1 / (1 + np.exp(-test_pred_reg * 500))
test_ridge_norm = 1 / (1 + np.exp(-test_pred_ridge * 500))
test_pred_ensemble = (test_reg_norm + test_pred_cls + test_ridge_norm + test_pred_lr) / 4

# Feature importance
print('\n--- LightGBM 回歸 Feature Importance (top 15) ---')
importance = final_reg.feature_importance(importance_type='gain')
feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False)
for name, val in feat_imp.head(15).items():
    print(f'  {name:25s}: {val:.1f}')

# 產生提交檔案
submissions = {
    'submission_lgbm_reg.csv': (test_pred_reg > 0).astype(int),
    'submission_lgbm_cls.csv': (test_pred_cls > 0.5).astype(int),
    'submission_ridge.csv': (test_pred_ridge > 0).astype(int),
    'submission_ensemble.csv': (test_pred_ensemble > 0.5).astype(int),
}

for fname, preds in submissions.items():
    sub = sample_sub.copy()
    sub['prediction'] = preds
    sub.to_csv(DATA_DIR / fname, index=False)
    pos_rate = preds.mean()
    print(f'\n已產生: {fname} (正收益預測比例: {pos_rate:.4f})')

print('\n' + '=' * 60)
print('完成！提交檔案已儲存。')
print('=' * 60)
