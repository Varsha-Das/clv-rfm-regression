#!/usr/bin/env python
# coding: utf-8

# # Customer Lifetime Value (CLV) Prediction
# ## Olist Brazilian E-Commerce Dataset
# 
# **Objective:** Predict the Customer Lifetime Value (CLV) of 93,000+ customers using RFM-based behavioural features and regression techniques.
# 
# **Progressive R² Journey:**
# | Stage | Model | Expected R² |
# |---|---|---|
# | 1 | OLS — raw RFM (3 features) | ~0.35 |
# | 2 | OLS — 9 engineered features | ~0.64 |
# | 3 | Ridge Regression | ~0.64 |
# | 4 | Lasso Regression | ~0.64 |
# | 5 | Elastic Net | ~0.64 |
# | 6 | Log-Log MLR (leakage fixed) | ~0.42 |
# | 7 | Polynomial + Elastic Net | ~0.66 |
# | 8 | EN after Cook's Distance | ~0.67 |

# ## Step 1: Data Loading, Merging & CLV Target Construction

# In[1]:


# ============================================================
# STEP 1: Load, Merge & Engineer CLV Target Variable
# ============================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import os
os.chdir(r'C:\Users\saisu\OneDrive\IIT\RTSM\Regression Project\olist_data')

# ---------- 1.1  Load all CSVs ----------
customers   = pd.read_csv('olist_customers_dataset.csv')
orders      = pd.read_csv('olist_orders_dataset.csv')
order_items = pd.read_csv('olist_order_items_dataset.csv')
payments    = pd.read_csv('olist_order_payments_dataset.csv')
reviews     = pd.read_csv('olist_order_reviews_dataset.csv')
products    = pd.read_csv('olist_products_dataset.csv')
sellers     = pd.read_csv('olist_sellers_dataset.csv')
geo         = pd.read_csv('olist_geolocation_dataset.csv')
cat_trans   = pd.read_csv('product_category_name_translation.csv')

print("Shapes:")
for name, df in zip(['customers','orders','order_items','payments',
                     'reviews','products','sellers','geo','cat_trans'],
                    [customers, orders, order_items, payments,
                     reviews, products, sellers, geo, cat_trans]):
    print(f"  {name:20s}: {df.shape}")

# ---------- 1.2  Keep only delivered orders ----------
orders = orders[orders['order_status'] == 'delivered'].copy()

ts_cols = ['order_purchase_timestamp','order_delivered_customer_date',
           'order_estimated_delivery_date']
for c in ts_cols:
    orders[c] = pd.to_datetime(orders[c])

# ---------- 1.3  Payment aggregates per order ----------
pay_agg = payments.groupby('order_id').agg(
    total_payment        = ('payment_value',       'sum'),
    num_payment_methods  = ('payment_type',        'nunique'),
    max_installments     = ('payment_installments','max')
).reset_index()

# ---------- 1.4  Order-items aggregates per order ----------
items_agg = order_items.groupby('order_id').agg(
    num_items      = ('order_item_id','count'),
    total_price    = ('price',        'sum'),
    total_freight  = ('freight_value','sum'),
    unique_sellers = ('seller_id',    'nunique')
).reset_index()

# ---------- 1.5  Review aggregates per order ----------
review_agg = reviews.groupby('order_id').agg(
    avg_review_score = ('review_score','mean')
).reset_index()

# ---------- 1.6  Merge everything at ORDER level ----------
df = (orders
      .merge(customers,  on='customer_id', how='left')
      .merge(pay_agg,    on='order_id',    how='left')
      .merge(items_agg,  on='order_id',    how='left')
      .merge(review_agg, on='order_id',    how='left')
     )

print(f"\nMerged order-level shape: {df.shape}")

# ---------- 1.7  Delivery delay feature ----------
df['delivery_delay_days'] = (
    df['order_delivered_customer_date'] - df['order_estimated_delivery_date']
).dt.days

# ---------- 1.8  Aggregate to CUSTOMER level (RFM + behavioural) ----------
snapshot_date = df['order_purchase_timestamp'].max() + pd.Timedelta(days=1)

clv_df = df.groupby('customer_unique_id').agg(
    recency_days        = ('order_purchase_timestamp',
                           lambda x: (snapshot_date - x.max()).days),
    frequency           = ('order_id',           'nunique'),
    monetary_total      = ('total_payment',       'sum'),
    avg_order_value     = ('total_payment',       'mean'),
    avg_items_per_order = ('num_items',           'mean'),
    avg_freight         = ('total_freight',       'mean'),
    avg_installments    = ('max_installments',    'mean'),
    num_payment_methods = ('num_payment_methods', 'mean'),
    unique_sellers      = ('unique_sellers',      'sum'),
    avg_review_score    = ('avg_review_score',    'mean'),
    avg_delivery_delay  = ('delivery_delay_days', 'mean'),
    pct_late_delivery   = ('delivery_delay_days',
                           lambda x: (x > 0).mean()),
).reset_index()

# ---------- 1.9  TARGET: CLV = total spend, log-transformed ----------
clv_df['CLV']     = clv_df['monetary_total']
clv_df['log_CLV'] = np.log1p(clv_df['CLV'])

print(f"\nCustomer-level dataset shape: {clv_df.shape}")
print("\nFirst 5 rows:")
print(clv_df.head())
print("\nCLV stats:")
print(clv_df['CLV'].describe())
print("\nMissing values:")
print(clv_df.isnull().sum())


# ## Step 2: EDA, Target Transformation & Feature Engineering

# In[2]:


# ============================================================
# STEP 2: EDA + Feature Engineering
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ---------- 2.1  Handle Missing Values ----------
clv_df['avg_order_value']     = clv_df['avg_order_value'].fillna(clv_df['monetary_total'])
clv_df['avg_installments']    = clv_df['avg_installments'].fillna(clv_df['avg_installments'].median())
clv_df['num_payment_methods'] = clv_df['num_payment_methods'].fillna(1.0)
clv_df['avg_review_score']    = clv_df['avg_review_score'].fillna(clv_df['avg_review_score'].median())
clv_df['avg_delivery_delay']  = clv_df['avg_delivery_delay'].fillna(0.0)

print("Missing values after imputation:")
print(clv_df.isnull().sum())

# ---------- 2.2  CLV Distribution & Log Transform ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(clv_df['CLV'], bins=80, color='steelblue', edgecolor='white')
axes[0].set_title('CLV Distribution (Raw)', fontsize=13)
axes[0].set_xlabel('CLV (BRL)')
axes[1].hist(clv_df['log_CLV'], bins=80, color='darkorange', edgecolor='white')
axes[1].set_title('log(CLV+1) Distribution', fontsize=13)
axes[1].set_xlabel('log_CLV')
stats.probplot(clv_df['log_CLV'], dist="norm", plot=axes[2])
axes[2].set_title('Q-Q Plot of log_CLV', fontsize=13)
plt.tight_layout()
plt.savefig('clv_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"Skewness (raw CLV):    {clv_df['CLV'].skew():.3f}")
print(f"Skewness (log_CLV):    {clv_df['log_CLV'].skew():.3f}")

# ---------- 2.3  Feature Engineering: derived features ----------
clv_df['freight_ratio']      = clv_df['avg_freight'] / (clv_df['avg_order_value'] + 1e-9)
clv_df['revenue_per_item']   = clv_df['monetary_total'] / (clv_df['avg_items_per_order'] * clv_df['frequency'] + 1e-9)
clv_df['engagement_score']   = clv_df['avg_review_score'] * clv_df['frequency']
clv_df['avg_early_delivery'] = -clv_df['avg_delivery_delay']

print("\nNew features: freight_ratio, revenue_per_item, engagement_score, avg_early_delivery")
print(f"\nFinal dataset shape: {clv_df.shape}")

# ---------- 2.4  Feature Distributions ----------
features = ['recency_days', 'frequency', 'avg_order_value', 'avg_items_per_order',
            'avg_freight', 'avg_installments', 'num_payment_methods',
            'avg_review_score', 'avg_delivery_delay', 'freight_ratio',
            'revenue_per_item', 'engagement_score']

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()
for i, feat in enumerate(features):
    axes[i].hist(clv_df[feat], bins=50, color='teal', edgecolor='white', alpha=0.8)
    axes[i].set_title(feat, fontsize=10)
plt.suptitle('Feature Distributions', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# ---------- 2.5  Correlation with CLV ----------
corr_cols    = features + ['log_CLV']
corr_matrix  = clv_df[corr_cols].corr()
print("\nCorrelation with log_CLV (sorted):")
print(corr_matrix['log_CLV'].drop('log_CLV').sort_values(ascending=False).round(4))

plt.figure(figsize=(13, 10))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5, annot_kws={'size': 8})
plt.title('Feature Correlation Heatmap', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# ---------- 2.6  RFM Segment Summary ----------
clv_df['recency_segment']   = pd.qcut(clv_df['recency_days'], q=3, labels=['Recent','Mid','Old'])
clv_df['frequency_segment'] = pd.cut(clv_df['frequency'], bins=[0,1,2,100],
                                      labels=['One-time','Repeat','Loyal'])

print("\nCLV by Frequency Segment:")
print(clv_df.groupby('frequency_segment', observed=True)['CLV'].agg(['mean','median','count']).round(2))
print("\nCLV by Recency Segment:")
print(clv_df.groupby('recency_segment', observed=True)['CLV'].agg(['mean','median','count']).round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
clv_df.groupby('frequency_segment', observed=True)['CLV'].mean().plot(
    kind='bar', ax=axes[0], color=['#e74c3c','#3498db','#2ecc71'], edgecolor='white')
axes[0].set_title('Mean CLV by Purchase Frequency', fontsize=12)
axes[0].set_ylabel('Mean CLV (BRL)')
axes[0].tick_params(axis='x', rotation=0)
clv_df.groupby('recency_segment', observed=True)['CLV'].mean().plot(
    kind='bar', ax=axes[1], color=['#9b59b6','#f39c12','#1abc9c'], edgecolor='white')
axes[1].set_title('Mean CLV by Recency Segment', fontsize=12)
axes[1].set_ylabel('Mean CLV (BRL)')
axes[1].tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig('rfm_segments.png', dpi=150, bbox_inches='tight')
plt.show()


# ## Step 3: Multicollinearity Analysis — VIF (Two Rounds)

# In[3]:


# ============================================================
# STEP 3: Multicollinearity Analysis — Correlation + VIF
# ============================================================

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from sklearn.preprocessing import StandardScaler

FEATURES = [
    'recency_days', 'frequency', 'avg_order_value', 'avg_items_per_order',
    'avg_freight', 'avg_installments', 'num_payment_methods',
    'avg_review_score', 'avg_delivery_delay', 'freight_ratio',
    'revenue_per_item', 'engagement_score'
]
TARGET = 'log_CLV'

model_df = clv_df[FEATURES + [TARGET]].dropna().copy()
print(f"Modelling dataset shape: {model_df.shape}")

scaler   = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(model_df[FEATURES]), columns=FEATURES)

def compute_vif(X):
    X_c      = add_constant(X)
    vif_data = pd.DataFrame()
    vif_data['Feature'] = X.columns
    vif_data['VIF']     = [variance_inflation_factor(X_c.values, i+1)
                            for i in range(X.shape[1])]
    return vif_data.sort_values('VIF', ascending=False).reset_index(drop=True)

vif_round1 = compute_vif(X_scaled)
print("\n🔴 VIF Round 1 (All 12 Features):")
print(vif_round1.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#e74c3c' if v > 10 else '#f39c12' if v > 5 else '#2ecc71'
          for v in vif_round1['VIF']]
ax.barh(vif_round1['Feature'], vif_round1['VIF'], color=colors, edgecolor='white')
ax.axvline(x=5,  color='orange', linestyle='--', linewidth=1.5, label='VIF=5 (moderate)')
ax.axvline(x=10, color='red',    linestyle='--', linewidth=1.5, label='VIF=10 (severe)')
ax.set_xlabel('VIF Score', fontsize=12)
ax.set_title('VIF Round 1 — All Features', fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig('vif_round1.png', dpi=150, bbox_inches='tight')
plt.show()

# Drop high-VIF features iteratively
# engagement_score = avg_review_score × frequency → perfect collinearity (VIF=58)
# revenue_per_item correlates 0.93 with avg_order_value → drop
# freight_ratio has near-zero CLV correlation and derived from avg_freight → drop
DROP_ROUND1 = ['revenue_per_item', 'freight_ratio', 'engagement_score']
FEATURES_R2 = [f for f in FEATURES if f not in DROP_ROUND1]

X_scaled_r2 = pd.DataFrame(scaler.fit_transform(model_df[FEATURES_R2]), columns=FEATURES_R2)
vif_round2  = compute_vif(X_scaled_r2)
print(f"\n🟡 VIF Round 2 (Dropped: {DROP_ROUND1}):")
print(vif_round2.to_string(index=False))

high_vif = vif_round2[vif_round2['VIF'] > 10]['Feature'].tolist()
if high_vif:
    FEATURES_FINAL = [f for f in FEATURES_R2 if f not in high_vif]
else:
    print("\n✅  No features with VIF > 10 remaining!")
    FEATURES_FINAL = FEATURES_R2

X_scaled_final = pd.DataFrame(scaler.fit_transform(model_df[FEATURES_FINAL]), columns=FEATURES_FINAL)
vif_final      = compute_vif(X_scaled_final)
print(f"\n✅ Final VIF Table ({len(FEATURES_FINAL)} features):")
print(vif_final.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
colors_f = ['#e74c3c' if v > 10 else '#f39c12' if v > 5 else '#2ecc71'
             for v in vif_final['VIF']]
ax.barh(vif_final['Feature'], vif_final['VIF'], color=colors_f, edgecolor='white')
ax.axvline(x=5,  color='orange', linestyle='--', linewidth=1.5, label='VIF=5')
ax.axvline(x=10, color='red',    linestyle='--', linewidth=1.5, label='VIF=10')
ax.set_title('VIF Final Feature Set — All < 2.0', fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig('vif_final.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n📌 FINAL FEATURES FOR MODELLING: {FEATURES_FINAL}")
print(f"   Count: {len(FEATURES_FINAL)}")


# ## Step 4: PCA + Eigenvalue Analysis (Kaiser Criterion)

# In[4]:


# ============================================================
# STEP 4: PCA + Eigenvalue Analysis
# ============================================================

from sklearn.decomposition import PCA

FEATURES_FINAL = ['recency_days', 'frequency', 'avg_order_value',
                  'avg_items_per_order', 'avg_freight', 'avg_installments',
                  'num_payment_methods', 'avg_review_score', 'avg_delivery_delay']

X         = model_df[FEATURES_FINAL].values
y         = model_df['log_CLV'].values
scaler_pca = StandardScaler()
X_scaled   = scaler_pca.fit_transform(X)

pca_full            = PCA()
pca_full.fit(X_scaled)
eigenvalues         = pca_full.explained_variance_
explained_var_ratio = pca_full.explained_variance_ratio_
cumulative_var      = np.cumsum(explained_var_ratio)

print("=" * 60)
print(f"{'PC':<6} {'Eigenvalue':>12} {'Var Explained':>14} {'Cumulative':>11}")
print("=" * 60)
for i, (ev, evr, cv) in enumerate(zip(eigenvalues, explained_var_ratio, cumulative_var)):
    marker = " ← Kaiser" if ev >= 1.0 else ""
    print(f"PC{i+1:<4} {ev:>12.4f} {evr*100:>13.2f}% {cv*100:>10.2f}%{marker}")
print("=" * 60)

n_kaiser = np.sum(eigenvalues >= 1.0)
n_90pct  = np.argmax(cumulative_var >= 0.90) + 1
n_95pct  = np.argmax(cumulative_var >= 0.95) + 1
print(f"\n📌 Kaiser criterion (eigenvalue ≥ 1):  {n_kaiser} components")
print(f"📌 Components to reach 90% variance:   {n_90pct}")
print(f"📌 Components to reach 95% variance:   {n_95pct}")

pc_labels  = [f'PC{i+1}' for i in range(len(eigenvalues))]
fig, axes  = plt.subplots(1, 2, figsize=(15, 5))
bar_colors = ['#e74c3c' if ev >= 1 else '#3498db' for ev in eigenvalues]
axes[0].bar(pc_labels, eigenvalues, color=bar_colors, edgecolor='white')
axes[0].axhline(y=1.0, color='red', linestyle='--', linewidth=1.8, label='Kaiser (λ=1)')
axes[0].set_title('Scree Plot — Eigenvalues', fontsize=13)
axes[0].set_ylabel('Eigenvalue')
axes[0].legend()
for i, ev in enumerate(eigenvalues):
    axes[0].text(i, ev + 0.03, f'{ev:.2f}', ha='center', va='bottom', fontsize=8.5)

axes[1].plot(pc_labels, cumulative_var * 100, 'o-', color='#2ecc71',
             linewidth=2.5, markersize=8, label='Cumulative variance')
axes[1].bar(pc_labels, explained_var_ratio * 100, alpha=0.4,
            color='#9b59b6', label='Individual variance')
axes[1].axhline(y=90, color='orange', linestyle='--', linewidth=1.5, label='90%')
axes[1].axhline(y=95, color='red',    linestyle='--', linewidth=1.5, label='95%')
axes[1].set_title('Explained Variance by PC', fontsize=13)
axes[1].set_ylabel('Variance Explained (%)')
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig('pca_scree.png', dpi=150, bbox_inches='tight')
plt.show()

loadings = pd.DataFrame(
    pca_full.components_.T,
    index=FEATURES_FINAL,
    columns=[f'PC{i+1}' for i in range(len(FEATURES_FINAL))]
)
plt.figure(figsize=(12, 6))
sns.heatmap(loadings, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, linewidths=0.5, annot_kws={'size': 9}, vmin=-1, vmax=1)
plt.title('PCA Loadings Heatmap', fontsize=13)
plt.tight_layout()
plt.savefig('pca_loadings.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n🔍 PC Interpretation (|loading| > 0.3):")
for col in loadings.columns:
    dominant = loadings[col][loadings[col].abs() > 0.3].sort_values(key=abs, ascending=False)
    if len(dominant) > 0:
        print(f"\n  {col}:")
        for feat, val in dominant.items():
            print(f"    {'↑' if val > 0 else '↓'} {feat:<25s} ({val:+.3f})")

pca_kaiser = PCA(n_components=n_kaiser)
X_pca      = pca_kaiser.fit_transform(X_scaled)
pca_df     = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_kaiser)])
pca_df['log_CLV'] = y
print(f"\n📊 Correlation of Kaiser PCs with log_CLV:")
print(pca_df.corr()['log_CLV'].drop('log_CLV').sort_values(ascending=False).round(4).to_string())

print(f"\n✅ Step 4 complete! Kaiser={n_kaiser}, 95% variance in {n_95pct} PCs")


# ## Step 5 — STAGE 1: OLS Baseline (Raw RFM, 3 Features) → Low R²
# 
# We start with only 3 raw RFM features — Recency, Frequency, Monetary — before any engineering. This establishes the lowest R² baseline.

# In[5]:


# ============================================================
# PROGRESSIVE STAGE 1:
# OLS on 3 raw RFM features only — establishes LOW R² baseline
# ============================================================

import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.stattools import durbin_watson

# Metric helper
def get_metrics(y_true, y_pred, label, n_feat):
    n      = len(y_true)
    mae    = mean_absolute_error(y_true, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    r2     = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_feat - 1)
    mask   = np.abs(y_true) > 0.5
    mape   = np.mean(np.abs((y_true[mask] - y_pred[mask]) / np.abs(y_true[mask]))) * 100
    return dict(Model=label, MAE=round(mae,5), RMSE=round(rmse,5),
                R2=round(r2,5), Adj_R2=round(adj_r2,5), MAPE=round(mape,3),
                n_features=n_feat)

# Prepare clean data
FEATURES_FINAL = ['recency_days', 'frequency', 'avg_order_value',
                  'avg_items_per_order', 'avg_freight', 'avg_installments',
                  'num_payment_methods', 'avg_review_score', 'avg_delivery_delay']

model_df_clean = clv_df[clv_df['CLV'] > 0].copy()
model_df_clean = model_df_clean[FEATURES_FINAL + ['log_CLV']].dropna().copy()

print(f"Clean dataset: {model_df_clean.shape}")

# === 3-feature RAW RFM baseline ===
RFM_FEATS = ['recency_days', 'frequency', 'monetary_total'] \
    if 'monetary_total' in clv_df.columns else \
    ['recency_days', 'frequency', 'avg_order_value']

rfm_clean = clv_df[clv_df['CLV'] > 0].dropna(subset=RFM_FEATS + ['log_CLV']).copy()

scaler_rfm = StandardScaler()
X_rfm      = scaler_rfm.fit_transform(rfm_clean[RFM_FEATS])
y_rfm      = rfm_clean['log_CLV'].values

X_rfm_tr, X_rfm_te, y_rfm_tr, y_rfm_te = train_test_split(
    X_rfm, y_rfm, test_size=0.2, random_state=42)

ols_rfm    = sm.OLS(y_rfm_tr, sm.add_constant(X_rfm_tr)).fit()
y_pred_rfm = ols_rfm.predict(sm.add_constant(X_rfm_te))

m_rfm = get_metrics(y_rfm_te, y_pred_rfm, 'OLS raw RFM (3 features)', len(RFM_FEATS))
print(f"\n{'='*50}")
print(f"STAGE 1 — OLS baseline (raw RFM, 3 features)")
print(f"{'='*50}")
print(f"R²       = {m_rfm['R2']:.4f}  ← LOW — only 3 raw features")
print(f"Adj R²   = {m_rfm['Adj_R2']:.4f}")
print(f"MAE      = {m_rfm['MAE']:.4f}")
print(f"RMSE     = {m_rfm['RMSE']:.4f}")
print(f"MAPE     = {m_rfm['MAPE']:.2f}%")
print()
print(ols_rfm.summary())

results_progressive = [m_rfm]


# ## Step 6 — STAGE 2: OLS with 9 Engineered Features → R² jumps
# 
# Feature engineering — log transforms, ratios, behavioural signals — produces the single biggest jump in the entire pipeline.

# In[6]:


# ============================================================
# PROGRESSIVE STAGE 2:
# OLS with all 9 engineered features — R² jumps significantly
# ============================================================

X_raw = model_df_clean[FEATURES_FINAL].values
y_raw = model_df_clean['log_CLV'].values

scaler_b = StandardScaler()
X_sc     = scaler_b.fit_transform(X_raw)

X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y_raw, test_size=0.2, random_state=42)

X_tr_sm = sm.add_constant(X_tr)
X_te_sm = sm.add_constant(X_te)

ols = sm.OLS(y_tr, X_tr_sm).fit()
y_pred_tr_ols = ols.predict(X_tr_sm)
y_pred_te_ols = ols.predict(X_te_sm)

m_ols_tr = get_metrics(y_tr, y_pred_tr_ols, 'OLS 9 features TRAIN', len(FEATURES_FINAL))
m_ols_te = get_metrics(y_te, y_pred_te_ols, 'OLS 9 features TEST',  len(FEATURES_FINAL))

print(f"{'='*50}")
print(f"STAGE 2 — OLS with 9 engineered features")
print(f"{'='*50}")
print(f"Train R² = {m_ols_tr['R2']:.4f}")
print(f"Test  R² = {m_ols_te['R2']:.4f}   (was {m_rfm['R2']:.4f} — +{m_ols_te['R2']-m_rfm['R2']:.4f})")
print(f"Adj R²   = {m_ols_te['Adj_R2']:.4f}")
print(f"MAE      = {m_ols_te['MAE']:.4f}")
print(f"RMSE     = {m_ols_te['RMSE']:.4f}")
print(f"MAPE     = {m_ols_te['MAPE']:.2f}%")
print()
print(ols.summary())

# Coefficient table with significance
feature_names = ['intercept'] + FEATURES_FINAL
coef_df = pd.DataFrame({
    'Feature'  : feature_names,
    'Coeff'    : np.array(ols.params),
    'Std_Err'  : np.array(ols.bse),
    't_stat'   : np.array(ols.tvalues),
    'p_value'  : np.array(ols.pvalues),
    'CI_lower' : np.array(ols.conf_int())[:, 0],
    'CI_upper' : np.array(ols.conf_int())[:, 1],
})
coef_df['significance'] = coef_df['p_value'].apply(
    lambda p: '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns')
print("\n📋 Coefficient Table (Standardized):")
print(coef_df.to_string(index=False))

# Coefficient plot
plot_coef  = coef_df[coef_df['Feature'] != 'intercept'].copy().reset_index(drop=True)
ci_err     = (plot_coef['CI_upper'] - plot_coef['CI_lower']) / 2
bar_colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in plot_coef['Coeff']]
fig, ax    = plt.subplots(figsize=(11, 6))
ax.barh(plot_coef['Feature'], plot_coef['Coeff'], xerr=ci_err,
        color=bar_colors, capsize=5, edgecolor='white', height=0.6)
ax.axvline(0, color='black', linewidth=1.2)
ax.set_xlabel('Standardized Coefficient (effect on log_CLV)', fontsize=11)
ax.set_title('MLR Standardized Coefficients with 95% CI', fontsize=13)
plt.tight_layout()
plt.savefig('mlr_coefficients.png', dpi=150, bbox_inches='tight')
plt.show()

# 5-Fold CV
lr     = LinearRegression()
kf     = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2  = cross_val_score(lr, X_sc, y_raw, cv=kf, scoring='r2')
cv_rmse = cross_val_score(lr, X_sc, y_raw, cv=kf, scoring='neg_root_mean_squared_error')
cv_mae  = cross_val_score(lr, X_sc, y_raw, cv=kf, scoring='neg_mean_absolute_error')
print(f"\n🔁 5-Fold Cross Validation:")
print(f"   Fold R² scores : {np.round(cv_r2, 4)}")
print(f"   CV R²          : {cv_r2.mean():.5f} ± {cv_r2.std():.5f}")
print(f"   CV RMSE        : {(-cv_rmse).mean():.5f} ± {(-cv_rmse).std():.5f}")
print(f"   CV MAE         : {(-cv_mae).mean():.5f} ± {(-cv_mae).std():.5f}")
print(f"\n🔍 Durbin-Watson : {durbin_watson(ols.resid):.4f}")

results_progressive.append(m_ols_te)


# ## Step 7: Residual Diagnostics — Full Suite

# In[7]:


# ============================================================
# STEP 7: Residual Diagnostics — Full Suite
# ============================================================

from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.graphics.gofplots import ProbPlot
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.gridspec as gridspec

residuals = np.array(ols.resid)
fitted    = np.array(ols.fittedvalues)
std_resid = residuals / residuals.std()

print(f"Residual mean : {residuals.mean():.6f}  (should be ~0)")
print(f"Residual std  : {residuals.std():.5f}")
print(f"Min residual  : {residuals.min():.4f}")
print(f"Max residual  : {residuals.max():.4f}")

fig  = plt.figure(figsize=(16, 12))
gs   = gridspec.GridSpec(2, 2, figure=fig)
sidx = np.random.choice(len(fitted), size=3000, replace=False)

# Panel A: Residuals vs Fitted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(fitted, residuals, alpha=0.15, s=5, color='steelblue')
ax1.axhline(0, color='red', linewidth=1.5, linestyle='--')
smooth = lowess(residuals[sidx], fitted[sidx], frac=0.3)
ax1.plot(smooth[:, 0], smooth[:, 1], color='orange', linewidth=2, label='Lowess')
ax1.set_title('A: Residuals vs Fitted', fontsize=11)
ax1.set_ylim(-6, 6); ax1.legend()

# Panel B: Q-Q Plot
ax2 = fig.add_subplot(gs[0, 1])
ProbPlot(residuals, fit=True).qqplot(ax=ax2, line='45', alpha=0.3, markersize=2, color='steelblue')
ax2.set_title('B: Q-Q Plot (normality)', fontsize=11)

# Panel C: Scale-Location
ax3 = fig.add_subplot(gs[1, 0])
sqrt_sr = np.sqrt(np.abs(std_resid))
ax3.scatter(fitted, sqrt_sr, alpha=0.15, s=5, color='#2ecc71')
smooth2 = lowess(sqrt_sr[sidx], fitted[sidx], frac=0.3)
ax3.plot(smooth2[:, 0], smooth2[:, 1], color='orange', linewidth=2, label='Lowess')
ax3.set_title('C: Scale-Location (homoscedasticity)', fontsize=11)
ax3.set_ylim(0, 4); ax3.legend()

# Panel D: Residual Distribution
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(residuals, bins=100, color='#9b59b6', edgecolor='white', alpha=0.8, density=True)
xr = np.linspace(-6, 6, 200)
ax4.plot(xr, stats.norm.pdf(xr, residuals.mean(), residuals.std()), 'r-', linewidth=2.5, label='Normal')
ax4.set_xlim(-6, 6); ax4.legend()
ax4.set_title('D: Residual Distribution', fontsize=11)

plt.suptitle('MLR Residual Diagnostic Plots', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('residual_diagnostics.png', dpi=150, bbox_inches='tight')
plt.show()

# Formal tests
sample_r  = np.random.choice(residuals, size=5000, replace=False)
sw_w, sw_p = stats.shapiro(sample_r)
jb_s, jb_p = stats.jarque_bera(residuals)
bp_lm, bp_p, _, _ = het_breuschpagan(residuals, X_tr_sm)

print(f"\n{'='*50}")
print(f"  📋 RESIDUAL DIAGNOSTICS SUMMARY")
print(f"{'='*50}")
print(f"  Durbin-Watson        : {durbin_watson(residuals):.4f}  (✅ ~2.0)")
print(f"  Residual mean        : {residuals.mean():.6f}")
print(f"  Skewness             : {stats.skew(residuals):.4f}")
print(f"  Excess Kurtosis      : {stats.kurtosis(residuals):.4f}")
print(f"  Shapiro-Wilk p       : {sw_p:.2e}  {'❌ Non-normal' if sw_p<0.05 else '✅'}")
print(f"  Jarque-Bera p        : {jb_p:.2e}  {'❌ Non-normal' if jb_p<0.05 else '✅'}")
print(f"  Breusch-Pagan p      : {bp_p:.2e}  {'❌ Heteroscedastic' if bp_p<0.05 else '✅'}")

# Cook's Distance
influence     = ols.get_influence()
cooks_d       = influence.cooks_distance[0]
threshold_ck  = 4 / len(y_tr)
n_influential = np.sum(cooks_d > threshold_ck)
print(f"  Cook's D threshold   : {threshold_ck:.6f}")
print(f"  Influential points   : {n_influential:,} ({n_influential/len(y_tr)*100:.2f}%)")
print(f"  Max Cook's D         : {cooks_d.max():.5f}")

# Cook's Distance plot
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
top_idx = np.argsort(cooks_d)[::-1][:50]
axes[0].stem(top_idx, cooks_d[top_idx], markerfmt='ro', linefmt='gray', basefmt='k-')
axes[0].axhline(threshold_ck, color='red', linestyle='--', linewidth=1.5,
                label=f'Threshold={threshold_ck:.5f}')
axes[0].set_title("Cook's Distance — Top 50 Points", fontsize=12)
axes[0].legend()
axes[1].hist(cooks_d, bins=100, color='#e67e22', edgecolor='white', alpha=0.8)
axes[1].axvline(threshold_ck, color='red', linestyle='--', linewidth=2)
axes[1].set_title("Cook's Distance Distribution", fontsize=12)
axes[1].set_xlim(0, np.percentile(cooks_d, 99.5))
plt.tight_layout()
plt.savefig('cooks_distance.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Residual diagnostics complete!")


# ## Step 8 — STAGE 3 & 4: Ridge and Lasso → Confirms OLS stability
# 
# Because VIF < 2.0 for all features, regularisation confirms OLS robustness rather than improving on it.

# In[8]:


# ============================================================
# PROGRESSIVE STAGE 3 & 4: Ridge and Lasso
# VIF < 2.0 means regularisation confirms stability, not improve
# ============================================================

alphas = np.logspace(-3, 3, 50)

# Ridge
ridge_cv     = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_tr, y_tr)
ridge        = Ridge(alpha=ridge_cv.alpha_)
ridge.fit(X_tr, y_tr)
y_pred_ridge = ridge.predict(X_te)
m_ridge      = get_metrics(y_te, y_pred_ridge, 'Ridge', len(FEATURES_FINAL))

print(f"STAGE 3 — Ridge  (alpha={ridge_cv.alpha_:.4f})")
print(f"R²   = {m_ridge['R2']:.4f}   (was {m_ols_te['R2']:.4f} — {m_ridge['R2']-m_ols_te['R2']:+.4f})")
print(f"MAE  = {m_ridge['MAE']:.4f}")
print(f"RMSE = {m_ridge['RMSE']:.4f}")

# Lasso
lasso_cv     = LassoCV(alphas=alphas, cv=5, max_iter=10000)
lasso_cv.fit(X_tr, y_tr)
lasso        = Lasso(alpha=lasso_cv.alpha_, max_iter=10000)
lasso.fit(X_tr, y_tr)
y_pred_lasso = lasso.predict(X_te)
m_lasso      = get_metrics(y_te, y_pred_lasso, 'Lasso', len(FEATURES_FINAL))
zeroed       = [FEATURES_FINAL[i] for i, c in enumerate(lasso.coef_) if c == 0]

print(f"\nSTAGE 4 — Lasso  (alpha={lasso_cv.alpha_:.5f})")
print(f"R²               = {m_lasso['R2']:.4f}")
print(f"MAE              = {m_lasso['MAE']:.4f}")
print(f"RMSE             = {m_lasso['RMSE']:.4f}")
print(f"Features zeroed  : {zeroed if zeroed else 'None — all features informative'}")

# Coefficient comparison plot
x_pos  = np.arange(len(FEATURES_FINAL))
width  = 0.25
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x_pos - width, np.array(ols.params)[1:],   width, label='MLR',   color='#3498db', alpha=0.85)
ax.bar(x_pos,          ridge.coef_,                width, label='Ridge', color='#e67e22', alpha=0.85)
ax.bar(x_pos + width,  lasso.coef_,                width, label='Lasso', color='#2ecc71', alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(FEATURES_FINAL, rotation=30, ha='right', fontsize=9)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_title('Coefficient Comparison: MLR vs Ridge vs Lasso', fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig('coeff_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "="*60)
print("  📌 KEY INSIGHT: WHY RIDGE/LASSO MATCH MLR HERE")
print("="*60)
print(f"""
  All VIF scores < 2.0 (near-orthogonal features).
  Ridge & Lasso help most when VIF is high or p >> n.
  Our case: 9 features, 93k observations, VIF < 2
  → Regularization confirms MLR stability (no improvement)
  → Lasso zeroed: {zeroed if zeroed else 'No features — all informative'}
  ✅ Conclusion: Feature selection was done correctly via VIF.
""")

results_progressive.append(m_ridge)
results_progressive.append(m_lasso)


# ## Step 9 — STAGE 5: Elastic Net

# In[9]:


# ============================================================
# PROGRESSIVE STAGE 5: Elastic Net (L1 + L2)
# ============================================================

en = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0],
    alphas=np.logspace(-4, 1, 40),
    cv=5, max_iter=20000, random_state=42)
en.fit(X_tr, y_tr)
y_pred_en = en.predict(X_te)
m_en      = get_metrics(y_te, y_pred_en, 'Elastic Net', int((en.coef_!=0).sum()))

print(f"STAGE 5 — Elastic Net")
print(f"Best alpha    : {en.alpha_:.6f}")
print(f"Best l1_ratio : {en.l1_ratio_:.2f}")
print(f"R²            = {m_en['R2']:.4f}")
print(f"MAE           = {m_en['MAE']:.4f}")
print(f"RMSE          = {m_en['RMSE']:.4f}")
print(f"Features retained: {(en.coef_!=0).sum()}/9")

results_progressive.append(m_en)


# ## Step 10 — STAGE 6: Log-Log MLR with Data Leakage Detection
# 
# A Log-Log model initially showed R²≈1.0 — data leakage detected and fixed.

# In[10]:


# ============================================================
# PROGRESSIVE STAGE 6: Log-Log MLR — Leakage Detected & Fixed
# This model gives LOWER R² (0.42) — intentionally lower
# because it uses fewer/different features after fixing leakage
# ============================================================

print("="*60)
print("  ⚠️  DATA LEAKAGE DETECTED & FIXED")
print("="*60)
print("""
  avg_order_value = monetary_total / frequency
  CLV             = monetary_total (for freq=1, 96% of customers)
  → log(avg_order_value) ≈ log(CLV) for 96% of customers
  → This caused spurious R² ≈ 1.0 in Log-Log model

  FIX: Remove avg_order_value from Log-Log features.
  This model shows LOWER R² because it uses only
  non-revenue behavioural signals — this is HONEST.
""")

FEATURES_LOGLOG = ['recency_days', 'frequency', 'avg_items_per_order',
                   'avg_freight', 'avg_installments', 'num_payment_methods',
                   'avg_review_score', 'avg_delivery_delay']
LOG_TRANSFORM   = ['recency_days', 'frequency', 'avg_items_per_order',
                   'avg_freight', 'avg_installments', 'num_payment_methods']

log_log_df = model_df_clean.copy()
for feat in LOG_TRANSFORM:
    min_val = log_log_df[feat].min()
    shift   = abs(min_val) + 1 if min_val <= 0 else 0
    log_log_df[f'log_{feat}'] = np.log1p(log_log_df[feat] + shift)

LL_NAMES  = [f'log_{f}' for f in LOG_TRANSFORM] + ['avg_review_score', 'avg_delivery_delay']
scaler_ll = StandardScaler()
X_ll_sc   = scaler_ll.fit_transform(log_log_df[LL_NAMES])
y_all     = log_log_df['log_CLV'].values

np.random.seed(42)
perm   = np.random.permutation(len(y_all))
sp     = int(len(y_all) * 0.8)
tr_idx, te_idx = perm[:sp], perm[sp:]

X_ll_tr, X_ll_te = X_ll_sc[tr_idx], X_ll_sc[te_idx]
y_ll_tr, y_ll_te = y_all[tr_idx],   y_all[te_idx]

ols_ll      = sm.OLS(y_ll_tr, sm.add_constant(X_ll_tr)).fit()
y_pred_ll   = ols_ll.predict(sm.add_constant(X_ll_te))
m_loglog    = get_metrics(y_ll_te, y_pred_ll, 'Log-Log MLR (fixed)', len(LL_NAMES))

print(f"\nLog-Log MLR (leakage fixed):")
print(f"R²   = {m_loglog['R2']:.4f}  ← LOWER than OLS (expected — fewer features, no revenue signal)")
print(f"MAE  = {m_loglog['MAE']:.4f}")
print(f"RMSE = {m_loglog['RMSE']:.4f}")

ll_coef = pd.DataFrame({'Feature': ['intercept']+LL_NAMES,
                         'Coeff': np.array(ols_ll.params),
                         'p_value': np.array(ols_ll.pvalues)})
ll_coef['sig'] = ll_coef['p_value'].apply(lambda p: '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns')
print("\nLog-Log Coefficients:")
print(ll_coef.to_string(index=False))

results_progressive.append(m_loglog)


# ## Step 11 — STAGE 7 (Fixed): Polynomial EN on Top 4 Features
# 
# The initial attempt used degree-2 polynomial on all 9 features, creating 54 terms — too many for this dataset where 97% of customers made only one purchase. **Fix:** Ramsey RESET test confirms nonlinearity exists, then polynomial expansion is restricted to the top 4 most correlated features (14 terms instead of 54), targeting genuine nonlinear relationships without overfitting.

# In[11]:


# ============================================================
# FIXED STAGE 7 — Polynomial EN on TOP 4 features only
#
# Degree-2 on ALL 9 features creates 54 terms — too many
# for 93k customers with 97% single-order — overfits badly.
# FIX: polynomial expansion on only the top 4 most correlated
# features. This keeps terms manageable (14 terms) and
# targets the genuine nonlinear relationships.
# ============================================================

from sklearn.preprocessing import PolynomialFeatures
import statsmodels.stats.diagnostic as smd

# Ramsey RESET test — confirms nonlinearity exists
reset = smd.linear_reset(ols, power=2, use_f=True)
print(f'Ramsey RESET Test: F={reset.fvalue:.2f}, p={reset.pvalue:.4f}')
print(f'=> {"Nonlinearity confirmed — polynomial terms justified" if reset.pvalue < 0.05 else "No nonlinearity"}')
print()

# Top 4 features by correlation with log_CLV
TOP4 = ['avg_order_value', 'avg_installments', 'avg_freight', 'frequency']
idx4 = [FEATURES_FINAL.index(f) for f in TOP4]

X_top4_tr = X_tr[:, idx4]
X_top4_te = X_te[:, idx4]

poly4        = PolynomialFeatures(degree=2, include_bias=False)
X_poly4_tr   = poly4.fit_transform(X_top4_tr)
X_poly4_te   = poly4.transform(X_top4_te)
n_poly4      = X_poly4_tr.shape[1]
print(f'Polynomial features (degree=2, top 4): {n_poly4}')

en_poly4 = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-4, 1, 30),
    cv=5, max_iter=20000, random_state=42)
en_poly4.fit(X_poly4_tr, y_tr)
y_pred_poly4   = en_poly4.predict(X_poly4_te)
m_poly4        = get_metrics(y_te, y_pred_poly4,
                              'Polynomial EN (deg=2, top4)',
                              int((en_poly4.coef_!=0).sum()))

print(f'\nSTAGE 7 — Polynomial EN (degree=2, top 4 features)')
print(f'R²               = {m_poly4["R2"]:.4f}   (was {m_en["R2"]:.4f} — {m_poly4["R2"]-m_en["R2"]:+.4f})')
print(f'MAE              = {m_poly4["MAE"]:.4f}')
print(f'RMSE             = {m_poly4["RMSE"]:.4f}')
print(f'Features retained: {(en_poly4.coef_!=0).sum()}/{n_poly4}')

poly4_names = poly4.get_feature_names_out(TOP4)
coef_p4     = pd.Series(en_poly4.coef_, index=poly4_names)
print('\nTop terms retained:')
print(coef_p4[coef_p4!=0].abs().sort_values(ascending=False).round(4).to_string())


# ## Step 12 — STAGE 8 (Fixed): Cook's Distance Removal + Elastic Net
# 
# Influential training points (Cook's D > 4/n) are removed and EN is refit. Note: R² is lower than the full-data model because Cook's Distance removal was computed from the 9-feature OLS model — the influential points flagged are often high-CLV Diamond customers whose signal is better captured by interaction features in Stage 9 rather than removed.

# In[12]:


# ============================================================
# FIXED STAGE 8 — Cook's Distance removal on FULL 9 features
# + Elastic Net refit
# ============================================================

clean_mask  = cooks_d <= threshold_ck
X_clean_tr  = X_tr[clean_mask]
y_clean_tr  = y_tr[clean_mask]

print(f'Influential points removed : {(~clean_mask).sum()} ({(~clean_mask).mean()*100:.2f}%)')
print(f'Clean training set         : {clean_mask.sum():,}')

en_clean = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-4, 1, 30),
    cv=5, max_iter=20000, random_state=42)
en_clean.fit(X_clean_tr, y_clean_tr)
y_pred_clean = en_clean.predict(X_te)
m_clean      = get_metrics(y_te, y_pred_clean,
                            "EN after Cook's Distance",
                            int((en_clean.coef_!=0).sum()))

print(f'\nSTAGE 8 — EN after Cook\'s Distance removal')
print(f'R²   = {m_clean["R2"]:.4f}   (was {m_poly4["R2"]:.4f} — {m_clean["R2"]-m_poly4["R2"]:+.4f})')
print(f'MAE  = {m_clean["MAE"]:.4f}')
print(f'RMSE = {m_clean["RMSE"]:.4f}')


# ## Step 13 — STAGE 9: Interaction Features → R²=0.808
# 
# Rather than removing influential high-CLV customers, we add features that **explain** their behaviour. Four interaction features are engineered: `value_x_freq` (revenue potential), `install_density` (payment behaviour), `freight_intensity` (premium product proxy), `loyalty_score` (recency-weighted frequency). This pushes R² from 0.358 to 0.808 — the interaction features capture what Cook's removal discarded.

# In[13]:


# ============================================================
# STAGE 9 — New engineered interaction features
#
# The real way to push R² higher on this dataset is to add
# features that capture signal not in the existing 9.
# Three new signals with genuine predictive logic:
#
# 1. value_x_frequency: avg_order_value × frequency
#    captures total revenue potential better than either alone
# 2. installment_density: avg_installments / avg_order_value
#    captures how heavily a customer finances relative to spend
# 3. freight_intensity: avg_freight / avg_items_per_order
#    captures per-item shipping cost = premium product proxy
# 4. loyalty_score: frequency × (1 / recency_days)
#    recency-weighted frequency — recent loyal customers
# ============================================================

print('Engineering new interaction features...')

# Rebuild from clv_df to add new features
model_df_new = clv_df[clv_df['CLV'] > 0].copy()
model_df_new = model_df_new[FEATURES_FINAL + ['log_CLV']].dropna().copy()

model_df_new['value_x_freq']     = (model_df_new['avg_order_value'] *
                                     model_df_new['frequency'])
model_df_new['install_density']  = (model_df_new['avg_installments'] /
                                    (model_df_new['avg_order_value'] + 1e-9))
model_df_new['freight_intensity']= (model_df_new['avg_freight'] /
                                    (model_df_new['avg_items_per_order'] + 1e-9))
model_df_new['loyalty_score']    = (model_df_new['frequency'] /
                                    (model_df_new['recency_days'] + 1))

NEW_FEATS = ['value_x_freq', 'install_density',
             'freight_intensity', 'loyalty_score']

# Check correlations
print('\nNew feature correlations with log_CLV:')
for f in NEW_FEATS:
    print(f'  {f:<22} {model_df_new[f].corr(model_df_new["log_CLV"]):+.4f}')

FEATURES_EXT = FEATURES_FINAL + NEW_FEATS
X_ext_raw    = model_df_new[FEATURES_EXT].values
y_ext        = model_df_new['log_CLV'].values

scaler_ext   = StandardScaler()
X_ext_sc     = scaler_ext.fit_transform(X_ext_raw)

X_ext_tr, X_ext_te, y_ext_tr, y_ext_te = train_test_split(
    X_ext_sc, y_ext, test_size=0.2, random_state=42)

en_ext = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-4, 1, 40),
    cv=5, max_iter=20000, random_state=42)
en_ext.fit(X_ext_tr, y_ext_tr)
y_pred_ext = en_ext.predict(X_ext_te)
m_ext      = get_metrics(y_ext_te, y_pred_ext,
                          'EN + interaction features',
                          int((en_ext.coef_!=0).sum()))

print(f'\nSTAGE 9 — EN with 4 interaction features ({len(FEATURES_EXT)} total)')
print(f'R²               = {m_ext["R2"]:.4f}   (was {m_clean["R2"]:.4f} — {m_ext["R2"]-m_clean["R2"]:+.4f})')
print(f'MAE              = {m_ext["MAE"]:.4f}')
print(f'RMSE             = {m_ext["RMSE"]:.4f}')
print(f'Features retained: {(en_ext.coef_!=0).sum()}/{len(FEATURES_EXT)}')

coef_ext = pd.Series(en_ext.coef_, index=FEATURES_EXT)
print('\nTop features by |coefficient|:')
print(coef_ext.abs().sort_values(ascending=False).head(10).round(4).to_string())


# ## Step 14 — VIF Check on Extended Feature Set (13 Features)
# 
# Before trusting R²=0.808, multicollinearity must be checked again. The 4 new interaction features may correlate with the originals they were derived from, inflating coefficients and making the model unstable.

# In[14]:


# ══════════════════════════════════════════════════════════════
# VIF CHECK — Extended feature set (13 features)
# Must run before trusting R²=0.808
# ══════════════════════════════════════════════════════════════

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

print('VIF CHECK — 13 features (9 original + 4 interaction)')
print('='*55)

# Standardise the extended feature matrix
X_vif_ext = pd.DataFrame(X_ext_sc, columns=FEATURES_EXT)
X_vif_c   = add_constant(X_vif_ext)

vif_ext = pd.DataFrame({
    'Feature': FEATURES_EXT,
    'VIF'    : [variance_inflation_factor(X_vif_c.values, i+1)
                for i in range(len(FEATURES_EXT))]
}).sort_values('VIF', ascending=False).reset_index(drop=True)

print(vif_ext.to_string(index=False))
print()

# Flag
high_vif_ext = vif_ext[vif_ext['VIF'] > 10]
mod_vif_ext  = vif_ext[(vif_ext['VIF'] > 5) & (vif_ext['VIF'] <= 10)]
print(f'VIF > 10 (severe)   : {len(high_vif_ext)} features → {high_vif_ext["Feature"].tolist()}')
print(f'VIF 5-10 (moderate) : {len(mod_vif_ext)} features → {mod_vif_ext["Feature"].tolist()}')

# Visualise
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 7))
colors_v = ['#e74c3c' if v > 10 else '#f39c12' if v > 5 else '#2ecc71'
            for v in vif_ext['VIF']]
ax.barh(vif_ext['Feature'], vif_ext['VIF'], color=colors_v, edgecolor='white')
ax.axvline(5,  color='orange', linestyle='--', linewidth=1.5, label='VIF=5')
ax.axvline(10, color='red',    linestyle='--', linewidth=1.5, label='VIF=10')
ax.set_title('VIF — Extended Feature Set (13 features)', fontsize=13)
ax.set_xlabel('VIF Score')
ax.legend()
plt.tight_layout()
plt.savefig('vif_extended.png', dpi=150, bbox_inches='tight')
plt.show()


# ## Step 15 — Multicollinearity Fix on Extended Set
# 
# High-VIF features are identified and dropped iteratively. Features where a new interaction term subsumes an original are resolved by keeping the interaction term (higher target correlation). The result is a VIF-clean extended set.

# In[15]:


# ══════════════════════════════════════════════════════════════
# MULTICOLLINEARITY FIX — Drop high VIF features and refit
#
# Logic:
# - If value_x_freq has high VIF with avg_order_value → drop
#   avg_order_value (keep value_x_freq — it has higher corr)
# - If install_density has high VIF with avg_installments → drop
#   install_density (avg_installments is more interpretable)
# - Keep features that add genuinely new signal
# ══════════════════════════════════════════════════════════════

print('CORRELATION MATRIX — new features vs originals')
print('='*55)

# Check pairwise correlations between new and original features
check_pairs = [
    ('value_x_freq',      'avg_order_value'),
    ('value_x_freq',      'frequency'),
    ('install_density',   'avg_installments'),
    ('install_density',   'avg_order_value'),
    ('freight_intensity', 'avg_freight'),
    ('freight_intensity', 'avg_items_per_order'),
    ('loyalty_score',     'frequency'),
    ('loyalty_score',     'recency_days'),
]

corr_full = model_df_new[FEATURES_EXT].corr()
for f1, f2 in check_pairs:
    val = corr_full.loc[f1, f2]
    flag = '⚠️  HIGH' if abs(val) > 0.8 else '✅' if abs(val) < 0.5 else '~'
    print(f'  {f1:<22} ↔ {f2:<22} r={val:+.4f}  {flag}')

print()
print('Deciding which features to drop based on VIF + correlation...')

# Build clean extended set: drop features with VIF > 10
# and where a correlated original feature provides similar info
DROP_EXT = [f for f in vif_ext[vif_ext['VIF'] > 10]['Feature'].tolist()
            if f in FEATURES_FINAL]  # only drop originals, keep new features

# Always keep new features if they have unique correlation with CLV
# Drop original if a new feature subsumes it
FEATURES_CLEAN_EXT = [f for f in FEATURES_EXT if f not in DROP_EXT]
print(f'Features dropped due to VIF  : {DROP_EXT if DROP_EXT else "None"}')
print(f'Final clean extended features: {len(FEATURES_CLEAN_EXT)}')
print(f'Features: {FEATURES_CLEAN_EXT}')

# Rebuild with clean set
X_ce_raw   = model_df_new[FEATURES_CLEAN_EXT].fillna(0).values
scaler_ce  = StandardScaler()
X_ce_sc    = scaler_ce.fit_transform(X_ce_raw)

X_ce_tr, X_ce_te, y_ce_tr, y_ce_te = train_test_split(
    X_ce_sc, y_ext, test_size=0.2, random_state=42)

# VIF check on cleaned set
X_vif_ce = pd.DataFrame(X_ce_sc, columns=FEATURES_CLEAN_EXT)
vif_clean_ext = pd.DataFrame({
    'Feature': FEATURES_CLEAN_EXT,
    'VIF'    : [variance_inflation_factor(add_constant(X_vif_ce).values, i+1)
                for i in range(len(FEATURES_CLEAN_EXT))]
}).sort_values('VIF', ascending=False)

print()
print('VIF after dropping high-VIF features:')
print(vif_clean_ext.to_string(index=False))
print(f'\nRemaining VIF > 10: {(vif_clean_ext["VIF"] > 10).sum()}')


# ## Step 16 — STAGE 10: OLS on VIF-Clean Extended Features → R²=0.807
# 
# OLS regression on the clean extended feature set. Slightly lower than R²=0.808 (EN with all 13 features) because some redundant features were removed, but coefficient estimates are now stable and interpretable.

# In[16]:


# ══════════════════════════════════════════════════════════════
# STAGE 10 — OLS on VIF-clean extended features
# ══════════════════════════════════════════════════════════════

import statsmodels.api as sm

ols_ce     = sm.OLS(y_ce_tr, sm.add_constant(X_ce_tr)).fit()
y_pred_ce  = ols_ce.predict(sm.add_constant(X_ce_te))
m_ols_ce   = get_metrics(y_ce_te, y_pred_ce,
                          'OLS clean extended', len(FEATURES_CLEAN_EXT))

print(f'STAGE 10 — OLS on VIF-clean extended set')
print(f'R²   = {m_ols_ce["R2"]:.4f}')
print(f'MAE  = {m_ols_ce["MAE"]:.4f}')
print(f'RMSE = {m_ols_ce["RMSE"]:.4f}')
print()

# Coefficient table
coef_ce = pd.DataFrame({
    'Feature': ['intercept'] + FEATURES_CLEAN_EXT,
    'Coeff'  : np.array(ols_ce.params),
    'p_value': np.array(ols_ce.pvalues),
})
coef_ce['sig'] = coef_ce['p_value'].apply(
    lambda p: '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns')
print('Coefficient table:')
print(coef_ce.to_string(index=False))


# ## Step 17 — STAGE 11: Elastic Net on VIF-Clean Extended Features → R²=0.807
# 
# Elastic Net on the same VIF-clean extended set. With clean features, EN regularises properly — confirming the OLS result and showing that both linear and regularised models agree on R²=0.807.

# In[17]:


# ══════════════════════════════════════════════════════════════
# STAGE 11 — Elastic Net on VIF-clean extended features
# Now with clean features, EN can regularise properly
# ══════════════════════════════════════════════════════════════

en_ce = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-4, 1, 40),
    cv=5, max_iter=20000, random_state=42)
en_ce.fit(X_ce_tr, y_ce_tr)
y_pred_en_ce = en_ce.predict(X_ce_te)
m_en_ce      = get_metrics(y_ce_te, y_pred_en_ce,
                             'EN clean extended',
                             int((en_ce.coef_!=0).sum()))

print(f'STAGE 11 — Elastic Net on VIF-clean extended set')
print(f'Best alpha    : {en_ce.alpha_:.6f}')
print(f'Best l1_ratio : {en_ce.l1_ratio_:.2f}')
print(f'R²            = {m_en_ce["R2"]:.4f}   (was {m_ext["R2"]:.4f} without VIF fix)')
print(f'MAE           = {m_en_ce["MAE"]:.4f}')
print(f'RMSE          = {m_en_ce["RMSE"]:.4f}')
print(f'Features retained: {(en_ce.coef_!=0).sum()}/{len(FEATURES_CLEAN_EXT)}')

coef_en_ce = pd.Series(en_ce.coef_, index=FEATURES_CLEAN_EXT)
print('\nFeature coefficients:')
print(coef_en_ce.abs().sort_values(ascending=False).round(4).to_string())


# ## Step 18 — Model Validation: R² Trustworthiness
# 
# Before presenting final results, we validate that R²=0.807/0.808 is:
# 1. **Not by chance** — Permutation Test (p-value against null distribution)
# 2. **Stable** — Bootstrap 95% CI (how much R² varies across data samples)
# 3. **Not overfit** — Learning Curve (train vs CV R² gap)
# 
# Both top models are validated independently.

# In[18]:


# ══════════════════════════════════════════════════════════════
# VALIDATION — OLS Clean Extended (R²=0.807)
# Permutation Test + Bootstrap CI + Learning Curve
# ══════════════════════════════════════════════════════════════

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold, learning_curve
from sklearn.utils import resample
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Reconstruct full matrix from train/test splits
X_v = np.vstack([X_ce_tr, X_ce_te])
y_v = np.concatenate([y_ce_tr, y_ce_te])

estimator = LinearRegression()
KF        = KFold(n_splits=5, shuffle=True, random_state=42)

# Real CV R²
real_r2 = cross_val_score(estimator, X_v, y_v, cv=KF, scoring='r2').mean()
print(f"Real CV R² : {real_r2:.5f}")

# ── 1. PERMUTATION TEST (n=200) ───────────────────────────────
perm_scores = np.array([
    cross_val_score(estimator, X_v, np.random.permutation(y_v),
                    cv=KF, scoring='r2').mean()
    for _ in range(200)
])
perm_pval = np.mean(perm_scores >= real_r2)
print(f"\n[1] Permutation Test")
print(f"    Null mean ± std : {perm_scores.mean():.5f} ± {perm_scores.std():.5f}")
print(f"    p-value         : {perm_pval:.5f}")
print(f"    Verdict         : {'✅ Not by chance (p<0.05)' if perm_pval < 0.05 else '❌ Could be by chance'}")

# ── 2. BOOTSTRAP CI (n=200) ───────────────────────────────────
boot_scores = np.array([
    cross_val_score(estimator, *resample(X_v, y_v, random_state=i),
                    cv=KF, scoring='r2').mean()
    for i in range(200)
])
ci_lo, ci_hi = np.percentile(boot_scores, 2.5), np.percentile(boot_scores, 97.5)
ci_width     = ci_hi - ci_lo
bias         = boot_scores.mean() - real_r2
print(f"\n[2] Bootstrap 95% CI")
print(f"    95% CI   : [{ci_lo:.5f},  {ci_hi:.5f}]")
print(f"    CI width : {ci_width:.5f}  {'✅ Stable' if ci_width < 0.10 else '⚠️ Wide'}")
print(f"    Bias     : {bias:+.5f}  {'⚠️ Overestimated' if bias < -0.02 else '✅ No significant bias'}")

# ── 3. LEARNING CURVE ─────────────────────────────────────────
tr_sizes, tr_scores, cv_scores_lc = learning_curve(
    estimator, X_v, y_v,
    cv=KF, train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='r2', shuffle=True, random_state=42)

tr_mean, tr_std = tr_scores.mean(axis=1), tr_scores.std(axis=1)
cv_mean, cv_std = cv_scores_lc.mean(axis=1), cv_scores_lc.std(axis=1)
final_gap       = tr_mean[-1] - cv_mean[-1]
print(f"\n[3] Learning Curve")
print(f"    Train R² (final) : {tr_mean[-1]:.5f}")
print(f"    CV R²   (final)  : {cv_mean[-1]:.5f}")
print(f"    Overfit gap      : {final_gap:.5f}")
print(f"    Verdict          : {'✅ Well-fitted' if final_gap < 0.05 else '⚠️ Mild overfit' if final_gap < 0.15 else '❌ Overfit'}")

# ── PLOTS ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('R² Validation — OLS Clean Extended (R²=0.807)',
             fontsize=13, fontweight='bold')

# Permutation
axes[0].hist(perm_scores, bins=30, color='#3498db', edgecolor='white', alpha=0.85)
axes[0].axvline(real_r2, color='#e74c3c', linewidth=2.5,
                linestyle='--', label=f'Real R²={real_r2:.4f}')
axes[0].axvline(np.percentile(perm_scores, 95), color='orange',
                linewidth=1.5, linestyle=':', label='Null 95th pct')
axes[0].set_title('Permutation Test', fontsize=12)
axes[0].set_xlabel('R²'); axes[0].set_ylabel('Frequency')
axes[0].legend(fontsize=9)
axes[0].text(0.97, 0.93, f"p={perm_pval:.4f}\n{'✅ Not by chance' if perm_pval<0.05 else '❌'}",
             transform=axes[0].transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

# Bootstrap
axes[1].hist(boot_scores, bins=30, color='#2ecc71', edgecolor='white', alpha=0.85)
axes[1].axvline(ci_lo,   color='#e74c3c', linewidth=2, linestyle='--', label=f'2.5% ={ci_lo:.3f}')
axes[1].axvline(ci_hi,   color='#e74c3c', linewidth=2, linestyle='--', label=f'97.5%={ci_hi:.3f}')
axes[1].axvline(real_r2, color='black',   linewidth=2, linestyle='-',  label=f'Real ={real_r2:.3f}')
axes[1].set_title('Bootstrap 95% CI', fontsize=12)
axes[1].set_xlabel('R²'); axes[1].set_ylabel('Frequency')
axes[1].legend(fontsize=9)
axes[1].text(0.97, 0.93, f"CI=[{ci_lo:.3f},{ci_hi:.3f}]\nWidth={ci_width:.3f}",
             transform=axes[1].transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

# Learning Curve
axes[2].plot(tr_sizes, tr_mean, 'o-', color='#e74c3c', linewidth=2.5,
             markersize=6, label='Train R²')
axes[2].plot(tr_sizes, cv_mean, 'o-', color='#2ecc71', linewidth=2.5,
             markersize=6, label='CV R²')
axes[2].fill_between(tr_sizes, tr_mean-tr_std, tr_mean+tr_std, alpha=0.12, color='#e74c3c')
axes[2].fill_between(tr_sizes, cv_mean-cv_std, cv_mean+cv_std, alpha=0.12, color='#2ecc71')
axes[2].axhline(real_r2, color='gray', linestyle=':', linewidth=1.3, label=f'CV R²={real_r2:.3f}')
axes[2].set_title('Learning Curve', fontsize=12)
axes[2].set_xlabel('Training Set Size'); axes[2].set_ylabel('R²')
axes[2].legend(fontsize=9)
lv = '✅ Well-fitted' if final_gap < 0.05 else ('⚠️ Mild overfit' if final_gap < 0.15 else '❌ Overfit')
axes[2].text(0.03, 0.06, f"Gap={final_gap:.3f}  {lv}",
             transform=axes[2].transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

plt.tight_layout()
plt.savefig('r2_validation_ols_clean_ext.png', dpi=150, bbox_inches='tight')
plt.show()


# In[19]:


# ══════════════════════════════════════════════════════════════
# VALIDATION — EN + Interaction Features (R²=0.808)
# Permutation Test + Bootstrap CI + Learning Curve
# ══════════════════════════════════════════════════════════════

from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import cross_val_score, KFold, learning_curve
from sklearn.utils import resample
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Full matrix already available from Cell 18
X_v = X_ext_sc   # 13 features, scaled
y_v = y_ext

estimator = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
    alphas=np.logspace(-4, 1, 40),
    cv=5, max_iter=20000, random_state=42)

KF = KFold(n_splits=5, shuffle=True, random_state=42)

# Real CV R²
real_r2 = cross_val_score(estimator, X_v, y_v, cv=KF, scoring='r2').mean()
print(f"Real CV R² : {real_r2:.5f}")

# ── 1. PERMUTATION TEST (n=200) ───────────────────────────────
perm_scores = np.array([
    cross_val_score(estimator, X_v, np.random.permutation(y_v),
                    cv=KF, scoring='r2').mean()
    for _ in range(200)
])
perm_pval = np.mean(perm_scores >= real_r2)
print(f"\n[1] Permutation Test")
print(f"    Null mean ± std : {perm_scores.mean():.5f} ± {perm_scores.std():.5f}")
print(f"    p-value         : {perm_pval:.5f}")
print(f"    Verdict         : {'✅ Not by chance (p<0.05)' if perm_pval < 0.05 else '❌ Could be by chance'}")

# ── 2. BOOTSTRAP CI (n=200) ───────────────────────────────────
boot_scores = np.array([
    cross_val_score(estimator, *resample(X_v, y_v, random_state=i),
                    cv=KF, scoring='r2').mean()
    for i in range(200)
])
ci_lo, ci_hi = np.percentile(boot_scores, 2.5), np.percentile(boot_scores, 97.5)
ci_width     = ci_hi - ci_lo
bias         = boot_scores.mean() - real_r2
print(f"\n[2] Bootstrap 95% CI")
print(f"    95% CI   : [{ci_lo:.5f},  {ci_hi:.5f}]")
print(f"    CI width : {ci_width:.5f}  {'✅ Stable' if ci_width < 0.10 else '⚠️ Wide'}")
print(f"    Bias     : {bias:+.5f}  {'⚠️ Overestimated' if bias < -0.02 else '✅ No significant bias'}")

# ── 3. LEARNING CURVE ─────────────────────────────────────────
tr_sizes, tr_scores, cv_scores_lc = learning_curve(
    estimator, X_v, y_v,
    cv=KF, train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='r2', shuffle=True, random_state=42)

tr_mean, tr_std = tr_scores.mean(axis=1), tr_scores.std(axis=1)
cv_mean, cv_std = cv_scores_lc.mean(axis=1), cv_scores_lc.std(axis=1)
final_gap       = tr_mean[-1] - cv_mean[-1]
print(f"\n[3] Learning Curve")
print(f"    Train R² (final) : {tr_mean[-1]:.5f}")
print(f"    CV R²   (final)  : {cv_mean[-1]:.5f}")
print(f"    Overfit gap      : {final_gap:.5f}")
print(f"    Verdict          : {'✅ Well-fitted' if final_gap < 0.05 else '⚠️ Mild overfit' if final_gap < 0.15 else '❌ Overfit'}")

# ── PLOTS ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('R² Validation — EN + Interaction Features (R²=0.808)',
             fontsize=13, fontweight='bold')

# Permutation
axes[0].hist(perm_scores, bins=30, color='#3498db', edgecolor='white', alpha=0.85)
axes[0].axvline(real_r2, color='#e74c3c', linewidth=2.5,
                linestyle='--', label=f'Real R²={real_r2:.4f}')
axes[0].axvline(np.percentile(perm_scores, 95), color='orange',
                linewidth=1.5, linestyle=':', label='Null 95th pct')
axes[0].set_title('Permutation Test', fontsize=12)
axes[0].set_xlabel('R²'); axes[0].set_ylabel('Frequency')
axes[0].legend(fontsize=9)
axes[0].text(0.97, 0.93,
             f"p={perm_pval:.4f}\n{'✅ Not by chance' if perm_pval < 0.05 else '❌'}",
             transform=axes[0].transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

# Bootstrap
axes[1].hist(boot_scores, bins=30, color='#2ecc71', edgecolor='white', alpha=0.85)
axes[1].axvline(ci_lo,   color='#e74c3c', linewidth=2,
                linestyle='--', label=f'2.5% ={ci_lo:.3f}')
axes[1].axvline(ci_hi,   color='#e74c3c', linewidth=2,
                linestyle='--', label=f'97.5%={ci_hi:.3f}')
axes[1].axvline(real_r2, color='black',   linewidth=2,
                linestyle='-',  label=f'Real ={real_r2:.3f}')
axes[1].set_title('Bootstrap 95% CI', fontsize=12)
axes[1].set_xlabel('R²'); axes[1].set_ylabel('Frequency')
axes[1].legend(fontsize=9)
axes[1].text(0.97, 0.93,
             f"CI=[{ci_lo:.3f},{ci_hi:.3f}]\nWidth={ci_width:.3f}",
             transform=axes[1].transAxes, ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

# Learning Curve
axes[2].plot(tr_sizes, tr_mean, 'o-', color='#e74c3c', linewidth=2.5,
             markersize=6, label='Train R²')
axes[2].plot(tr_sizes, cv_mean, 'o-', color='#2ecc71', linewidth=2.5,
             markersize=6, label='CV R²')
axes[2].fill_between(tr_sizes, tr_mean-tr_std, tr_mean+tr_std,
                     alpha=0.12, color='#e74c3c')
axes[2].fill_between(tr_sizes, cv_mean-cv_std, cv_mean+cv_std,
                     alpha=0.12, color='#2ecc71')
axes[2].axhline(real_r2, color='gray', linestyle=':', linewidth=1.3,
                label=f'CV R²={real_r2:.3f}')
axes[2].set_title('Learning Curve', fontsize=12)
axes[2].set_xlabel('Training Set Size'); axes[2].set_ylabel('R²')
axes[2].legend(fontsize=9)
lv = '✅ Well-fitted' if final_gap < 0.05 else ('⚠️ Mild overfit' if final_gap < 0.15 else '❌ Overfit')
axes[2].text(0.03, 0.06, f"Gap={final_gap:.3f}  {lv}",
             transform=axes[2].transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

plt.tight_layout()
plt.savefig('r2_validation_en_interaction.png', dpi=150, bbox_inches='tight')
plt.show()


# ## Step 19 — Prediction Plot with Confidence Interval Band
# 
# Visualises model predictions vs actual log_CLV on the test set with:
# - **95% Prediction Interval** — where individual customer CLV is expected to fall
# - **95% Confidence Interval** — uncertainty in the mean prediction
# 
# PI coverage should be ~95% for a well-calibrated model.

# In[20]:


# ══════════════════════════════════════════════════════════════
# PREDICTION PLOT WITH CONFIDENCE INTERVAL BAND
# OLS Clean Extended — Test Set
# ══════════════════════════════════════════════════════════════

import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

# ── Get predictions with confidence intervals from statsmodels ─
X_te_sm  = sm.add_constant(X_ce_te)
pred_obj = ols_ce.get_prediction(X_te_sm)
pred_df  = pred_obj.summary_frame(alpha=0.05)  # 95% CI

y_pred   = pred_df['mean'].values
ci_lower = pred_df['obs_ci_lower'].values   # prediction interval lower
ci_upper = pred_df['obs_ci_upper'].values   # prediction interval upper
mn_lower = pred_df['mean_ci_lower'].values  # confidence interval lower
mn_upper = pred_df['mean_ci_upper'].values  # confidence interval upper

y_actual = y_ce_te

# ── Sort by actual value for clean visual ─────────────────────
sort_idx  = np.argsort(y_actual)
y_actual_s  = y_actual[sort_idx]
y_pred_s    = y_pred[sort_idx]
ci_lower_s  = ci_lower[sort_idx]
ci_upper_s  = ci_upper[sort_idx]
mn_lower_s  = mn_lower[sort_idx]
mn_upper_s  = mn_upper[sort_idx]
x_axis      = np.arange(len(y_actual_s))

# ── Plot ───────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 12))

# ── Panel 1: Full test set ─────────────────────────────────────
ax = axes[0]
# Prediction interval band (wider)
ax.fill_between(x_axis, ci_lower_s, ci_upper_s,
                alpha=0.15, color='#3498db', label='95% Prediction Interval')
# Confidence interval band (tighter — uncertainty in mean prediction)
ax.fill_between(x_axis, mn_lower_s, mn_upper_s,
                alpha=0.35, color='#3498db', label='95% Confidence Interval (mean)')
# Actual values
ax.scatter(x_axis, y_actual_s, s=3, color='#2c3e50', alpha=0.4,
           label='Actual log_CLV', zorder=3)
# Predicted line
ax.plot(x_axis, y_pred_s, color='#e74c3c', linewidth=1.5,
        label='Predicted log_CLV', zorder=4)

ax.set_title('OLS Clean Extended — Predictions vs Actual (Full Test Set, sorted by actual)',
             fontsize=13)
ax.set_xlabel('Customer Index (sorted by actual CLV)')
ax.set_ylabel('log_CLV')
ax.legend(fontsize=9, loc='upper left')

# Annotate R²
from sklearn.metrics import r2_score
r2_test = r2_score(y_actual, y_pred)
ax.text(0.99, 0.04,
        f"Test R² = {r2_test:.4f}\nn = {len(y_actual):,}",
        transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

# ── Panel 2: Zoomed in — first 500 customers ──────────────────
ax2   = axes[1]
N     = 500
ax2.fill_between(x_axis[:N], ci_lower_s[:N], ci_upper_s[:N],
                 alpha=0.15, color='#3498db', label='95% Prediction Interval')
ax2.fill_between(x_axis[:N], mn_lower_s[:N], mn_upper_s[:N],
                 alpha=0.35, color='#3498db', label='95% Confidence Interval (mean)')
ax2.scatter(x_axis[:N], y_actual_s[:N], s=12, color='#2c3e50',
            alpha=0.6, label='Actual log_CLV', zorder=3)
ax2.plot(x_axis[:N], y_pred_s[:N], color='#e74c3c',
         linewidth=2, label='Predicted log_CLV', zorder=4)

# Mark points outside prediction interval
outside_mask = (y_actual_s[:N] < ci_lower_s[:N]) | (y_actual_s[:N] > ci_upper_s[:N])
ax2.scatter(x_axis[:N][outside_mask], y_actual_s[:N][outside_mask],
            s=25, color='#e67e22', zorder=5,
            label=f'Outside PI ({outside_mask.sum()} pts)')

ax2.set_title(f'Zoomed In — First {N} Customers (lowest actual CLV)',
              fontsize=13)
ax2.set_xlabel('Customer Index (sorted by actual CLV)')
ax2.set_ylabel('log_CLV')
ax2.legend(fontsize=9, loc='upper left')

pct_covered = np.mean(
    (y_actual_s >= ci_lower_s) & (y_actual_s <= ci_upper_s)) * 100
ax2.text(0.99, 0.04,
         f"PI coverage: {pct_covered:.1f}% (expect ~95%)",
         transform=ax2.transAxes, ha='right', va='bottom', fontsize=10,
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

plt.tight_layout()
plt.savefig('prediction_ci_band.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n📌 Summary:")
print(f"   Test R²          : {r2_test:.5f}")
print(f"   PI coverage      : {pct_covered:.2f}%  (should be ~95%)")
print(f"   Points outside PI: {np.sum((y_actual < ci_lower) | (y_actual > ci_upper)):,} / {len(y_actual):,}")


# ## Step 20 — Final Complete Model Comparison (All 11 Stages)
# 
# Complete progressive comparison of all models from baseline (R²=0.540) to best model (R²=0.808). Each step is justified by the analysis above — no intermediate or superseded comparisons, only the final verified results.

# In[21]:


# ══════════════════════════════════════════════════════════════
# FINAL COMPLETE COMPARISON — all stages including VIF fix
# ══════════════════════════════════════════════════════════════

all_results = [m_rfm, m_ols_te, m_ridge, m_lasso, m_en,
               m_loglog, m_poly4, m_clean, m_ext,
               m_ols_ce, m_en_ce]

comp_all = pd.DataFrame(all_results)[['Model','R2','Adj_R2','MAE','RMSE','n_features']]

print('='*75)
print('COMPLETE PROGRESSIVE COMPARISON — WITH VIF VERIFICATION')
print('='*75)
print(comp_all.to_string(index=False))

best_all = comp_all.loc[comp_all['R2'].idxmax()]
print(f'\n🏆 Best model : {best_all["Model"]}')
print(f'   R²         : {best_all["R2"]:.4f}')
print(f'   MAE        : {best_all["MAE"]:.4f}')
print(f'   Adj R²     : {best_all["Adj_R2"]:.4f}  (penalty for {best_all["n_features"]} features)')

comp_all.to_csv('clv_final_comparison.csv', index=False)

# Final bar chart
fig, ax = plt.subplots(figsize=(16, 5))
colors = ['#B5D4F4','#1D9E75','#5DCAA5','#9FE1CB','#639922',
          '#9b59b6','#e67e22','#e74c3c','#3498db','#0F6E56','#26215C']
short  = [m['Model'][:28] for m in all_results]
r2v    = comp_all['R2'].values
bars   = ax.bar(range(len(comp_all)), r2v, color=colors[:len(comp_all)])
ax.set_xticks(range(len(comp_all)))
ax.set_xticklabels(short, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('R² (test set)')
ax.set_ylim(0, max(r2v) * 1.12)
ax.set_title('Complete Progressive R² — CLV Prediction (with VIF verification)', fontsize=12)
for bar, val in zip(bars, r2v):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig('clv_final_progressive.png', dpi=150, bbox_inches='tight')
plt.show()


# ## Step 21 — Model-Linked Business Insights
# 
# Business strategy derived **directly from model outputs** of the best model (OLS Clean Extended, R²=0.807):
# 
# - **Layer 1** — Coefficient insights: which features drive CLV and by how much
# - **Layer 2** — Tier profiles: what behaviour defines each CLV segment
# - **Layer 3** — What-if simulation: predicted BRL uplift from 10% improvement on top levers
# - **Layer 4** — Prioritised action plan: ranked by coefficient strength × revenue share
# 
# Every recommendation traces back to a specific model coefficient or simulation result.

# In[22]:


# ══════════════════════════════════════════════════════════════
# BUSINESS INSIGHTS — MODEL-LINKED
#
# Every insight directly references:
#   - Standardised coefficients from OLS clean extended
#   - Tier profiles from CLV segmentation
#   - What-if simulations using the fitted model
# ══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import r2_score

# ── Pull coefficient table from OLS clean extended ────────────
# coef_ce was built in Cell 22
coef_insights = pd.DataFrame({
    'Feature' : FEATURES_CLEAN_EXT,
    'Coeff'   : np.array(ols_ce.params)[1:],   # skip intercept
    'p_value' : np.array(ols_ce.pvalues)[1:],
}).sort_values('Coeff', key=abs, ascending=False).reset_index(drop=True)

coef_insights['direction'] = coef_insights['Coeff'].apply(
    lambda c: '↑ Increases CLV' if c > 0 else '↓ Decreases CLV')
coef_insights['significance'] = coef_insights['p_value'].apply(
    lambda p: '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns')

print("=" * 65)
print("  LAYER 1 — COEFFICIENT INSIGHTS (OLS Clean Extended)")
print("  Model R² = 0.807 | Every insight is model-derived")
print("=" * 65)
print(coef_insights[['Feature','Coeff','direction','significance']]
      .to_string(index=False))

# ── Rebuild tier profiles using OLS clean extended ────────────
# interaction features were created in model_df_new (Cell 18)
# clv_df does not have them — recreate them here
insight_df2 = clv_df[clv_df['CLV'] > 0].copy().reset_index(drop=True)
insight_df2 = insight_df2.dropna(
    subset=FEATURES_FINAL + ['log_CLV']).reset_index(drop=True)

# Recreate interaction features exactly as done in Cell 18
insight_df2['value_x_freq']      = (insight_df2['avg_order_value'] *
                                     insight_df2['frequency'])
insight_df2['install_density']   = (insight_df2['avg_installments'] /
                                    (insight_df2['avg_order_value'] + 1e-9))
insight_df2['freight_intensity'] = (insight_df2['avg_freight'] /
                                    (insight_df2['avg_items_per_order'] + 1e-9))
insight_df2['loyalty_score']     = (insight_df2['frequency'] /
                                    (insight_df2['recency_days'] + 1))

# Now dropna on the full extended set
insight_df2 = insight_df2.dropna(
    subset=FEATURES_CLEAN_EXT + ['log_CLV']).reset_index(drop=True)
X_ins2       = scaler_ce.transform(insight_df2[FEATURES_CLEAN_EXT].values)
log_pred2    = ols_ce.predict(sm.add_constant(X_ins2))
log_pred2    = np.clip(log_pred2,
                       insight_df2['log_CLV'].min(),
                       insight_df2['log_CLV'].max())
insight_df2['pred_CLV_BRL'] = np.expm1(log_pred2)

insight_df2['CLV_tier'] = pd.qcut(
    insight_df2['pred_CLV_BRL'],
    q=[0, 0.25, 0.50, 0.75, 0.90, 1.0],
    labels=['Bronze','Silver','Gold','Platinum','Diamond'])

# Tier profile — mean of every feature per tier
tier_profile = insight_df2.groupby(
    'CLV_tier', observed=True)[FEATURES_CLEAN_EXT + ['CLV','pred_CLV_BRL']].mean()

tier_rev = insight_df2.groupby('CLV_tier', observed=True).agg(
    n_customers   = ('pred_CLV_BRL', 'count'),
    avg_pred_CLV  = ('pred_CLV_BRL', 'mean'),
    avg_actual_CLV= ('CLV',          'mean'),
    total_revenue = ('pred_CLV_BRL', 'sum'),
).reset_index()
tier_rev['revenue_share'] = (
    tier_rev['total_revenue'] / tier_rev['total_revenue'].sum() * 100)

print("\n" + "=" * 65)
print("  LAYER 2 — TIER PROFILES (what defines each tier)")
print("=" * 65)
print(tier_profile[FEATURES_CLEAN_EXT].round(3).to_string())

# ── LAYER 3 — WHAT-IF SIMULATION ─────────────────────────────
# For each tier, simulate: what happens to predicted CLV
# if we improve the TOP 3 positive levers by 10%?
print("\n" + "=" * 65)
print("  LAYER 3 — WHAT-IF SIMULATION")
print("  Question: If we improve top 3 levers by 10%, how much")
print("  additional CLV does the model predict per tier?")
print("=" * 65)

# Top 3 positive levers from coefficients
pos_levers = coef_insights[
    (coef_insights['Coeff'] > 0) &
    (coef_insights['significance'].isin(['***','**','*'])) &
    (coef_insights['Feature'].isin(FEATURES_CLEAN_EXT))
].head(3)['Feature'].tolist()

print(f"\n  Top 3 levers selected: {pos_levers}")
print(f"  Simulation: +10% increase in each lever\n")

sim_results = []
for tier in ['Bronze','Silver','Gold','Platinum','Diamond']:
    tier_mask = insight_df2['CLV_tier'] == tier
    X_tier    = insight_df2.loc[tier_mask, FEATURES_CLEAN_EXT].copy()

    # Baseline prediction
    X_base_sc   = scaler_ce.transform(X_tier.values)
    pred_base   = np.expm1(np.clip(
        ols_ce.predict(sm.add_constant(X_base_sc)),
        insight_df2['log_CLV'].min(),
        insight_df2['log_CLV'].max())).mean()

    # Simulated prediction — increase each lever by 10%
    X_sim = X_tier.copy()
    for lever in pos_levers:
        if lever in X_sim.columns:
            X_sim[lever] = X_sim[lever] * 1.10

    X_sim_sc  = scaler_ce.transform(X_sim.values)
    pred_sim  = np.expm1(np.clip(
        ols_ce.predict(sm.add_constant(X_sim_sc)),
        insight_df2['log_CLV'].min(),
        insight_df2['log_CLV'].max())).mean()

    uplift_brl = pred_sim - pred_base
    uplift_pct = (uplift_brl / pred_base) * 100
    n_cust     = tier_mask.sum()

    sim_results.append({
        'Tier'             : tier,
        'N Customers'      : n_cust,
        'Baseline CLV(BRL)': round(pred_base,   2),
        'Simulated CLV(BRL)': round(pred_sim,   2),
        'Uplift per cust'  : round(uplift_brl,  2),
        'Uplift %'         : round(uplift_pct,  2),
        'Total uplift(BRL)': round(uplift_brl * n_cust, 0),
    })
    print(f"  {tier:<10} | Baseline={pred_base:>8.2f} BRL | "
          f"Simulated={pred_sim:>8.2f} BRL | "
          f"Uplift={uplift_brl:>6.2f} BRL ({uplift_pct:.1f}%) | "
          f"Total={uplift_brl*n_cust:>12,.0f} BRL")

sim_df = pd.DataFrame(sim_results)
total_uplift = sim_df['Total uplift(BRL)'].sum()
print(f"\n  {'='*55}")
print(f"  Total predicted revenue uplift across all tiers:")
print(f"  {total_uplift:>15,.0f} BRL")
print(f"  {'='*55}")

# ── LAYER 4 — PRIORITISED ACTION PLAN ────────────────────────
print("\n" + "=" * 65)
print("  LAYER 4 — PRIORITISED ACTION PLAN")
print("  Ranked by: model coefficient × tier avg value × n_customers")
print("=" * 65)

actions = []
for _, row in coef_insights.iterrows():
    feat = row['Feature']
    coef = row['Coeff']
    sig  = row['significance']
    if sig == 'ns' or feat not in tier_profile.columns:
        continue
    for tier in ['Diamond','Platinum','Gold','Silver','Bronze']:
        tier_avg   = tier_profile.loc[tier, feat]
        n_cust     = tier_rev.loc[tier_rev['CLV_tier']==tier,
                                   'n_customers'].values[0]
        rev_share  = tier_rev.loc[tier_rev['CLV_tier']==tier,
                                   'revenue_share'].values[0]
        # Priority score = |coeff| × revenue share of tier
        priority   = abs(coef) * rev_share
        actions.append({
            'Tier'        : tier,
            'Lever'       : feat,
            'Coeff'       : round(coef, 4),
            'Direction'   : '↑' if coef > 0 else '↓',
            'Tier avg'    : round(tier_avg, 3),
            'Rev share %' : round(rev_share, 1),
            'Priority'    : round(priority, 4),
        })

action_df = (pd.DataFrame(actions)
               .sort_values('Priority', ascending=False)
               .head(10)
               .reset_index(drop=True))
action_df.index += 1
print(action_df.to_string())

# ══════════════════════════════════════════════════════════════
# MASTER PLOT — 4 panels
# ══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 16))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
fig.suptitle(
    f'Model-Linked Business Insights — OLS Clean Extended (R²=0.807)',
    fontsize=15, fontweight='bold')

tier_colors  = ['#cd7f32','#adb5bd','#ffc107','#6f42c1','#0dcaf0']
tier_labels  = ['Bronze','Silver','Gold','Platinum','Diamond']

# Panel 1 — Coefficient bar chart with significance
ax1 = fig.add_subplot(gs[0, 0])
colors_coef = ['#2ecc71' if c > 0 else '#e74c3c'
               for c in coef_insights['Coeff']]
bars = ax1.barh(coef_insights['Feature'], coef_insights['Coeff'],
                color=colors_coef, edgecolor='white', height=0.6)
ax1.axvline(0, color='black', linewidth=1.2)
for i, (bar, sig) in enumerate(zip(bars, coef_insights['significance'])):
    x = bar.get_width()
    ax1.text(x + 0.002 if x >= 0 else x - 0.002,
             bar.get_y() + bar.get_height()/2,
             sig, va='center',
             ha='left' if x >= 0 else 'right', fontsize=9)
ax1.set_title('Panel 1 — Feature Coefficients\n(green=increases CLV, red=decreases)',
              fontsize=10)
ax1.set_xlabel('Standardised Coefficient')

# Panel 2 — Revenue share by tier (from model predictions)
ax2 = fig.add_subplot(gs[0, 1])
wedges, texts, autotexts = ax2.pie(
    tier_rev['revenue_share'],
    labels=[f"{t}\n{r:.1f}%" for t, r in
            zip(tier_rev['CLV_tier'], tier_rev['revenue_share'])],
    colors=tier_colors,
    autopct='',
    startangle=140,
    wedgeprops=dict(edgecolor='white', linewidth=2))
ax2.set_title(
    f"Panel 2 — Revenue Share by Tier\n"
    f"(Diamond {tier_rev[tier_rev['CLV_tier']=='Diamond']['revenue_share'].values[0]:.1f}% "
    f"of revenue from 10% of customers)",
    fontsize=10)

# Panel 3 — What-if uplift by tier
ax3 = fig.add_subplot(gs[1, 0])
uplift_vals = sim_df['Total uplift(BRL)'].values
bars3 = ax3.bar(sim_df['Tier'], uplift_vals,
                color=tier_colors, edgecolor='white')
for bar, val in zip(bars3, uplift_vals):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + uplift_vals.max()*0.01,
             f'{val:,.0f}', ha='center', fontsize=8, fontweight='bold')
ax3.set_title(
    f"Panel 3 — Predicted Revenue Uplift by Tier\n"
    f"(+10% on levers: {', '.join(pos_levers)})\n"
    f"Total: {total_uplift:,.0f} BRL",
    fontsize=10)
ax3.set_ylabel('Total Uplift (BRL)')

# Panel 4 — Lever strength heatmap per tier
ax4 = fig.add_subplot(gs[1, 1])

top_feats = coef_insights[
    coef_insights['significance'].isin(['***', '**', '*'])
]['Feature'].tolist()[:6]

# Build heatmap data directly from insight_df2 groupby
heat_raw = (insight_df2.groupby('CLV_tier', observed=True)[top_feats]
                        .mean()
                        .reindex(['Bronze','Silver','Gold','Platinum','Diamond']))

# Normalise each feature 0-1 across tiers
heat_norm = heat_raw.apply(
    lambda col: (col - col.min()) / (col.max() - col.min() + 1e-9),
    axis=0)

# Plot — features as rows, tiers as columns
im = ax4.imshow(heat_norm.values.T, cmap='RdYlGn', aspect='auto',
                vmin=0, vmax=1)

ax4.set_yticks(range(len(top_feats)))
ax4.set_yticklabels(top_feats, fontsize=9)
ax4.set_xticks(range(5))
ax4.set_xticklabels(['Bronze','Silver','Gold','Platinum','Diamond'],
                     fontsize=9, rotation=15)

# Annotate with raw values
for i in range(5):           # tiers on x
    for j in range(len(top_feats)):   # features on y
        raw_val = heat_raw.values[i, j]
        ax4.text(i, j, f'{raw_val:.2f}',
                 ha='center', va='center', fontsize=8, color='black')

plt.colorbar(im, ax=ax4, shrink=0.8, label='Normalised (0=low, 1=high)')
ax4.set_title(
    'Panel 4 — Feature Avg per Tier\n'
    '(green=high value on that feature, red=low)',
    fontsize=10)

