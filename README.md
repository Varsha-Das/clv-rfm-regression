# Customer Lifetime Value Prediction — RFM-Based Regression (Olist)

**Course:** Regression and Time Series Models (RTSM), PGDBA  
**Team:** Preetham, Sandeep, Harsha, Sudarshan, Varsha Das  
📄 [Project report](docs/Report.pdf)

## Final results (log CLV, hold-out test set)
| Model | R² | MAE | RMSE | Features |
|---|---:|---:|---:|---:|
| OLS: raw RFM only | 0.540 | 0.395 | 0.546 | 3 |
| OLS / Ridge / Lasso / Elastic Net | 0.606 | 0.370 | 0.506 | 9 |
| **Elastic Net + interaction features** | **0.808** | **0.266** | **0.353** | 13 |

Adding interaction terms on top of RFM features raised R² from 0.54 to **0.81**. The full progressive comparison is in [`final_outputs/clv_final_comparison.csv`](final_outputs/clv_final_comparison.csv).

> **Data:** the 9 raw CSVs are not included in this repo. Download them from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `olist_data/` before running `clv_olist_reorganised.py`.

---


A end-to-end advanced regression project predicting 12-month forward customer revenue using the Olist Brazilian e-commerce dataset. Covers multicollinearity diagnostics, PCA regression, Elastic Net tuning, two-part hurdle modelling, and residual stratification by geography and product category.

---

## Project structure

```
Regression Project/
├── olist_data/                          ← all 9 raw CSV files from Kaggle
│   ├── olist_customers_dataset.csv
│   ├── olist_geolocation_dataset.csv
│   ├── olist_order_items_dataset.csv
│   ├── olist_order_payments_dataset.csv
│   ├── olist_order_reviews_dataset.csv
│   ├── olist_orders_dataset.csv
│   ├── olist_products_dataset.csv
│   ├── olist_sellers_dataset.csv
│   └── product_category_name_translation.csv
├── clv_olist_reorganised.py / .ipynb   ← main pipeline (script + notebook)
├── README.md                            ← this file
├── requirements.txt                     ← all dependencies
└── clv_outputs/                         ← auto-created when you run the script
    ├── 01_eda.png
    ├── 02_correlation_heatmap.png
    ├── 03_target_transforms.png
    ├── 04_vif_scores.png
    ├── 05_pca_scree.png
    ├── 06_pca_loadings.png
    ├── 07_en_grid_search.png
    ├── 08_lasso_path.png
    ├── 09_residual_diagnostics.png
    ├── 10_partial_regression.png
    ├── 11_residuals_by_state.png
    ├── 12_residuals_by_category.png
    ├── 13_segment_coef_heatmap.png
    ├── 14_model_comparison.png
    ├── 15_predicted_vs_actual.png
    ├── vif_scores.csv
    ├── residuals_by_state.csv
    ├── residuals_by_category.csv
    ├── segment_model_metrics.csv
    └── model_comparison.csv
```

---

## Dataset

**Source:** [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Property | Value |
|---|---|
| Orders | ~100,000 |
| Unique customers | ~96,000 |
| Time period | Jan 2016 – Aug 2018 |
| Tables | 9 relational CSV files |
| Engineered features | 65–75 |
| Repurchase rate | ~4% (zero-inflated target) |

---

## Pipeline stages

| Stage | What it does |
|---|---|
| 1 | Load and validate all 9 CSV files |
| 2 | Clean data — filter delivered orders, parse timestamps, compute delivery delay |
| 3 | Construct CLV target using 75/25 temporal split |
| 4 | Engineer 65–75 features across RFM, logistics, payment, product groups |
| 5 | EDA — distributions, correlation heatmap, CLV by state |
| 6 | Target transformation — compare raw vs log1p vs Box-Cox |
| 7 | VIF multicollinearity diagnostics — identify correlated feature clusters |
| 8 | PCA on logistics block — scree plot, loadings, hybrid feature matrix |
| 9 | Two-part hurdle model — logistic (P(repurchase)) + Elastic Net (log CLV) |
| 10 | Elastic Net grid search over alpha × l1_ratio |
| 11 | LASSO regularisation path plot |
| 12 | Full residual diagnostics — Q-Q, Breusch-Pagan, Shapiro-Wilk, Cook's D |
| 13 | Residual stratification by Brazilian state and product category |
| 14 | Segment-level Elastic Net models per top state |
| 15 | Model comparison — OLS → EN → PCA → PCA+EN → Hurdle |
| 16 | Final evaluation — MAE, RMSE, top-20% precision, business segment scores |

---

## Regression concepts covered

- Multiple linear regression (OLS baseline)
- Multicollinearity detection — VIF analysis
- Elastic Net (L1 + L2 regularisation, alpha × l1_ratio tuning)
- LASSO regularisation path
- PCA regression — dimensionality reduction on correlated feature block
- PCA + Elastic Net hybrid pipeline
- Box-Cox and log1p target transformation
- Zero-inflated target — two-part hurdle model
- Logistic regression (Part 1 of hurdle)
- Cook's Distance and leverage — influential observation detection
- Partial regression (added-variable) plots
- Residual diagnostics — Breusch-Pagan, Shapiro-Wilk, Durbin-Watson
- Residual stratification by segment
- Segment-level coefficient heterogeneity analysis
- Cross-validation (K-Fold, GridSearchCV)
- Model comparison across five model families

---

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scipy>=1.9.0
scikit-learn>=1.1.0
statsmodels>=0.13.0
matplotlib>=3.6.0
seaborn>=0.12.0
haversine>=2.8.0
openpyxl>=3.0.0
```

---

## Setup and run

### Step 1 — Create virtual environment

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run the pipeline

```bash
python clv_olist_pipeline.py
```

Expected runtime: 5–15 minutes depending on machine.  
All plots and CSVs are saved to `./clv_outputs/`.

---

## Configuration

Open `clv_olist_pipeline.py` and check the two lines at the top:

```python
DATA_DIR   = r"./olist_data"    # path to folder with CSV files
OUTPUT_DIR = r"./clv_outputs"   # where plots and results are saved
```

If your CSV folder has a different name, update `DATA_DIR` accordingly.

---

## Expected output (summary printed at end)

```
Key findings summary
─────────────────────────────────────────────────────────────────
Dataset          : ~96,000 customers, 65+ features engineered
Repurchase rate  : ~4% (zero-inflation confirmed)
Multicollinearity: N features with VIF > 10 before PCA
PCA components   : K components retain 85% logistics variance
Best EN alpha    : ...
Best l1_ratio    : ...
Features zeroed  : N/65 by L1 regularisation
Logistic AUC     : ~0.7+ (repurchase prediction)
Top-20% precision: ~XX% (high-value customer identification)
```
