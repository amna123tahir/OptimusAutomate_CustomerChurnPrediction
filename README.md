# Customer Churn Prediction System with Explainability

A complete, end-to-end churn prediction pipeline: EDA → preprocessing →
class-imbalance handling → model training/evaluation → SHAP explainability →
an interactive Streamlit app.

## Project Structure

```
churn_project/
├── config.py                  # Central paths, column names, constants
├── preprocessing.py            # Data loading, cleaning, encoding, scaling
├── eda.py                      # Exploratory data analysis + plots
├── modeling.py                 # SMOTE, model training, evaluation metrics
├── evaluation_plots.py         # ROC curves, confusion matrices, comparisons
├── explainability.py           # Feature importance + SHAP explainability
├── train.py                    # MAIN SCRIPT — runs the entire pipeline
├── app.py                      # Streamlit GUI
├── requirements.txt
├── data/
│   ├── generate_sample_data.py # Creates a synthetic Telco-like dataset
│   └── customer_churn.csv      # The dataset (synthetic, or your real CSV)
├── models/                     # Saved model artifacts (created by train.py)
└── outputs/                    # Saved plots & metrics (created by train.py)
```

## Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Get a dataset

This project ships with a **synthetic dataset** (`data/customer_churn.csv`)
that mimics the real-world IBM/Kaggle "Telco Customer Churn" dataset —
same columns, realistic feature-to-churn relationships, and a realistic
~27% churn rate (class imbalance).

To regenerate it (or change the number of rows):
```bash
python data/generate_sample_data.py
```

**To use the REAL dataset instead:** download
`WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and save it as
`data/customer_churn.csv` (same filename). Because the column names match,
no code changes are needed.

## Step 3: Run the training pipeline

```bash
python train.py
```

This single command performs the **entire** pipeline and prints progress for
each stage:

1. **Load data** — reads the CSV with pandas.
2. **Clean data** — fixes the `TotalCharges` column (sometimes stored as
   blank strings for brand-new customers), drops the `customerID` identifier,
   and encodes the target as 0/1.
3. **EDA** — prints class balance and missing-value summary; saves 4 plots
   to `outputs/`:
   - `01_churn_distribution.png` — shows the class imbalance
   - `02_correlation_heatmap.png` — numeric feature correlations with churn
   - `03_categorical_churn_rates.png` — churn rate by Contract, Internet
     Service, Payment Method, Tech Support
   - `04_numeric_distributions.png` — tenure/MonthlyCharges distributions
     split by churn status
4. **Train/test split** — stratified 80/20 split (preserves the 27% churn
   ratio in both sets).
5. **Preprocessing** — median imputation + StandardScaler for numeric
   features; most-frequent imputation + one-hot encoding for categoricals.
   Fit ONLY on the training set, then applied to the test set — this avoids
   data leakage.
6. **SMOTE** — oversamples the minority (churn) class in the **training
   set only**, so the model trains on a balanced 50/50 set without ever
   touching the test set's real-world distribution.
7. **Model training** — trains:
   - Logistic Regression (`class_weight="balanced"`)
   - Random Forest (`class_weight="balanced"`)
   - XGBoost (`scale_pos_weight` tuned to the imbalance ratio)
8. **Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC for every
   model; saves:
   - `05_roc_curves.png`
   - `06_confusion_matrices.png`
   - `07_metrics_comparison.png`
   - `metrics_table.csv`
9. **Explainability** — for the best model (highest ROC-AUC):
   - Native feature importance → `08_feature_importance.png`
   - SHAP global summary plot → `09_shap_summary.png`
   - A worked example of a local (single-customer) SHAP explanation, printed
     to console
10. **Save artifacts** — saves the best model, the fitted preprocessor,
    feature names, the SHAP explainer, and all metrics to `models/` using
    `pickle`. These are what the Streamlit app loads.

## Step 4: Launch the Streamlit app

```bash
streamlit run app.py
```

This opens an interactive web app where you can:
- Fill in a customer's profile (tenure, contract type, charges, services,
  etc.) using sidebar widgets
- Click **Predict Churn** to get:
  - A Yes/No churn prediction
  - The churn **probability** (e.g. "78.3%") with a progress bar
  - A risk tier (Low / Medium / High)
- View the model's **global feature importance** chart
- View a **personalized SHAP explanation** for the entered customer:
  which specific factors pushed the prediction toward or away from churn,
  and by how much
- Expand a metrics panel to see how all trained models performed

> **Note:** `app.py` loads artifacts from `models/`, so you must run
> `python train.py` at least once before launching the app.

## Design notes / why things are done this way

- **SMOTE applied to training data only** — applying SMOTE before the
  train/test split (or to the test set) would leak synthetic information
  into evaluation and produce misleadingly high scores. We split first,
  then balance only the training half.
- **`class_weight="balanced"` used alongside SMOTE** — belt-and-suspenders
  imbalance handling; harmless to combine for tree/linear models.
- **`ColumnTransformer` + `Pipeline`** — guarantees the exact preprocessing
  learned on training data (medians, scales, one-hot categories) is reused
  identically on test data and on new Streamlit inputs, instead of risking
  inconsistent manual encoding.
- **Model selection by ROC-AUC** — ROC-AUC is threshold-independent and
  robust to class imbalance, making it a fair way to pick among models
  before deciding on an operating threshold.
- **SHAP `TreeExplainer` / `LinearExplainer`** — chosen per model type for
  speed and exactness (vs. the slower, approximate `KernelExplainer`).
- **One pickle per artifact** (model, preprocessor, feature names, SHAP
  explainer, metrics) — keeps the saved files modular and independently
  inspectable/replaceable.

## Re-running with your own data

If your CSV has different column names, update `config.py`
(`NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `TARGET_COLUMN`, `ID_COLUMN`) —
every other module reads from there, so you only need to change it once.
