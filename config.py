
import os
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "customer_churn.csv")

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

LOGISTIC_MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_model.pkl")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.pkl")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_model.pkl")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.pkl")
SHAP_EXPLAINER_PATH = os.path.join(MODEL_DIR, "shap_explainer.pkl")

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Columns that are numeric in nature (will be scaled)
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

# Columns that are categorical (will be one-hot encoded)
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2

POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"
