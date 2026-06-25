

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

import config


def load_data(path: str = config.DATA_PATH) -> pd.DataFrame:
    
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    # TotalCharges sometimes arrives as object dtype with blank strings
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # customerID is just an identifier,  not predictive, drop it if present
    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    if not pd.api.types.is_numeric_dtype(df[config.TARGET_COLUMN]):
        df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].map(
            {config.POSITIVE_LABEL: 1, config.NEGATIVE_LABEL: 0}
        ).astype(int)

    return df


def get_feature_target_split(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, config.NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, config.CATEGORICAL_FEATURES),
    ])

    return preprocessor


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> list:
    numeric_names = config.NUMERIC_FEATURES

    onehot_encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    categorical_names = list(onehot_encoder.get_feature_names_out(config.CATEGORICAL_FEATURES))

    return list(numeric_names) + categorical_names


def split_train_test(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,  # preserves class imbalance ratio in train & test
    )
