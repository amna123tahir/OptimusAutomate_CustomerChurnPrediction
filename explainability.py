

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def get_feature_importance(model, feature_names: list, model_type: str) -> pd.DataFrame:
    if model_type == "logistic":
        importance = np.abs(model.coef_[0])
    elif model_type in ("random_forest", "xgboost"):
        importance = model.feature_importances_
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    df = pd.DataFrame({"feature": feature_names, "importance": importance})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str,
                              top_n: int = 15, save_path: str = None):
   
    top_df = importance_df.head(top_n).iloc[::-1]  # reverse for nicer barh order

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    ax.barh(top_df["feature"], top_df["importance"], color="#2E86AB")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved feature importance plot -> {save_path}")

    return fig


def build_shap_explainer(model, X_train_sample: np.ndarray, model_type: str):
    
    if model_type in ("random_forest", "xgboost"):
        # TreeExplainer is fast and exact for tree-based ensembles
        explainer = shap.TreeExplainer(model)
    elif model_type == "logistic":
        # LinearExplainer is fast and exact for linear models
        explainer = shap.LinearExplainer(model, X_train_sample)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return explainer


def get_shap_values(explainer, X: np.ndarray):
    
    raw_shap = explainer.shap_values(X)

    # Different SHAP explainer / model combos return different shapes:
    #   - list of two arrays (class 0, class 1) for some tree models
    #   - single 2D array for linear models / newer XGBoost
    #   - 3D array (n_samples, n_features, n_classes) for some versions
    if isinstance(raw_shap, list):
        shap_values = raw_shap[1]  # class 1 = churn
    elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
        shap_values = raw_shap[:, :, 1]
    else:
        shap_values = raw_shap

    return shap_values


def plot_shap_summary(shap_values: np.ndarray, X: np.ndarray, feature_names: list,
                        save_path: str = None):
    
    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved SHAP summary plot -> {save_path}")

    return fig


def explain_single_prediction(explainer, x_single: np.ndarray, feature_names: list,
                                top_n: int = 8) -> pd.DataFrame:
    
    shap_vals = get_shap_values(explainer, x_single)
    shap_vals = np.array(shap_vals).reshape(-1)  # flatten to 1D for a single row

    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_vals,
    })
    df["effect"] = np.where(df["shap_value"] > 0, "increases churn risk", "decreases churn risk")
    df["abs_value"] = df["shap_value"].abs()
    df = df.sort_values("abs_value", ascending=False).head(top_n)
    df = df.drop(columns=["abs_value"]).reset_index(drop=True)

    return df


def plot_single_prediction_explanation(explanation_df: pd.DataFrame, save_path: str = None):
    plot_df = explanation_df.iloc[::-1]  # reverse for nicer barh order
    colors = ["#E63946" if v > 0 else "#2E86AB" for v in plot_df["shap_value"]]

    fig, ax = plt.subplots(figsize=(8, max(3, len(plot_df) * 0.4)))
    ax.barh(plot_df["feature"], plot_df["shap_value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on churn prediction)")
    ax.set_title("Why this customer was predicted this way")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)

    return fig
