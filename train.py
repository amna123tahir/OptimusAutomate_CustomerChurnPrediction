

import pickle
import os

import config
import eda
import evaluation_plots
import explainability
import modeling
import preprocessing


def main():
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    #load data 
    print("\n" + "#" * 70)
    print("# STEP 1: LOADING DATA")
    print("#" * 70)
    raw_df = preprocessing.load_data()
    print(f"Loaded raw data: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    #clean data 
    print("\n" + "#" * 70)
    print("# STEP 2: CLEANING DATA")
    print("#" * 70)
    clean_df = preprocessing.clean_data(raw_df)
    print(f"Missing values introduced by TotalCharges coercion: "
          f"{clean_df['TotalCharges'].isnull().sum()} rows "
          f"(will be median-imputed in the preprocessing pipeline)")

    # eda
    print("\n" + "#" * 70)
    print("# STEP 3: EXPLORATORY DATA ANALYSIS")
    print("#" * 70)
    eda.run_full_eda(clean_df)

    # feature target ( train test split)
    print("\n" + "#" * 70)
    print("# STEP 4: TRAIN/TEST SPLIT")
    print("#" * 70)
    X, y = preprocessing.get_feature_target_split(clean_df)
    X_train, X_test, y_train, y_test = preprocessing.split_train_test(X, y)
    print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")
    print(f"Train churn rate: {y_train.mean():.3f} | Test churn rate: {y_test.mean():.3f}")

    #preprocessing (imputation, encoding, scaling)
    print("\n" + "#" * 70)
    print("# STEP 5: PREPROCESSING (IMPUTATION, ENCODING, SCALING)")
    print("#" * 70)
    preprocessor = preprocessing.build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)  # fit ONLY on train
    X_test_processed = preprocessor.transform(X_test)        # reuse fitted params

    feature_names = preprocessing.get_feature_names_from_preprocessor(preprocessor)
    print(f"Preprocessing complete. {len(feature_names)} features after encoding.")

    # handle class imbalance (SMOTE)
    print("\n" + "#" * 70)
    print("# STEP 6: HANDLING CLASS IMBALANCE (SMOTE)")
    print("#" * 70)
    X_train_balanced, y_train_balanced = modeling.apply_smote(X_train_processed, y_train)

    #train models (logistic regression, random forest, xgboost)
    print("\n" + "#" * 70)
    print("# STEP 7: MODEL TRAINING")
    print("#" * 70)

    print("\nTraining Logistic Regression...")
    log_reg = modeling.train_logistic_regression(X_train_balanced, y_train_balanced)

    print("Training Random Forest...")
    rf = modeling.train_random_forest(X_train_balanced, y_train_balanced)

    print("Training XGBoost...")
    xgb_model = modeling.train_xgboost(X_train_balanced, y_train_balanced)

    #evaluate models (ROC-AUC, accuracy, precision, recall, F1)
    print("\n" + "#" * 70)
    print("# STEP 8: MODEL EVALUATION")
    print("#" * 70)

    results = [
        modeling.evaluate_model(log_reg, X_test_processed, y_test, "Logistic Regression"),
        modeling.evaluate_model(rf, X_test_processed, y_test, "Random Forest"),
        modeling.evaluate_model(xgb_model, X_test_processed, y_test, "XGBoost"),
    ]

    evaluation_plots.plot_roc_curves(
        results, os.path.join(config.OUTPUT_DIR, "05_roc_curves.png"))
    evaluation_plots.plot_confusion_matrices(
        results, os.path.join(config.OUTPUT_DIR, "06_confusion_matrices.png"))
    metrics_df = evaluation_plots.plot_metrics_comparison(
        results, os.path.join(config.OUTPUT_DIR, "07_metrics_comparison.png"))
    evaluation_plots.save_metrics_table(
        results, os.path.join(config.OUTPUT_DIR, "metrics_table.csv"))

    print("\nFinal metrics comparison:")
    print(metrics_df.to_string(index=False))

    #select best and explain 
    print("\n" + "#" * 70)
    print("# STEP 9: SELECTING BEST MODEL & EXPLAINABILITY")
    print("#" * 70)

    best_result = max(results, key=lambda r: r.roc_auc)
    print(f"Best model by ROC-AUC: {best_result.name} (AUC = {best_result.roc_auc:.4f})")

    model_type_map = {
        "Logistic Regression": "logistic",
        "Random Forest": "random_forest",
        "XGBoost": "xgboost",
    }
    best_model_type = model_type_map[best_result.name]

    # --- Native feature importance ---
    importance_df = explainability.get_feature_importance(
        best_result.model, feature_names, best_model_type)
    explainability.plot_feature_importance(
        importance_df, best_result.name,
        save_path=os.path.join(config.OUTPUT_DIR, "08_feature_importance.png"))
    importance_df.to_csv(os.path.join(config.OUTPUT_DIR, "feature_importance.csv"), index=False)
    print("\nTop 10 most important features:")
    print(importance_df.head(10).to_string(index=False))

    # --- SHAP explainability ---
    print("\nComputing SHAP values (this may take a moment)...")
    # Use a manageable background/explain sample for speed on large test sets
    shap_explainer = explainability.build_shap_explainer(
        best_result.model, X_train_balanced[:200], best_model_type)
    shap_sample = X_test_processed[:300]
    shap_values = explainability.get_shap_values(shap_explainer, shap_sample)

    explainability.plot_shap_summary(
        shap_values, shap_sample, feature_names,
        save_path=os.path.join(config.OUTPUT_DIR, "09_shap_summary.png"))

    # --- Local explanation example (first test customer) ---
    single_explanation = explainability.explain_single_prediction(
        shap_explainer, X_test_processed[0:1], feature_names)
    print("\nExample LOCAL explanation for one test customer:")
    print(single_explanation.to_string(index=False))

    #save artifacts for app.py (best model, preprocessor, feature names, SHAP explainer, metrics)
    print("\n" + "#" * 70)
    print("# STEP 10: SAVING ARTIFACTS")
    print("#" * 70)

    artifacts = {
        "best_model_name": best_result.name,
        "best_model_type": best_model_type,
    }

    with open(config.BEST_MODEL_PATH, "wb") as f:
        pickle.dump(best_result.model, f)
    print(f"Saved best model -> {config.BEST_MODEL_PATH}")

    with open(config.PREPROCESSOR_PATH, "wb") as f:
        pickle.dump(preprocessor, f)
    print(f"Saved preprocessor -> {config.PREPROCESSOR_PATH}")

    with open(config.FEATURE_NAMES_PATH, "wb") as f:
        pickle.dump(feature_names, f)
    print(f"Saved feature names -> {config.FEATURE_NAMES_PATH}")

    with open(config.SHAP_EXPLAINER_PATH, "wb") as f:
        pickle.dump(shap_explainer, f)
    print(f"Saved SHAP explainer -> {config.SHAP_EXPLAINER_PATH}")

    with open(config.METRICS_PATH, "wb") as f:
        pickle.dump({"metrics_df": metrics_df, "importance_df": importance_df, **artifacts}, f)
    print(f"Saved metrics & metadata -> {config.METRICS_PATH}")

    # Also save the individual models (useful for experimentation / the app
    # offering a model-choice dropdown)
    with open(config.LOGISTIC_MODEL_PATH, "wb") as f:
        pickle.dump(log_reg, f)
    with open(config.RF_MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    with open(config.XGB_MODEL_PATH, "wb") as f:
        pickle.dump(xgb_model, f)
    print("Saved individual models (logistic_regression, random_forest, xgboost).")

    print("\n" + "#" * 70)
    print(f"# PIPELINE COMPLETE. Best model: {best_result.name} "
          f"(ROC-AUC = {best_result.roc_auc:.4f})")
    print("#" * 70)


if __name__ == "__main__":
    main()
