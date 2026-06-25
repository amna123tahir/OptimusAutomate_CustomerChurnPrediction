

import pickle

import numpy as np
import pandas as pd
import streamlit as st

import config
import explainability

# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    
    try:
        with open(config.BEST_MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(config.PREPROCESSOR_PATH, "rb") as f:
            preprocessor = pickle.load(f)
        with open(config.FEATURE_NAMES_PATH, "rb") as f:
            feature_names = pickle.load(f)
        with open(config.SHAP_EXPLAINER_PATH, "rb") as f:
            shap_explainer = pickle.load(f)
        with open(config.METRICS_PATH, "rb") as f:
            metrics_bundle = pickle.load(f)

        return {
            "model": model,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "shap_explainer": shap_explainer,
            "metrics_bundle": metrics_bundle,
            "loaded_ok": True,
        }
    except FileNotFoundError:
        return {"loaded_ok": False}

# customer input form
def render_input_form() -> dict:
    st.sidebar.header("Customer Profile")

    st.sidebar.subheader("Demographics")
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.sidebar.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.sidebar.selectbox("Has Dependents", ["No", "Yes"])

    st.sidebar.subheader("Account")
    tenure = st.sidebar.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0, step=0.5)
    total_charges = st.sidebar.number_input(
        "Total Charges ($) — leave default to auto-estimate from tenure x monthly",
        min_value=0.0, value=round(tenure * monthly_charges, 2),
    )

    st.sidebar.subheader("Phone & Internet Services")
    phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox(
        "Multiple Lines", ["No phone service", "No", "Yes"] if phone_service == "No" else ["No", "Yes"]
    )
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    internet_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
    online_security = st.sidebar.selectbox("Online Security", internet_options)
    online_backup = st.sidebar.selectbox("Online Backup", internet_options)
    device_protection = st.sidebar.selectbox("Device Protection", internet_options)
    tech_support = st.sidebar.selectbox("Tech Support", internet_options)
    streaming_tv = st.sidebar.selectbox("Streaming TV", internet_options)
    streaming_movies = st.sidebar.selectbox("Streaming Movies", internet_options)

    customer_data = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    return customer_data


def main():
    st.title("Customer Churn Prediction System")
    st.markdown(
        "Predict the likelihood that a customer will churn, and understand "
        "**why** the model made that prediction using SHAP explainability."
    )

    artifacts = load_artifacts()

    if not artifacts["loaded_ok"]:
        st.error(
            " !! Model artifacts not found. Please run `python train.py` first !! "
            "to train and save the model before launching this app."
        )
        st.stop()

    model = artifacts["model"]
    preprocessor = artifacts["preprocessor"]
    feature_names = artifacts["feature_names"]
    shap_explainer = artifacts["shap_explainer"]
    metrics_bundle = artifacts["metrics_bundle"]

    # Collect customer input from the sidebar
    customer_data = render_input_form()

    # Layout: two main columns — prediction results | feature importance
    col1, col2 = st.columns([1, 1])

    # run prediction
    predict_clicked = st.sidebar.button("🔮 Predict Churn", type="primary", use_container_width=True)

    with col1:
        st.subheader("Prediction Result")

        if predict_clicked:
            # Build a single-row DataFrame matching the training schema
            input_df = pd.DataFrame([customer_data])

            # Apply the SAME fitted preprocessor used during training —
            # critical for consistent scaling/encoding between train & app
            input_processed = preprocessor.transform(input_df)

            # Predict
            churn_proba = model.predict_proba(input_processed)[0, 1]
            churn_pred = "Yes" if churn_proba >= 0.5 else "No"

            # Display result prominently
            if churn_pred == "Yes":
                st.error(f"### ⚠️ Prediction: Customer WILL Churn")
            else:
                st.success(f"### ✅ Prediction: Customer WILL NOT Churn")

            st.metric("Churn Probability", f"{churn_proba * 100:.1f}%")
            st.progress(min(max(churn_proba, 0.0), 1.0))

            # Risk tier for quick interpretation
            if churn_proba >= 0.7:
                risk_tier, color = "High Risk", "🔴"
            elif churn_proba >= 0.4:
                risk_tier, color = "Medium Risk", "🟡"
            else:
                risk_tier, color = "Low Risk", "🟢"
            st.write(f"**Risk Tier:** {color} {risk_tier}")

            # Store results in session_state so the explanation section
            # (below, outside this if-block) can also access them after rerun
            st.session_state["last_input_processed"] = input_processed
            st.session_state["last_churn_proba"] = churn_proba
            st.session_state["last_customer_data"] = customer_data
        else:
            st.info(" Fill in the customer profile in the sidebar and click **Predict Churn**.")

    with col2:
        st.subheader("Global Feature Importance")
        st.caption(f"Model used: **{metrics_bundle['best_model_name']}**")

        importance_df = metrics_bundle["importance_df"]
        fig = explainability.plot_feature_importance(
            importance_df, metrics_bundle["best_model_name"], top_n=12
        )
        st.pyplot(fig)

    # why this prediction was made ?
    # SHAP explainability for the last prediction made (if any)
    st.divider()
    st.subheader("🔍 Why This Prediction Was Made")

    if "last_input_processed" in st.session_state:
        explanation_df = explainability.explain_single_prediction(
            shap_explainer,
            st.session_state["last_input_processed"],
            feature_names,
            top_n=8,
        )

        exp_col1, exp_col2 = st.columns([1.2, 1])

        with exp_col1:
            fig = explainability.plot_single_prediction_explanation(explanation_df)
            st.pyplot(fig)

        with exp_col2:
            st.markdown("**Top contributing factors:**")
            for _, row in explanation_df.iterrows():
                arrow = "🔺" if row["shap_value"] > 0 else "🔻"
                st.write(f"{arrow} **{row['feature']}** — {row['effect']} "
                         f"(impact: {row['shap_value']:+.3f})")

            st.caption(
                "Positive SHAP values (🔺) push the prediction toward churn. "
                "Negative SHAP values (🔻) push the prediction toward staying. "
                "Values reflect this customer's specific profile, not the "
                "general population."
            )
    else:
        st.info("Run a prediction above to see a personalized explanation here.")
    # performance summary
    with st.expander("Model Performance Metrics (on test set)"):
        st.dataframe(metrics_bundle["metrics_df"], use_container_width=True)
        st.caption(
            "Accuracy, Precision, Recall, F1-score, and ROC-AUC for all "
            "models trained. The model with the highest ROC-AUC was "
            "selected as the production model used by this app."
        )


if __name__ == "__main__":
    main()
