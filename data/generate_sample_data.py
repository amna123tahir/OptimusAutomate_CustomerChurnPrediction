"""
generate_sample_data.py
------------------------
Generates a SYNTHETIC customer-churn dataset that mirrors the structure of the
well-known "Telco Customer Churn" dataset (IBM/Kaggle).

WHY THIS EXISTS:
This project is designed so you can plug in the REAL Telco Customer Churn CSV
(download from Kaggle: "WA_Fn-UseC_-Telco-Customer-Churn.csv") and everything
downstream (train.py, app.py) will work unmodified, because column names match.

If you don't have the real file, this script creates a synthetic dataset with
the same columns, realistic relationships between features and churn (e.g.
month-to-month contracts + high charges + low tenure -> higher churn
probability), and a realistic ~26% churn rate (class imbalance), so the whole
pipeline (EDA, SMOTE, modeling, SHAP) behaves the way it would on real data.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate_telco_like_data(n_customers: int = 5000) -> pd.DataFrame:
    """
    Create a synthetic dataset structurally identical to the Telco Customer
    Churn dataset, with realistic feature-churn relationships baked in.

    Parameters
    ----------
    n_customers : int
        Number of customer rows to generate.

    Returns
    -------
    pd.DataFrame
        Synthetic customer churn dataset.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    customer_ids = [f"{rng.integers(1000,9999)}-{''.join(rng.choice(list('ABCDEFGHIJKLMNOP'), 5))}"
                     for _ in range(n_customers)]

    gender = rng.choice(["Male", "Female"], n_customers)
    senior_citizen = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_customers, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, n_customers)  # months, 0-72

    phone_service = rng.choice(["Yes", "No"], n_customers, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        rng.choice(["Yes", "No"], n_customers)
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_customers, p=[0.34, 0.44, 0.22]
    )

    def dependent_internet_feature(p_yes=0.5):
        """Helper: feature only applies if customer has internet service."""
        out = rng.choice(["Yes", "No"], n_customers, p=[p_yes, 1 - p_yes])
        out = np.where(internet_service == "No", "No internet service", out)
        return out

    online_security = dependent_internet_feature(0.40)
    online_backup = dependent_internet_feature(0.44)
    device_protection = dependent_internet_feature(0.44)
    tech_support = dependent_internet_feature(0.40)
    streaming_tv = dependent_internet_feature(0.50)
    streaming_movies = dependent_internet_feature(0.50)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.21, 0.24]
    )
    paperless_billing = rng.choice(["Yes", "No"], n_customers, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"],
        n_customers, p=[0.34, 0.23, 0.22, 0.21]
    )

    # Monthly charges depend on services subscribed (more services -> higher charge)
    base_charge = rng.normal(35, 5, n_customers)
    internet_addon = np.where(internet_service == "Fiber optic", 35,
                               np.where(internet_service == "DSL", 18, 0))
    extra_services = sum(
        np.where(s == "Yes", rng.normal(6, 1, n_customers), 0)
        for s in [online_security, online_backup, device_protection,
                  tech_support, streaming_tv, streaming_movies]
    )
    monthly_charges = np.clip(base_charge + internet_addon + extra_services, 18, 120).round(2)

    # Total charges roughly = monthly_charges * tenure, with some noise
    total_charges = np.clip(
        monthly_charges * tenure + rng.normal(0, 50, n_customers), 0, None
    ).round(2)
    # New customers (tenure 0) sometimes have blank TotalCharges (realistic data quirk)
    total_charges_str = total_charges.astype(str)
    blank_mask = tenure == 0
    total_charges_str[blank_mask] = " "  # mimic real Telco dataset's known data issue

    # ---- Build churn probability from a logistic combination of real risk factors ----
    risk_score = (
        -0.04 * tenure
        + 0.015 * monthly_charges
        + np.where(contract == "Month-to-month", 1.2, 0)
        + np.where(contract == "One year", 0.3, 0)
        + np.where(internet_service == "Fiber optic", 0.5, 0)
        + np.where(tech_support == "No", 0.4, 0)
        + np.where(online_security == "No", 0.3, 0)
        + np.where(senior_citizen == 1, 0.25, 0)
        + np.where(partner == "No", 0.2, 0)
        + np.where(paperless_billing == "Yes", 0.15, 0)
        + np.where(payment_method == "Electronic check", 0.35, 0)
        - 2.55  # intercept tuned to yield a realistic ~26% overall churn rate
    )
    churn_prob = 1 / (1 + np.exp(-risk_score))
    churn = rng.binomial(1, churn_prob)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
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
        "TotalCharges": total_charges_str,
        "Churn": churn_label,
    })

    return df


if __name__ == "__main__":
    df = generate_telco_like_data(5000)
    out_path = "/home/claude/churn_project/data/customer_churn.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic dataset with shape {df.shape} to {out_path}")
    print(df["Churn"].value_counts(normalize=True))
