

import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend so this works headlessly
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config

sns.set_style("whitegrid")


def print_basic_info(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("Missing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "  None found.")
    print()

    print("Churn class balance:")
    counts = df[config.TARGET_COLUMN].value_counts()
    pct = df[config.TARGET_COLUMN].value_counts(normalize=True) * 100
    for label in counts.index:
        print(f"  {label}: {counts[label]} customers ({pct[label]:.2f}%)")
    print()


def plot_churn_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[config.TARGET_COLUMN].value_counts()
    labels = ["No Churn", "Churn"] if 0 in counts.index else counts.index
    sns.barplot(x=counts.index.astype(str), y=counts.values, hue=counts.index.astype(str),
                ax=ax, palette=["#2E86AB", "#E63946"], legend=False)
    ax.set_xticks(range(len(counts.index)))
    ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_title("Customer Churn Class Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, max(counts.values) * 1.18)  # headroom so labels don't collide with title

    for i, v in enumerate(counts.values):
        pct = v / counts.sum() * 100
        ax.text(i, v + max(counts.values) * 0.03, f"{v}\n({pct:.1f}%)", ha="center")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved churn distribution plot -> {save_path}")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None) -> None:
    numeric_df = df[config.NUMERIC_FEATURES + [config.TARGET_COLUMN]].copy()
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features vs Churn)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved correlation heatmap -> {save_path}")
    plt.close(fig)


def plot_categorical_churn_rates(df: pd.DataFrame, save_path: str = None) -> None:
    
    features_to_plot = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
    features_to_plot = [f for f in features_to_plot if f in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for i, feature in enumerate(features_to_plot):
        churn_rate = df.groupby(feature)[config.TARGET_COLUMN].mean().sort_values(ascending=False) * 100
        sns.barplot(x=churn_rate.values, y=churn_rate.index, hue=churn_rate.index,
                    ax=axes[i], palette="Reds_r", legend=False)
        axes[i].set_title(f"Churn Rate by {feature}")
        axes[i].set_xlabel("Churn Rate (%)")
        axes[i].set_ylabel("")
        axes[i].set_xlim(0, max(churn_rate.values) * 1.2)
        for j, v in enumerate(churn_rate.values):
            axes[i].text(v + 0.5, j, f"{v:.1f}%", va="center")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved categorical churn-rate plots -> {save_path}")
    plt.close(fig)


def plot_numeric_distributions_by_churn(df: pd.DataFrame, save_path: str = None) -> None:
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, col in zip(axes, ["tenure", "MonthlyCharges"]):
        sns.kdeplot(data=df, x=col, hue=config.TARGET_COLUMN, fill=True,
                    common_norm=False, alpha=0.4, ax=ax, palette=["#2E86AB", "#E63946"])
        ax.set_title(f"{col} Distribution by Churn Status")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved numeric distribution plots -> {save_path}")
    plt.close(fig)


def run_full_eda(df: pd.DataFrame, output_dir: str = config.OUTPUT_DIR) -> None:
    
    os.makedirs(output_dir, exist_ok=True)

    print_basic_info(df)

    plot_churn_distribution(df, os.path.join(output_dir, "01_churn_distribution.png"))
    plot_correlation_heatmap(df, os.path.join(output_dir, "02_correlation_heatmap.png"))
    plot_categorical_churn_rates(df, os.path.join(output_dir, "03_categorical_churn_rates.png"))
    plot_numeric_distributions_by_churn(df, os.path.join(output_dir, "04_numeric_distributions.png"))

    print("\nEDA complete. All plots saved to:", output_dir)
