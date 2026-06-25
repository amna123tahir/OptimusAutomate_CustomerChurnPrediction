
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from modeling import ModelResult


def plot_roc_curves(results: list, save_path: str = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))

    for result in results:
        ax.plot(result.fpr, result.tpr, label=f"{result.name} (AUC = {result.roc_auc:.3f})", linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved ROC curve comparison -> {save_path}")
    plt.close(fig)


def plot_confusion_matrices(results: list, save_path: str = None) -> None:
    
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, result in zip(axes, results):
        sns.heatmap(
            result.confusion, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"],
        )
        ax.set_title(f"{result.name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved confusion matrices -> {save_path}")
    plt.close(fig)


def plot_metrics_comparison(results: list, save_path: str = None) -> None:
    metrics_df = pd.DataFrame([
        {
            "Model": r.name,
            "Accuracy": r.accuracy,
            "Precision": r.precision,
            "Recall": r.recall,
            "F1-score": r.f1,
            "ROC-AUC": r.roc_auc,
        }
        for r in results
    ]).set_index("Model")

    ax = metrics_df.plot(kind="bar", figsize=(10, 6), rot=0)
    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved metrics comparison chart -> {save_path}")
    plt.close()

    return metrics_df


def save_metrics_table(results: list, save_path: str) -> pd.DataFrame:
    metrics_df = pd.DataFrame([
        {
            "Model": r.name,
            "Accuracy": round(r.accuracy, 4),
            "Precision": round(r.precision, 4),
            "Recall": round(r.recall, 4),
            "F1-score": round(r.f1, 4),
            "ROC-AUC": round(r.roc_auc, 4),
        }
        for r in results
    ])
    metrics_df.to_csv(save_path, index=False)
    print(f"Saved metrics table -> {save_path}")
    return metrics_df
