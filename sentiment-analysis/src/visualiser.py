"""
Visualiser
==========
Generates evaluation plots and saves them to the results/ directory.
"""

import os
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", palette="muted")

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: str = "results/confusion_matrix.png",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved → %s", save_path)


def plot_sentiment_distribution(
    labels: List[str],
    title: str = "Sentiment Distribution",
    save_path: str = "results/sentiment_distribution.png",
) -> None:
    counts = pd.Series(labels).value_counts()
    palette = {"positive": "#4CAF50", "neutral": "#FFC107", "negative": "#F44336"}
    colours = [palette.get(c, "#90A4AE") for c in counts.index]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=colours, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Sentiment", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved → %s", save_path)


def plot_cv_scores(
    cv_scores: np.ndarray,
    save_path: str = "results/cv_scores.png",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    ax.bar(folds, cv_scores, color="#42A5F5", edgecolor="white")
    ax.axhline(cv_scores.mean(), color="#EF5350", linestyle="--", linewidth=1.5, label=f"Mean: {cv_scores.mean():.3f}")
    ax.set_ylim(max(0, cv_scores.min() - 0.05), 1.0)
    ax.set_title("5-Fold Cross-Validation Accuracy", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved → %s", save_path)


def plot_top_features(
    features_df: pd.DataFrame,
    n: int = 15,
    save_path: str = "results/top_features.png",
) -> None:
    """Bar chart of top TF-IDF features per class."""
    classes = features_df["class"].unique()
    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 5), sharey=False)
    if len(classes) == 1:
        axes = [axes]

    palette = {"positive": "#4CAF50", "neutral": "#FFC107", "negative": "#F44336"}

    for ax, cls in zip(axes, classes):
        sub = features_df[features_df["class"] == cls].head(n)
        colour = palette.get(cls, "#90A4AE")
        ax.barh(sub["feature"][::-1], sub["weight"][::-1], color=colour)
        ax.set_title(f"Top features: {cls}", fontsize=11, fontweight="bold")
        ax.set_xlabel("TF-IDF weight")

    plt.suptitle("Most Informative Features per Class", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved → %s", save_path)


def save_classification_report(report: dict, path: str = "results/classification_report.csv") -> None:
    df = pd.DataFrame(report).T
    df.to_csv(path)
    logger.info("Saved → %s", path)
