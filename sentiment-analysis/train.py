#!/usr/bin/env python3
"""
train.py
========
Main entry-point for training the sentiment classifier.

Usage
-----
# Train on the built-in synthetic dataset (great for a quick demo)
python train.py

# Train on your own CSV
python train.py --data data/raw/reviews.csv --text-col review_text --label-col sentiment

# Train on a CSV that has NPS scores instead of labels
python train.py --data data/raw/nps_data.csv --text-col comment --nps-col score

# Choose a different model
python train.py --model svm
python train.py --model naive_bayes
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src import (
    SentimentClassifier,
    DataLoader,
    generate_sample_data,
    plot_confusion_matrix,
    plot_sentiment_distribution,
    plot_cv_scores,
    plot_top_features,
    save_classification_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train the sentiment classifier.")
    p.add_argument("--data",      default=None,       help="Path to CSV/Excel data file")
    p.add_argument("--text-col",  default="review_text", help="Name of the text column")
    p.add_argument("--label-col", default="sentiment",   help="Name of the label column")
    p.add_argument("--nps-col",   default=None,           help="NPS score column (if no label column)")
    p.add_argument("--model",     default="logistic",     choices=["logistic", "svm", "naive_bayes"])
    p.add_argument("--test-size", default=0.2, type=float)
    p.add_argument("--save-model", default="models/sentiment_model.pkl")
    p.add_argument("--no-plots",  action="store_true", help="Skip saving visualisation plots")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load data ────────────────────────────────────────────────────────────
    if args.data:
        ext = Path(args.data).suffix.lower()
        logger.info("Loading data from %s …", args.data)
        if ext == ".csv":
            df = DataLoader.from_csv(args.data, args.text_col, args.label_col, args.nps_col)
        elif ext in (".xlsx", ".xls"):
            df = DataLoader.from_excel(args.data, args.text_col, args.label_col, args.nps_col)
        else:
            logger.error("Unsupported file type: %s", ext)
            sys.exit(1)
    else:
        logger.info("No data file provided — generating synthetic dataset …")
        df = generate_sample_data(n_samples=600)

    if "sentiment" not in df.columns:
        logger.error("Dataset must contain a 'sentiment' column. Use --label-col or --nps-col.")
        sys.exit(1)

    # Save processed data for reference
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/dataset.csv", index=False)
    logger.info("Processed dataset saved → data/processed/dataset.csv")

    # ── Train ────────────────────────────────────────────────────────────────
    clf = SentimentClassifier(model_type=args.model)
    metrics = clf.train(
        texts=df["review_text"].tolist(),
        labels=df["sentiment"].tolist(),
        test_size=args.test_size,
    )

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Model      : {args.model}")
    print(f"  Test acc   : {metrics['accuracy']:.4f}")
    print(f"  CV mean    : {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    print("=" * 60)

    report_df = pd.DataFrame(metrics["report"]).T
    print(report_df.round(3).to_string())
    print()

    # ── Persist model ────────────────────────────────────────────────────────
    clf.save(args.save_model)

    # ── Save metrics JSON ────────────────────────────────────────────────────
    Path("results").mkdir(exist_ok=True)
    metrics_out = {
        "model": args.model,
        "accuracy": metrics["accuracy"],
        "cv_mean": metrics["cv_mean"],
        "cv_std": metrics["cv_std"],
        "classes": metrics["classes"],
    }
    with open("results/metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    save_classification_report(metrics["report"])

    # ── Plots ─────────────────────────────────────────────────────────────────
    if not args.no_plots:
        plot_confusion_matrix(metrics["confusion_matrix"], metrics["classes"])
        plot_sentiment_distribution(df["sentiment"].tolist())
        plot_cv_scores(metrics["cv_scores"])
        if args.model == "logistic":
            try:
                features_df = clf.get_top_features(n=15)
                plot_top_features(features_df)
            except Exception as e:
                logger.warning("Could not plot top features: %s", e)

    logger.info("All outputs saved to results/")


if __name__ == "__main__":
    main()
