#!/usr/bin/env python3
"""
predict.py
==========
Run the trained model on new data.

Usage
-----
# Single review
python predict.py --text "The product quality is absolutely amazing!"

# Batch predictions from a CSV
python predict.py --data data/raw/new_reviews.csv --text-col review_text

# Output predictions to a new CSV
python predict.py --data data/raw/new_reviews.csv --output results/predictions.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src import SentimentClassifier, DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Run sentiment predictions.")
    p.add_argument("--model",    default="models/sentiment_model.pkl")
    p.add_argument("--text",     default=None, help="Single review text to classify")
    p.add_argument("--data",     default=None, help="CSV with multiple reviews")
    p.add_argument("--text-col", default="review_text")
    p.add_argument("--output",   default=None, help="Save predictions to this CSV path")
    return p.parse_args()


def main():
    args = parse_args()

    clf = SentimentClassifier.load(args.model)

    # ── Single text ───────────────────────────────────────────────────────────
    if args.text:
        result = clf.predict_with_confidence(args.text)[0]
        print(f"\n  Review    : {args.text}")
        print(f"  Sentiment : {result['label'].upper()}")
        if result["confidence"]:
            print(f"  Confidence: {result['confidence']:.2%}")
        print()
        return

    # ── Batch CSV ─────────────────────────────────────────────────────────────
    if args.data:
        df = DataLoader.from_csv(args.data, text_col=args.text_col, label_col=None)
        results = clf.predict_with_confidence(df["review_text"].tolist())
        df["predicted_sentiment"] = [r["label"] for r in results]
        df["confidence"] = [r["confidence"] for r in results]

        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(args.output, index=False)
            logger.info("Predictions saved → %s", args.output)
        else:
            print(df[["review_text", "predicted_sentiment", "confidence"]].to_string())
        return

    print("Provide --text or --data. Run with --help for usage.")


if __name__ == "__main__":
    main()
