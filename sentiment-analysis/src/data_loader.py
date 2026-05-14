"""
Data Loader
===========
Utilities for loading structured (CSV/Excel) and unstructured (plain text) data.
Also includes an NPS-to-sentiment mapper and a synthetic data generator for demos.
"""

import re
import logging
import textwrap
from pathlib import Path
from typing import Tuple, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# NPS helpers
# ──────────────────────────────────────────────────────────────────────────────

def nps_score_to_sentiment(score: int) -> str:
    """
    Map a Net Promoter Score (0-10) to a three-class sentiment label.

    Promoters  (9-10) → positive
    Passives   (7-8)  → neutral
    Detractors (0-6)  → negative
    """
    if score >= 9:
        return "positive"
    elif score >= 7:
        return "neutral"
    else:
        return "negative"


# ──────────────────────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """Load review data from multiple formats into a normalised DataFrame."""

    @staticmethod
    def from_csv(
        path: str,
        text_col: str = "review_text",
        label_col: Optional[str] = "sentiment",
        nps_col: Optional[str] = None,
        encoding: str = "utf-8",
    ) -> pd.DataFrame:
        """
        Load a CSV file.

        If label_col is absent but nps_col is present, the NPS score is
        automatically converted to a sentiment label.
        """
        df = pd.read_csv(path, encoding=encoding)
        return DataLoader._normalise(df, text_col, label_col, nps_col)

    @staticmethod
    def from_excel(
        path: str,
        text_col: str = "review_text",
        label_col: Optional[str] = "sentiment",
        nps_col: Optional[str] = None,
        sheet_name: int = 0,
    ) -> pd.DataFrame:
        df = pd.read_excel(path, sheet_name=sheet_name)
        return DataLoader._normalise(df, text_col, label_col, nps_col)

    @staticmethod
    def from_text_file(path: str, label: Optional[str] = None) -> pd.DataFrame:
        """Load a plain-text file — one review per line."""
        texts = Path(path).read_text(encoding="utf-8").splitlines()
        texts = [t.strip() for t in texts if t.strip()]
        df = pd.DataFrame({"review_text": texts})
        if label:
            df["sentiment"] = label
        return df

    @staticmethod
    def _normalise(
        df: pd.DataFrame,
        text_col: str,
        label_col: Optional[str],
        nps_col: Optional[str],
    ) -> pd.DataFrame:
        if text_col not in df.columns:
            raise ValueError(f"Column '{text_col}' not found. Available: {list(df.columns)}")

        out = pd.DataFrame()
        out["review_text"] = df[text_col].astype(str)

        if label_col and label_col in df.columns:
            out["sentiment"] = df[label_col].str.lower().str.strip()
        elif nps_col and nps_col in df.columns:
            logger.info("Deriving sentiment from NPS column '%s'", nps_col)
            out["sentiment"] = df[nps_col].apply(nps_score_to_sentiment)
        else:
            logger.warning("No label column found — returning unlabelled data.")

        # Drop empty reviews
        out = out[out["review_text"].str.strip().ne("") & out["review_text"].ne("nan")]
        logger.info("Loaded %d records from dataset.", len(out))
        return out.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic data generator (demo / testing)
# ──────────────────────────────────────────────────────────────────────────────

POSITIVE_TEMPLATES = [
    "I absolutely love this product! It exceeded all my expectations.",
    "Outstanding service from start to finish. Highly recommend!",
    "The quality is superb and delivery was incredibly fast.",
    "Best purchase I have made in years. Will definitely buy again.",
    "Fantastic experience overall. Customer support was very helpful.",
    "Five stars — does exactly what it promises and more.",
    "Very impressed with the build quality and attention to detail.",
    "Smooth onboarding process and the features are intuitive.",
    "Great value for money. The team was responsive and professional.",
    "I am a loyal customer now. This product changed my workflow.",
]

NEUTRAL_TEMPLATES = [
    "The product is okay. Nothing special but it gets the job done.",
    "Delivery was on time. The item matches the description.",
    "Average quality for the price. Neither impressed nor disappointed.",
    "It works as described. Setup was straightforward.",
    "Customer service was acceptable. Issue was eventually resolved.",
    "Decent product. A few minor improvements could make it great.",
    "Not bad, not great. I would probably buy again if the price drops.",
    "Functional and reliable. Would appreciate more colour options.",
    "Meets basic requirements. Documentation could be clearer.",
    "It does the job. Packaging was a bit excessive though.",
]

NEGATIVE_TEMPLATES = [
    "Terrible experience. The product broke after two days of use.",
    "Very disappointed. Does not match the description at all.",
    "Customer support was unhelpful and dismissive of my complaints.",
    "Waste of money. Would not recommend to anyone.",
    "Arrived damaged and the return process was a nightmare.",
    "Poor quality materials. Looks nothing like the photos.",
    "Multiple defects out of the box. Extremely frustrating.",
    "The worst purchase I have ever made. Avoid at all costs.",
    "Delayed by two weeks with no communication whatsoever.",
    "Features advertised are simply not present in the product.",
]


def generate_sample_data(n_samples: int = 300, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a balanced synthetic customer-review dataset.

    Returns a DataFrame with columns: review_text, sentiment, nps_score.
    """
    rng = np.random.default_rng(random_state)
    per_class = n_samples // 3
    rows = []

    for templates, label, nps_range in [
        (POSITIVE_TEMPLATES, "positive", (9, 11)),
        (NEUTRAL_TEMPLATES,  "neutral",  (7, 9)),
        (NEGATIVE_TEMPLATES, "negative", (0, 7)),
    ]:
        for _ in range(per_class):
            text = rng.choice(templates)
            # Add minor variation
            if rng.random() > 0.5:
                text = text + " " + rng.choice(["Overall good.", "Would consider again.", "Time will tell."])
            rows.append({
                "review_text": text,
                "sentiment": label,
                "nps_score": int(rng.integers(*nps_range)),
            })

    df = pd.DataFrame(rows).sample(frac=1, random_state=random_state).reset_index(drop=True)
    logger.info("Generated %d synthetic samples.", len(df))
    return df
