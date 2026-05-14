"""
Tests
=====
Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessor import TextPreprocessor
from src.data_loader import generate_sample_data, nps_score_to_sentiment, DataLoader
from src.sentiment_classifier import SentimentClassifier


# ──────────────────────────────────────────────────────────────────────────────
# TextPreprocessor
# ──────────────────────────────────────────────────────────────────────────────

class TestTextPreprocessor:
    def setup_method(self):
        self.pp = TextPreprocessor()

    def test_lowercases(self):
        assert self.pp.clean("HELLO WORLD") == self.pp.clean("hello world")

    def test_removes_urls(self):
        out = self.pp.clean("Visit https://example.com for details")
        assert "http" not in out and "example" not in out

    def test_removes_html(self):
        out = self.pp.clean("<b>Great product</b>")
        assert "<b>" not in out and "great" in out

    def test_expands_contractions(self):
        out = self.pp.clean("I won't buy this again")
        assert "not" in out

    def test_removes_punctuation(self):
        out = self.pp.clean("Hello, world!")
        assert "," not in out and "!" not in out

    def test_removes_numbers(self):
        out = self.pp.clean("Ordered 3 items on 2024-01-15")
        assert "3" not in out

    def test_empty_string(self):
        assert self.pp.clean("") == ""

    def test_non_string(self):
        assert self.pp.clean(None) == ""


# ──────────────────────────────────────────────────────────────────────────────
# NPS mapper
# ──────────────────────────────────────────────────────────────────────────────

class TestNPSMapper:
    @pytest.mark.parametrize("score,expected", [
        (10, "positive"), (9, "positive"),
        (8,  "neutral"),  (7, "neutral"),
        (6,  "negative"), (0, "negative"),
    ])
    def test_mapping(self, score, expected):
        assert nps_score_to_sentiment(score) == expected


# ──────────────────────────────────────────────────────────────────────────────
# SentimentClassifier
# ──────────────────────────────────────────────────────────────────────────────

class TestSentimentClassifier:
    @pytest.fixture(scope="class")
    def trained_clf(self):
        df = generate_sample_data(n_samples=150, random_state=0)
        clf = SentimentClassifier(model_type="logistic")
        clf.train(df["review_text"].tolist(), df["sentiment"].tolist(), test_size=0.25)
        return clf

    def test_train_returns_metrics(self):
        df = generate_sample_data(n_samples=90)
        clf = SentimentClassifier()
        metrics = clf.train(df["review_text"].tolist(), df["sentiment"].tolist())
        assert "accuracy" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_predict_returns_list(self, trained_clf):
        results = trained_clf.predict(["Great product!", "Terrible service."])
        assert isinstance(results, list)
        assert len(results) == 2

    def test_predict_single_string(self, trained_clf):
        result = trained_clf.predict("I love this so much!")
        assert isinstance(result, list)
        assert len(result) == 1

    def test_predict_labels_are_valid(self, trained_clf):
        texts = ["Amazing!", "Okay I guess.", "Absolutely awful."]
        preds = trained_clf.predict(texts)
        for p in preds:
            assert p in ("positive", "neutral", "negative")

    def test_predict_proba_shape(self, trained_clf):
        probs = trained_clf.predict_proba(["Good product", "Bad product"])
        assert probs.shape == (2, 3)

    def test_predict_with_confidence(self, trained_clf):
        results = trained_clf.predict_with_confidence("Superb quality!")
        assert len(results) == 1
        assert "label" in results[0]
        assert "confidence" in results[0]

    def test_untrained_raises(self):
        clf = SentimentClassifier()
        with pytest.raises(RuntimeError):
            clf.predict("test")

    def test_invalid_model_type(self):
        with pytest.raises(ValueError):
            SentimentClassifier(model_type="gpt5")

    def test_save_and_load(self, trained_clf, tmp_path):
        path = str(tmp_path / "test_model.pkl")
        trained_clf.save(path)
        loaded = SentimentClassifier.load(path)
        assert loaded.predict("Great!") == trained_clf.predict("Great!")


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader
# ──────────────────────────────────────────────────────────────────────────────

class TestDataLoader:
    def test_generate_sample_data_shape(self):
        df = generate_sample_data(n_samples=300)
        assert len(df) == 300
        assert "review_text" in df.columns
        assert "sentiment" in df.columns

    def test_generate_sample_data_balanced(self):
        df = generate_sample_data(n_samples=300)
        counts = df["sentiment"].value_counts()
        assert counts["positive"] == counts["negative"] == counts["neutral"]

    def test_from_csv(self, tmp_path):
        csv_path = tmp_path / "test.csv"
        pd.DataFrame({
            "review_text": ["Good", "Bad", "Okay"],
            "sentiment":   ["positive", "negative", "neutral"],
        }).to_csv(csv_path, index=False)
        df = DataLoader.from_csv(str(csv_path))
        assert len(df) == 3
        assert "sentiment" in df.columns

    def test_nps_derived_labels(self, tmp_path):
        csv_path = tmp_path / "nps.csv"
        pd.DataFrame({
            "comment":   ["Excellent!", "Fine.", "Terrible."],
            "nps_score": [10, 7, 2],
        }).to_csv(csv_path, index=False)
        df = DataLoader.from_csv(str(csv_path), text_col="comment", label_col=None, nps_col="nps_score")
        assert df.loc[0, "sentiment"] == "positive"
        assert df.loc[1, "sentiment"] == "neutral"
        assert df.loc[2, "sentiment"] == "negative"
