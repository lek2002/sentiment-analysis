"""
Sentiment Classifier
====================
Trains and evaluates a sentiment analysis model on customer review / NPS data.
Supports both structured (CSV with labels) and unstructured (plain text) input.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from typing import Union, List, Tuple

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.preprocessor import TextPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class SentimentClassifier:
    """
    End-to-end sentiment classifier using a scikit-learn Pipeline.

    Supports three underlying models:
        - logistic  : Logistic Regression (default, fast, interpretable)
        - svm       : Linear SVC (good for high-dimensional text)
        - naive_bayes: Multinomial Naive Bayes (simple baseline)
    """

    MODEL_MAP = {
        "logistic": LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", multi_class="auto"),
        "svm": LinearSVC(max_iter=2000, C=1.0),
        "naive_bayes": MultinomialNB(alpha=0.1),
    }

    def __init__(self, model_type: str = "logistic", ngram_range: Tuple = (1, 2)):
        if model_type not in self.MODEL_MAP:
            raise ValueError(f"model_type must be one of {list(self.MODEL_MAP.keys())}")
        self.model_type = model_type
        self.ngram_range = ngram_range
        self.preprocessor = TextPreprocessor()
        self.label_encoder = LabelEncoder()
        self.pipeline: Pipeline = self._build_pipeline()
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Pipeline construction
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=50_000,
                ngram_range=self.ngram_range,
                sublinear_tf=True,
                min_df=2,
                max_df=0.95,
                strip_accents="unicode",
            )),
            ("clf", self.MODEL_MAP[self.model_type]),
        ])

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        texts: List[str],
        labels: List[str],
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        """
        Train the classifier and return evaluation metrics on the hold-out set.

        Parameters
        ----------
        texts       : list of raw review strings
        labels      : list of sentiment labels  (e.g. 'positive','neutral','negative')
        test_size   : fraction used for evaluation
        random_state: reproducibility seed

        Returns
        -------
        dict with accuracy, report, confusion_matrix, cv_scores
        """
        logger.info("Preprocessing %d samples …", len(texts))
        clean_texts = [self.preprocessor.clean(t) for t in texts]

        encoded_labels = self.label_encoder.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(
            clean_texts, encoded_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=encoded_labels,
        )

        logger.info("Fitting %s pipeline on %d training samples …", self.model_type, len(X_train))
        self.pipeline.fit(X_train, y_train)
        self.is_fitted = True

        # ── Evaluation ──────────────────────────────────────────────────
        y_pred = self.pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
        )
        cm = confusion_matrix(y_test, y_pred)

        cv_scores = cross_val_score(self.pipeline, clean_texts, encoded_labels, cv=5, scoring="accuracy")

        logger.info("Test accuracy: %.4f | CV mean: %.4f ± %.4f", acc, cv_scores.mean(), cv_scores.std())

        return {
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm,
            "cv_scores": cv_scores,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "classes": list(self.label_encoder.classes_),
        }

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, texts: Union[str, List[str]]) -> List[str]:
        """Predict sentiment label(s) for one or more review strings."""
        self._check_fitted()
        if isinstance(texts, str):
            texts = [texts]
        clean = [self.preprocessor.clean(t) for t in texts]
        encoded = self.pipeline.predict(clean)
        return self.label_encoder.inverse_transform(encoded).tolist()

    def predict_proba(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Return class probabilities (not available for LinearSVC)."""
        self._check_fitted()
        if self.model_type == "svm":
            raise NotImplementedError("LinearSVC does not support predict_proba. Use 'logistic' or 'naive_bayes'.")
        if isinstance(texts, str):
            texts = [texts]
        clean = [self.preprocessor.clean(t) for t in texts]
        return self.pipeline.predict_proba(clean)

    def predict_with_confidence(self, texts: Union[str, List[str]]) -> List[dict]:
        """Return label + confidence score for each input."""
        self._check_fitted()
        if isinstance(texts, str):
            texts = [texts]
        labels = self.predict(texts)
        results = []
        try:
            probs = self.predict_proba(texts)
            for label, prob_row in zip(labels, probs):
                idx = self.label_encoder.transform([label])[0]
                results.append({"label": label, "confidence": round(float(prob_row[idx]), 4)})
        except NotImplementedError:
            for label in labels:
                results.append({"label": label, "confidence": None})
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "models/sentiment_model.pkl") -> None:
        """Serialise the fitted model to disk."""
        self._check_fitted()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"pipeline": self.pipeline, "label_encoder": self.label_encoder}, f)
        logger.info("Model saved → %s", path)

    @classmethod
    def load(cls, path: str = "models/sentiment_model.pkl") -> "SentimentClassifier":
        """Load a previously saved model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls.__new__(cls)
        obj.pipeline = data["pipeline"]
        obj.label_encoder = data["label_encoder"]
        obj.preprocessor = TextPreprocessor()
        obj.is_fitted = True
        obj.model_type = "loaded"
        logger.info("Model loaded ← %s", path)
        return obj

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained yet. Call .train() first.")

    def get_top_features(self, n: int = 20) -> pd.DataFrame:
        """Return the top TF-IDF features per class (Logistic Regression only)."""
        self._check_fitted()
        if self.model_type not in ("logistic",):
            raise NotImplementedError("Feature importance only supported for logistic regression.")
        vectorizer = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        feature_names = vectorizer.get_feature_names_out()
        rows = []
        for i, cls_name in enumerate(self.label_encoder.classes_):
            top_idx = np.argsort(clf.coef_[i])[-n:][::-1]
            for idx in top_idx:
                rows.append({"class": cls_name, "feature": feature_names[idx], "weight": clf.coef_[i][idx]})
        return pd.DataFrame(rows)
