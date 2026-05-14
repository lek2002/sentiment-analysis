# 🧠 Sentiment Analysis System

A production-ready sentiment classifier that automatically tags structured and unstructured customer-review data (including NPS datasets) using **scikit-learn** and **NLTK**. Built to reduce manual labelling effort and enable scalable, data-driven insights.

---

## ✨ Features

- **Three-class classification** — `positive`, `neutral`, `negative`
- **NPS-aware** — maps Net Promoter Score (0–10) to sentiment labels automatically
- **Multiple model backends** — Logistic Regression, Linear SVC, Naïve Bayes
- **Full NLP preprocessing pipeline** — tokenisation, stop-word removal, lemmatisation, contraction expansion
- **TF-IDF feature extraction** with configurable n-gram range
- **5-fold cross-validation** for robust evaluation
- **Automatic visualisations** — confusion matrix, sentiment distribution, CV scores, top features
- **Batch prediction** from CSV with confidence scores
- **Model persistence** — save and load trained models

---

## 📂 Project Structure

```
sentiment-analysis/
├── src/
│   ├── __init__.py
│   ├── sentiment_classifier.py   # Core model class
│   ├── preprocessor.py           # NLP cleaning pipeline
│   ├── data_loader.py            # CSV/Excel/text loaders + NPS mapper
│   └── visualiser.py             # Evaluation plots
├── data/
│   ├── raw/
│   │   └── sample_reviews.csv    # Example dataset
│   └── processed/                # Cleaned data (generated at runtime)
├── models/                       # Saved model files
├── results/                      # Plots and metrics (generated at runtime)
├── tests/
│   └── test_sentiment.py         # pytest test suite
├── train.py                      # Training entry-point
├── predict.py                    # Inference entry-point
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
```

### 2. Train on the built-in demo dataset

```bash
python train.py
```

This generates a synthetic dataset, trains a Logistic Regression model, evaluates it, saves the model to `models/sentiment_model.pkl`, and writes plots to `results/`.

### 3. Train on your own CSV

```bash
python train.py \
  --data data/raw/reviews.csv \
  --text-col review_text \
  --label-col sentiment
```

### 4. Train on an NPS dataset (no labels required)

```bash
python train.py \
  --data data/raw/nps_data.csv \
  --text-col comment \
  --nps-col nps_score
```

NPS mapping used:
| Score | Sentiment |
|-------|-----------|
| 9–10  | positive  |
| 7–8   | neutral   |
| 0–6   | negative  |

---

## 🔮 Predicting Sentiment

### Single review

```bash
python predict.py --text "The product quality is absolutely amazing!"
```

```
  Review    : The product quality is absolutely amazing!
  Sentiment : POSITIVE
  Confidence: 94.12%
```

### Batch prediction from CSV

```bash
python predict.py \
  --data data/raw/new_reviews.csv \
  --output results/predictions.csv
```

---

## 🐍 Python API

```python
from src import SentimentClassifier, DataLoader, generate_sample_data

# ── Train ────────────────────────────────────────────────────
df = generate_sample_data(n_samples=500)

clf = SentimentClassifier(model_type="logistic")  # or "svm", "naive_bayes"
metrics = clf.train(
    texts=df["review_text"].tolist(),
    labels=df["sentiment"].tolist(),
)
print(f"Accuracy: {metrics['accuracy']:.2%}")

# ── Save / Load ───────────────────────────────────────────────
clf.save("models/sentiment_model.pkl")
clf = SentimentClassifier.load("models/sentiment_model.pkl")

# ── Predict ───────────────────────────────────────────────────
clf.predict("Absolutely love this product!")
# → ['positive']

clf.predict_with_confidence(["Great!", "Terrible.", "It's okay."])
# → [{'label': 'positive', 'confidence': 0.96},
#    {'label': 'negative', 'confidence': 0.91},
#    {'label': 'neutral',  'confidence': 0.74}]

# ── NPS CSV → Sentiment ───────────────────────────────────────
from src import DataLoader
df = DataLoader.from_csv("data/raw/nps.csv", text_col="comment", nps_col="score")
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📊 Output Files

After training, the `results/` directory contains:

| File                        | Description                         |
|-----------------------------|-------------------------------------|
| `confusion_matrix.png`      | Predicted vs actual labels          |
| `sentiment_distribution.png`| Class balance in the dataset        |
| `cv_scores.png`             | 5-fold cross-validation accuracy    |
| `top_features.png`          | Most informative words per class    |
| `classification_report.csv` | Precision, recall, F1 per class     |
| `metrics.json`              | Summary metrics in JSON             |

---

## 🛠 Model Options

| Flag              | Options                          | Default      |
|-------------------|----------------------------------|--------------|
| `--model`         | `logistic`, `svm`, `naive_bayes` | `logistic`   |
| `--test-size`     | `0.0 – 1.0`                      | `0.2`        |
| `--save-model`    | any `.pkl` path                  | `models/...` |
| `--no-plots`      | flag                             | off          |

---

## 📋 Requirements

- Python 3.9+
- scikit-learn ≥ 1.3
- NLTK ≥ 3.8
- pandas, numpy, matplotlib, seaborn

---

## 📄 License

MIT
