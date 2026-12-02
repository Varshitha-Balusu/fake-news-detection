"""Train a TF-IDF logistic regression model with a simple self-training loop."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"


def read_csv(name):
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Put the prepared CSV files in the data folder.")
    frame = pd.read_csv(path).fillna("")
    if "text" not in frame or "label" not in frame:
        raise ValueError(f"{name} must contain text and label columns")
    frame["text"] = frame["title"].astype(str) + " " + frame["text"].astype(str) if "title" in frame else frame["text"].astype(str)
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    return frame[frame.text.str.strip().ne("") & frame.label.isin(["fake", "real"])].copy()


def main():
    train = read_csv("trainingdata.csv")
    validation_path = DATA / "validation.csv"
    validation = read_csv("validation.csv") if validation_path.exists() else None
    # Reserve 20% of training rows as unlabeled; their labels are deliberately hidden
    # from the model and used only to demonstrate self-training.
    train = train.sample(frac=1, random_state=42).reset_index(drop=True)
    cut = int(len(train) * 0.8)
    labeled = train.iloc[:cut]
    pool = train.iloc[cut:]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=100000, ngram_range=(1, 2), min_df=2)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(labeled.text, labeled.label)

    # Add only high-confidence pseudo-labels, then refit. Limit to two rounds.
    for round_number in range(1, 3):
        if pool.empty:
            break
        probs = model.predict_proba(pool.text)
        confidence = probs.max(axis=1)
        selected = confidence >= 0.95
        print(f"Self-training round {round_number}: adding {selected.sum()} of {len(pool)} unlabeled articles")
        if not selected.any():
            break
        pseudo = pool.loc[selected, ["text"]].copy()
        pseudo["label"] = model.classes_[probs[selected].argmax(axis=1)]
        labeled = pd.concat([labeled[["text", "label"]], pseudo], ignore_index=True)
        pool = pool.loc[~selected].copy()
        model.fit(labeled.text, labeled.label)

    if validation is not None:
        print("Validation performance:")
        print(classification_report(validation.label, model.predict(validation.text), digits=3))
    else:
        print("No validation.csv found; skipping validation report. You can still train the model.")
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "fake_news_model.joblib")
    print(f"Saved model to {ARTIFACTS / 'fake_news_model.joblib'}")


if __name__ == "__main__":
    main()
