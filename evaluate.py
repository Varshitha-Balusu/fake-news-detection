"""Evaluate the saved classifier once on the held-out test set."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).parent
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "artifacts" / "fake_news_model.joblib"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train it first.")
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test file not found at {TEST_PATH}.")

    frame = pd.read_csv(TEST_PATH).fillna("")
    if "text" not in frame or "label" not in frame:
        raise ValueError("test.csv must have text and label columns")
    text = frame["title"].astype(str) + " " + frame["text"].astype(str) if "title" in frame else frame["text"].astype(str)
    labels = frame["label"].astype(str).str.strip().str.lower()
    keep = text.str.strip().ne("") & labels.isin(["fake", "real"])
    text, labels = text[keep], labels[keep]

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(text)
    print(f"Test articles: {len(labels)}")
    print(f"Accuracy: {accuracy_score(labels, predictions):.3f}\n")
    print("Classification report:")
    print(classification_report(labels, predictions, labels=["fake", "real"], digits=3))
    print("Confusion matrix (rows = actual, columns = predicted; fake, real):")
    print(confusion_matrix(labels, predictions, labels=["fake", "real"]))


if __name__ == "__main__":
    main()
