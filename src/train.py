import os, json, yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample_messages.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
CONFIG = ROOT / "config" / "config.yaml"

def load_config():
    with open(CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()
    df = pd.read_csv(DATA)

    # map labels to 0/1 where 1 -> fake (positive)
    df["y"] = (df["label"].str.lower() == "fake").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["y"],
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=df["y"]
    )

    vectorizer = TfidfVectorizer(
        ngram_range=tuple(cfg["vectorizer"]["ngram_range"]),
        min_df=cfg["vectorizer"]["min_df"],
        max_df=cfg["vectorizer"]["max_df"],
        lowercase=cfg["vectorizer"]["lowercase"],
        stop_words="english" if cfg["vectorizer"]["stop_words"] else None,
    )
    model = LogisticRegression(
        max_iter=cfg["model"]["max_iter"],
        class_weight=cfg["model"]["class_weight"]
    )

    # Fit vectorizer + model
    X_train_vec = vectorizer.fit_transform(X_train)
    model.fit(X_train_vec, y_train)

    # Evaluate
    X_test_vec = vectorizer.transform(X_test)
    proba = model.predict_proba(X_test_vec)[:, 1]
    y_pred = (proba >= cfg["threshold"]["value"]).astype(int)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    auc = roc_auc_score(y_test, proba)

    metrics = {
        "auc": float(auc),
        "precision_recall_fscore_support": {
            "precision": float(precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[0]),
            "recall": float(precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[1]),
            "f1": float(precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)[2]),
        },
        "classification_report": report
    }

    MODELS.mkdir(exist_ok=True, parents=True)
    OUTPUTS.mkdir(exist_ok=True, parents=True)

    joblib.dump(model, MODELS / "model.pkl")
    joblib.dump(vectorizer, MODELS / "vectorizer.pkl")

    with open(OUTPUTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved: models/model.pkl, models/vectorizer.pkl, outputs/metrics.json")
    print("Tip: Replace data/sample_messages.csv with your labeled dataset (text,label).")

if __name__ == "__main__":
    main()