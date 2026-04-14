import pandas as pd
import sys
from model import PromptClassifier
from utils import load_config

config = load_config()
RETRAIN_THRESHOLD = config.get("retrain_every_n_corrections", 50)

def load_corrections():
    df = pd.read_csv("data/feedback_log.csv")
    corrected = df[
        df["corrected_label"].notna() &
        (df["corrected_label"].astype(str).str.strip() != "")
    ]
    return corrected

def should_retrain():
    try:
        corrected = load_corrections()
        return len(corrected) >= RETRAIN_THRESHOLD
    except Exception:
        return False

def incremental_update(classifier):
    corrected = load_corrections()
    if corrected.empty:
        print("No corrections found yet.")
        return
    texts = corrected["text"].tolist()
    labels = corrected["corrected_label"].astype(int).tolist()
    print(f"Incremental update with {len(texts)} corrections...")
    classifier.partial_fit(texts, labels)
    classifier.save()
    print("Done.")

def full_retrain(classifier):
    original = pd.read_csv("data/train.csv")
    try:
        corrected = load_corrections()
        extra = corrected[["text", "corrected_label"]].rename(
            columns={"corrected_label": "label"}
        )
        combined = pd.concat([original, extra])
    except Exception:
        combined = original
    texts = combined["text"].tolist()
    labels = combined["label"].astype(int).tolist()
    print(f"Full retrain on {len(texts)} examples...")
    classifier.train(texts, labels)
    classifier.save()
    print("Done.")

if __name__ == "__main__":
    clf = PromptClassifier()
    clf.load()
    mode = sys.argv[1] if len(sys.argv) > 1 else "incremental"
    if mode == "full":
        full_retrain(clf)
    else:
        incremental_update(clf)