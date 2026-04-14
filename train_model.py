import pandas as pd
from model import PromptClassifier

df = pd.read_csv("data/train.csv")
print(f"Loaded {len(df)} rows")
print(df["label"].value_counts())

clf = PromptClassifier()
clf.train(df["text"].tolist(), df["label"].astype(int).tolist())
clf.save()

print("\nTraining complete.")
print("Files saved: models/classifier.pkl, models/vectorizer.pkl, models/metadata.json")