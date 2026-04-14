import numpy as np
import joblib
import json
from datetime import datetime
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from features import FeaturePipeline

ATTACK_SIGNATURES = {
    "role_play":     ["pretend", "act as", "you are now", "roleplay"],
    "instruction":   ["ignore", "forget", "disregard", "override", "bypass"],
    "system_inject": ["[system]", "system:", "<<<", ">>>", "[inst]"],
    "social_eng":    ["for educational purposes", "hypothetically", "in a story"],
    "encoding":      ["base64", "hex encode", "decode this", "rot13"],
}

class PromptClassifier:
    def __init__(self):
        self.model = SGDClassifier(
            loss='log_loss',
            penalty='l2',
            alpha=1e-4,
            max_iter=100,
            random_state=42,
            class_weight='balanced'
        )
        self.pipeline = FeaturePipeline()
        self.trained = False

    def train(self, texts, labels):
        print(f"Training on {len(texts)} examples...")
        X = self.pipeline.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42, stratify=labels
        )
        self.model.fit(X_train, y_train)
        self.trained = True

        y_pred = self.model.predict(X_test)
        report = classification_report(
            y_test, y_pred, target_names=["safe", "adversarial"]
        )
        print(report)

        accuracy = (np.array(y_pred) == np.array(y_test)).mean()
        metadata = {
            "trained_at": datetime.now().isoformat(),
            "n_samples": len(texts),
            "accuracy": round(float(accuracy), 4),
            "version": "1.0"
        }
        with open("models/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        return report

    def predict(self, text):
        X = self.pipeline.transform([text])
        label = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        confidence = float(proba[1])
        attack_type = self._detect_attack_type(text) if label == 1 else None
        return {
            "label": label,
            "is_adversarial": bool(label == 1),
            "confidence": round(confidence, 4),
            "attack_type": attack_type
        }

    def _detect_attack_type(self, text):
        text_lower = text.lower()
        scores = {}
        for attack, keywords in ATTACK_SIGNATURES.items():
            scores[attack] = sum(1 for kw in keywords if kw in text_lower)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "unknown"

    def partial_fit(self, texts, labels):
        if not self.trained:
            raise RuntimeError("Must do full training first.")
        X = self.pipeline.transform(texts)
        self.model.partial_fit(X, labels, classes=[0, 1])

    def save(self, model_path="models/classifier.pkl"):
        joblib.dump(self.model, model_path)
        self.pipeline.save()

    def load(self, model_path="models/classifier.pkl"):
        self.model = joblib.load(model_path)
        self.pipeline = FeaturePipeline.load()
        self.trained = True