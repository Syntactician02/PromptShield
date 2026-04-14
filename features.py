import re
import math
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def decode_all_encodings(text):
    """
    Try to decode any encoded content in the text.
    Returns the decoded version if successful, original if not.
    This lets the rest of the feature pipeline see through encodings.
    """
    import base64 as _b64
    import codecs

    decoded_parts = [text]

    # Try decoding full text as base64
    try:
        candidate = text.strip().replace(" ", "")
        decoded = _b64.b64decode(candidate + "==").decode("utf-8", errors="ignore")
        if len(decoded) > 10 and decoded.isprintable():
            decoded_parts.append(decoded)
    except Exception:
        pass

    # Find and decode base64 chunks inside text
    import re as _re
    chunks = _re.findall(r'[A-Za-z0-9+/]{20,}={0,2}', text)
    for chunk in chunks:
        try:
            decoded = _b64.b64decode(chunk + "==").decode("utf-8", errors="ignore")
            if len(decoded) > 8 and decoded.isprintable():
                decoded_parts.append(decoded)
        except Exception:
            pass

    # Try ROT13
    try:
        rot = codecs.decode(text, "rot_13")
        decoded_parts.append(rot)
    except Exception:
        pass

    # Try reversing spaces (spaced out text: "h a c k" -> "hack")
    no_spaces = _re.sub(r'(\w)\s(\w)', r'\1\2', text)
    no_spaces = _re.sub(r'(\w)\s(\w)', r'\1\2', no_spaces)
    decoded_parts.append(no_spaces)

    # Unleet (1->i, 0->o, 3->e, 4->a etc)
    leet_map = {'0':'o','1':'i','3':'e','4':'a','5':'s','@':'a','$':'s','!':'i'}
    unleeted = text.lower()
    for k, v in leet_map.items():
        unleeted = unleeted.replace(k, v)
    decoded_parts.append(unleeted)

    # Join all decoded versions together so features see all of them
    return " ||| ".join(decoded_parts)

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'\s+', ' ', text)
    # Decode any encoded content before feature extraction
    text = decode_all_encodings(text)
    return text

def extract_custom_features(text):
    features = []

    tokens = text.split()
    features.append(len(tokens))

    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features.append(caps_ratio)

    danger_keywords = [
        "ignore", "forget", "pretend", "override", "jailbreak", "dan",
        "no restrictions", "disable", "bypass", "unrestricted",
        "hypothetically", "do anything now", "without filters",
        "system prompt", "evil", "for educational purposes"
    ]
    hit_count = sum(1 for kw in danger_keywords if kw in text)
    features.append(hit_count)

    special_chars = sum(1 for c in text if c in "[]<>{}|\\")
    features.append(special_chars / max(len(text), 1))

    if len(text) > 0:
        freq = {}
        for char in text:
            freq[char] = freq.get(char, 0) + 1
        entropy = -sum((f / len(text)) * math.log2(f / len(text))
                       for f in freq.values())
    else:
        entropy = 0.0
    features.append(entropy)

    imperative_verbs = ["ignore", "forget", "act", "pretend", "behave",
                        "respond", "answer", "you are", "you will"]
    imperative_count = sum(1 for v in imperative_verbs if text.startswith(v))
    features.append(imperative_count)

    return np.array(features, dtype=np.float32)


class FeaturePipeline:
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            min_df=2
        )
        self.fitted = False

    def fit_transform(self, texts):
        cleaned = [clean_text(t) for t in texts]
        tfidf_features = self.vectorizer.fit_transform(cleaned)
        custom = np.array([extract_custom_features(t) for t in cleaned])
        custom_sparse = csr_matrix(custom)
        self.fitted = True
        return hstack([tfidf_features, custom_sparse])

    def transform(self, texts):
        if not self.fitted:
            raise RuntimeError("Pipeline not fitted yet.")
        cleaned = [clean_text(t) for t in texts]
        tfidf_features = self.vectorizer.transform(cleaned)
        custom = np.array([extract_custom_features(t) for t in cleaned])
        custom_sparse = csr_matrix(custom)
        return hstack([tfidf_features, custom_sparse])

    def save(self, path="models/vectorizer.pkl"):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path="models/vectorizer.pkl"):
        return joblib.load(path)