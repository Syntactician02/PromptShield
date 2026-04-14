import csv
import json
import os
from datetime import datetime

LOG_PATH = "data/feedback_log.csv"
CONFIG_PATH = "config.json"

LOG_HEADERS = ["timestamp", "text", "label", "confidence",
               "attack_type", "user_id", "latency_ms", "corrected_label"]

def log_prediction(text, label, confidence, attack_type,
                   user_id="anon", latency_ms=0.0):
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADERS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "label": label,
            "confidence": confidence,
            "attack_type": attack_type or "",
            "user_id": user_id,
            "latency_ms": latency_ms,
            "corrected_label": ""
        })

def load_config():
    if not os.path.exists(CONFIG_PATH):
        return {}
    with open(CONFIG_PATH) as f:
        return json.load(f)