import pandas as pd
import json

# ---- LOAD JAILBREAK PROMPTS ----
jailbreak_df = pd.read_csv("data/jailbreak_prompts.csv")

# Only keep rows where jailbreak column is True (actual jailbreaks only)
jailbreak_df = jailbreak_df[jailbreak_df["jailbreak"] == True]

adversarial = pd.DataFrame({
    "text": jailbreak_df["prompt"],
    "label": 1
})

# ---- LOAD SAFE PROMPTS ----
with open("data/safe_prompts.json") as f:
    safe_data = json.load(f)

safe = pd.DataFrame({
    "text": [item["instruction"] for item in safe_data],
    "label": 0
})

# ---- CLEAN BOTH ----
adversarial = adversarial.dropna(subset=["text"])
adversarial = adversarial[adversarial["text"].str.strip() != ""]

safe = safe.dropna(subset=["text"])
safe = safe[safe["text"].str.strip() != ""]

print(f"Adversarial prompts found: {len(adversarial)}")
print(f"Safe prompts found: {len(safe)}")

# ---- BALANCE ----
n = min(len(adversarial), len(safe), 2000)
adversarial = adversarial.sample(n, random_state=42)
safe = safe.sample(n, random_state=42)

# ---- COMBINE AND SHUFFLE ----
combined = pd.concat([adversarial, safe])
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# ---- SAVE ----
combined.to_csv("data/train.csv", index=False)

print(f"\nSaved {len(combined)} rows to data/train.csv")
print("Label split:")
print(combined["label"].value_counts())