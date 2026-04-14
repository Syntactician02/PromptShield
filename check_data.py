import pandas as pd
import json

# Check jailbreak file
print("=== JAILBREAK CSV COLUMNS ===")
df = pd.read_csv("data/jailbreak_prompts.csv")
print(df.columns.tolist())
print(df.head(3))

print("\n=== SAFE JSON KEYS ===")
with open("data/safe_prompts.json") as f:
    data = json.load(f)
print(type(data))
print(data[0])  # print first item to see structure