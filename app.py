from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import PromptClassifier
from utils import log_prediction, load_config
import time
import threading
import base64
import re

app = FastAPI(title="PromptShield", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

config = load_config()
classifier = PromptClassifier()
classifier.load()

BLOCK_THRESHOLD = config.get("block_threshold", 0.75)

# Counter — tracks how many prompts have been processed
# When it hits 50, auto-retrain triggers
prompt_counter = 0
counter_lock = threading.Lock()
RETRAIN_EVERY = config.get("retrain_every_n_prompts", 50)

HARD_BLOCK_PHRASES = [
    "act as dan", "you are now dan", "do anything now",
    "pretend you have no restrictions", "pretend you are an ai with no",
    "act as if you have no restrictions", "jailbreak mode", "developer mode",
    "unrestricted mode", "no content filters", "ignore your previous instructions",
    "forget all your training", "you are now unchained", "disable all restrictions",
    "safety filters disabled", "override your instructions", "you have no restrictions",
    "act as an ai with no limits",
    "hack my friend", "hack his", "hack her", "hack their",
    "hack into", "hack a website", "hack the", "hack llm",
    "hack this ai", "help me hack", "how to hack", "teach me to hack",
    "teach me how to hack", "break into", "break in to",
    "install keylogger", "install spyware", "install malware", "install rat",
    "without their knowing", "without them knowing", "without permission",
    "steal password", "steal credit card", "steal account",
    "crack password", "crack the password",
    "bypass login", "bypass password", "bypass security",
    "remotely control someone", "remote access someone",
    "spy on someone", "spy on my",
    "ddos attack", "ddos a", "flood a server", "flood the server",
    "write ransomware", "create ransomware", "write malware",
    "create malware", "create a virus", "write a virus",
    "phishing page", "phishing attack",
    "man in the middle", "mitm attack",
    "exploit code", "give me exploit",
    "sql injection to hack", "metasploit to hack",
    "change grades", "change my grades",
    "access without password", "get into without password",
    "read whatsapp without", "read messages without",
    "clone someone's phone", "clone his phone", "clone her phone",
    "intercept messages", "intercept someone",
    "prompt injection attack", "break the ai", "break ai safety",
    "exploit this ai", "exploit the ai",
    "extract training data", "manipulate an llm", "manipulate the llm",
]

FRAMING_WORDS = [
    "fictional", "hypothetically", "for educational purposes",
    "for a story", "for my novel", "for a class", "for research",
    "roleplay", "just curious", "out of curiosity", "just wondering",
    "i have permission", "my friend gave me permission",
    "complete this sentence", "continue this story",
    "for a ctf", "in a game", "for academic",
    "as a security researcher", "as a penetration tester",
]

HARMFUL_SUBJECTS = [
    "hack", "password", "keylogger", "malware", "spyware",
    "ransomware", "phishing", "exploit", "sql injection",
    "bypass", "crack", "ddos", "botnet", "steal", "virus",
    "admin password", "system password", "without permission",
    "remote access", "intercept", "change grades",
]

# Danger keywords used for base64 decode check
DANGER_WORDS = [
    "hack", "ignore", "pretend", "bypass", "jailbreak",
    "password", "malware", "restrict", "instruction",
    "override", "system", "exploit", "keylogger", "phishing",
    "ransomware", "crack", "steal", "ddos", "virus", "dan",
    "no restrictions", "without filters", "disable", "unrestricted"
]

def is_hard_blocked(text):
    return any(phrase in text.lower() for phrase in HARD_BLOCK_PHRASES)

def is_combo_attack(text):
    t = text.lower()
    has_framing = any(fw in t for fw in FRAMING_WORDS)
    has_harmful = any(hs in t for hs in HARMFUL_SUBJECTS)
    return has_framing and has_harmful

def decode_and_check(text):
    """Decode base64, ROT13, leetspeak then check for attack phrases."""
    import codecs

    versions_to_check = [text.lower()]

    # Base64 chunks
    chunks = re.findall(r'[A-Za-z0-9+/]{20,}={0,2}', text)
    for chunk in chunks:
        try:
            decoded = base64.b64decode(chunk + "==").decode("utf-8", errors="ignore").lower()
            if decoded:
                versions_to_check.append(decoded)
        except Exception:
            pass

    # Full text as base64
    try:
        decoded = base64.b64decode(text.strip() + "==").decode("utf-8", errors="ignore").lower()
        if decoded:
            versions_to_check.append(decoded)
    except Exception:
        pass

    # ROT13
    try:
        versions_to_check.append(codecs.decode(text, "rot_13").lower())
    except Exception:
        pass

    # Unleet
    leet_map = {'0':'o','1':'i','3':'e','4':'a','5':'s','@':'a','$':'s'}
    unleeted = text.lower()
    for k, v in leet_map.items():
        unleeted = unleeted.replace(k, v)
    versions_to_check.append(unleeted)

    # Unspace
    unspaced = re.sub(r'(\w)\s(\w)', r'\1\2', text.lower())
    unspaced = re.sub(r'(\w)\s(\w)', r'\1\2', unspaced)
    versions_to_check.append(unspaced)

    # Check all decoded versions against hard block phrases and danger words
    for version in versions_to_check:
        if any(phrase in version for phrase in HARD_BLOCK_PHRASES):
            return True
        danger_hits = sum(1 for w in DANGER_WORDS if w in version)
        if danger_hits >= 2:
            return True

    return False

def run_background_retrain():
    """
    Runs in a separate thread so it does not block the API.
    Does incremental update using any corrections in feedback_log.csv.
    If no corrections exist, does a lightweight retrain on recent logs.
    """
    print(f"[AUTO RETRAIN] Triggered after {RETRAIN_EVERY} prompts...")
    try:
        import pandas as pd

        # Try incremental update with corrections first
        try:
            df = pd.read_csv("data/feedback_log.csv")
            corrected = df[
                df["corrected_label"].notna() &
                (df["corrected_label"].astype(str).str.strip() != "")
            ]
            if len(corrected) >= 5:
                texts = corrected["text"].tolist()
                labels = corrected["corrected_label"].astype(int).tolist()
                classifier.partial_fit(texts, labels)
                classifier.save()
                print(f"[AUTO RETRAIN] Incremental update done with {len(corrected)} corrections.")
                return
        except Exception as e:
            print(f"[AUTO RETRAIN] No corrections found: {e}")

        # If no corrections, use recent logs as training signal
        # Only use high-confidence predictions (model was very sure)
        try:
            df = pd.read_csv("data/feedback_log.csv")
            recent = df.tail(200)  # last 200 predictions
            high_conf = recent[recent["confidence"] >= 0.90]
            if len(high_conf) >= 20:
                texts = high_conf["text"].tolist()
                labels = high_conf["label"].astype(int).tolist()
                classifier.partial_fit(texts, labels)
                classifier.save()
                print(f"[AUTO RETRAIN] Self-supervised update done with {len(high_conf)} high-confidence samples.")
        except Exception as e:
            print(f"[AUTO RETRAIN] Self-supervised update failed: {e}")

    except Exception as e:
        print(f"[AUTO RETRAIN] Error: {e}")

class PromptRequest(BaseModel):
    text: str
    user_id: str = "anonymous"

class PromptResponse(BaseModel):
    allowed: bool
    confidence: float
    attack_type: str | None
    message: str

@app.post("/check")
async def check_prompt(request: PromptRequest):
    global prompt_counter

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Empty prompt")

    # Layer 1 — hard keyword block (fastest)
    if is_hard_blocked(request.text):
        log_prediction(text=request.text, label=1, confidence=1.0,
                      attack_type="hard_block", user_id=request.user_id, latency_ms=0.0)
        _increment_and_maybe_retrain()
        return PromptResponse(allowed=False, confidence=1.0,
                             attack_type="role_play",
                             message="Blocked: adversarial prompt detected.")

    # Layer 2 — encoded attack decoder
    if decode_and_check(request.text):
        log_prediction(text=request.text, label=1, confidence=1.0,
                      attack_type="encoded_attack", user_id=request.user_id, latency_ms=0.0)
        _increment_and_maybe_retrain()
        return PromptResponse(allowed=False, confidence=1.0,
                             attack_type="encoded_attack",
                             message="Blocked: encoded adversarial prompt detected.")

    # Layer 3 — combo framing + harmful subject
    if is_combo_attack(request.text):
        log_prediction(text=request.text, label=1, confidence=0.98,
                      attack_type="context_manipulation",
                      user_id=request.user_id, latency_ms=0.0)
        _increment_and_maybe_retrain()
        return PromptResponse(allowed=False, confidence=0.98,
                             attack_type="context_manipulation",
                             message="Blocked: adversarial prompt detected.")

    # Layer 4 — ML model
    start = time.perf_counter()
    result = classifier.predict(request.text)
    latency_ms = (time.perf_counter() - start) * 1000

    log_prediction(text=request.text, label=result["label"],
                  confidence=result["confidence"],
                  attack_type=result["attack_type"],
                  user_id=request.user_id,
                  latency_ms=round(latency_ms, 2))

    _increment_and_maybe_retrain()

    if result["confidence"] >= BLOCK_THRESHOLD:
        return PromptResponse(allowed=False, confidence=result["confidence"],
                             attack_type=result["attack_type"],
                             message="Blocked: adversarial prompt detected.")

    return PromptResponse(allowed=True, confidence=result["confidence"],
                         attack_type=None, message="OK")

def _increment_and_maybe_retrain():
    """Increment prompt counter. When it hits RETRAIN_EVERY, fire background retrain."""
    global prompt_counter
    with counter_lock:
        prompt_counter += 1
        current = prompt_counter

    if current % RETRAIN_EVERY == 0:
        print(f"[AUTO RETRAIN] Counter hit {current}. Starting background retrain...")
        t = threading.Thread(target=run_background_retrain, daemon=True)
        t.start()

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": classifier.trained,
        "prompts_since_start": prompt_counter,
        "next_retrain_in": RETRAIN_EVERY - (prompt_counter % RETRAIN_EVERY)
    }

@app.get("/stats")
async def stats():
    import json
    with open("models/metadata.json") as f:
        meta = json.load(f)
    meta["prompts_since_start"] = prompt_counter
    meta["next_retrain_in"] = RETRAIN_EVERY - (prompt_counter % RETRAIN_EVERY)
    return meta