# ============================================================
# DAY 4: Flask API serving the fine-tuned DistilBERT model
# Endpoints:
#   GET  /health   -> {"status": "ok"}
#   POST /analyze  -> {"risk_score", "summary", "flagged_clauses", ...}
# ============================================================
import os
import re
import json

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ---------- Load model ONCE at startup (slow part, ~5s) ----------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "privacy_model")
print("Loading model from", MODEL_DIR, "...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()  # inference mode (disables dropout)

with open(os.path.join(MODEL_DIR, "label_map.json")) as f:
    ID2LABEL = {int(k): v for k, v in json.load(f)["id2label"].items()}
print("Model ready. Labels:", ID2LABEL)

MAX_LENGTH = 128       # same as training
MAX_CLAUSES = 200      # safety cap so huge policies can't overload the server
BATCH_SIZE = 16

app = Flask(__name__)
CORS(app)  # allow the Chrome extension (different origin) to call this API


# ---------- Helpers ----------
def split_into_clauses(text: str) -> list[str]:
    """Split raw policy text into sentence-level clauses the model can classify."""
    text = re.sub(r"\s+", " ", text).strip()
    # split on sentence endings followed by a capital letter or digit
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    # keep only meaningful clauses (same 40-char rule as training)
    return [p.strip() for p in parts if len(p.strip()) >= 40][:MAX_CLAUSES]


def classify_clauses(clauses: list[str]):
    """Run the model in batches. Returns [(clause, label, confidence), ...]."""
    results = []
    with torch.no_grad():
        for i in range(0, len(clauses), BATCH_SIZE):
            batch = clauses[i:i + BATCH_SIZE]
            enc = tokenizer(batch, truncation=True, padding=True,
                            max_length=MAX_LENGTH, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1)
            for clause, p in zip(batch, probs):
                idx = int(p.argmax())
                results.append((clause, ID2LABEL[idx], float(p[idx])))
    return results


def compute_risk_score(results) -> int:
    """Convert label mix into a 1-10 score. Risky clauses weigh the most,
    third-party sharing next, neutral slightly, safe not at all.
    Each clause's weight is scaled by the model's confidence."""
    if not results:
        return 1
    danger_weight = {"safe": 0.0, "neutral": 0.15, "risky": 1.0, "third_party": 0.6}
    total = sum(danger_weight[label] * conf for _, label, conf in results)
    ratio = total / len(results)                  # 0.0 (all safe) .. 1.0 (all risky)
    return max(1, min(10, round(1 + ratio * 15)))  # x15 so realistic mixes spread 1-10


def build_summary(results, score: int) -> str:
    """Plain-English summary built from the classification counts."""
    counts = {"safe": 0, "neutral": 0, "risky": 0, "third_party": 0}
    for _, label, _ in results:
        counts[label] += 1
    n = len(results)

    level = ("low" if score <= 3 else "moderate" if score <= 6 else "high")
    parts = [f"This privacy policy contains {n} analyzed clauses and has a {level} "
             f"overall privacy risk ({score}/10)."]
    if counts["third_party"]:
        parts.append(f"{counts['third_party']} clause(s) describe sharing your data "
                     f"with third parties such as advertisers or partners.")
    if counts["risky"]:
        parts.append(f"{counts['risky']} clause(s) are concerning, typically covering "
                     f"indefinite data retention or the right to change the policy "
                     f"without notice.")
    if counts["safe"]:
        parts.append(f"{counts['safe']} clause(s) cover standard practices like data "
                     f"security measures and your access or deletion rights.")
    if not counts["risky"] and not counts["third_party"]:
        parts.append("No risky or third-party sharing clauses were detected.")
    return " ".join(parts)


# ---------- Endpoints ----------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/analyze", methods=["POST"])
def analyze():
    # --- validate input ---
    data = request.get_json(silent=True)
    if not data or not isinstance(data.get("text"), str):
        return jsonify({"error": "Send JSON: {\"text\": \"<policy text>\"}"}), 400
    text = data["text"].strip()
    if len(text) < 100:
        return jsonify({"error": "Text too short to be a privacy policy (min 100 chars)."}), 400

    clauses = split_into_clauses(text)
    if not clauses:
        return jsonify({"error": "Could not extract any clauses from the text."}), 400

    results = classify_clauses(clauses)
    score = compute_risk_score(results)

    # flagged = risky + third_party clauses, most confident first
    flagged = [
        {"clause": c[:400], "label": label, "confidence": round(conf, 3)}
        for c, label, conf in results if label in ("risky", "third_party")
    ]
    flagged.sort(key=lambda x: x["confidence"], reverse=True)

    counts = {"safe": 0, "neutral": 0, "risky": 0, "third_party": 0}
    for _, label, _ in results:
        counts[label] += 1

    return jsonify({
        "risk_score": score,
        "summary": build_summary(results, score),
        "flagged_clauses": flagged[:15],   # top 15 keeps the popup readable
        "label_counts": counts,
        "clauses_analyzed": len(results),
    })


if __name__ == "__main__":
    # PORT env var is used by Render/Railway on Day 5; defaults to 5000 locally
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
