import argparse
import json
import os
import numpy as np
import torch
import joblib
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

MODEL = "AI-Sweden-Models/ModernBERT-large"
SUBMISSION_MODEL = "vfagerstrom/swedish-correctness-modernbert-base"
SUBMISSION_REVISION = "1467e88851a1665457db1a4dfeb103d14c26875c"
SUBMISSION_FILES = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "graded-svr.joblib",
)
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    return tok, model


@torch.no_grad()
def embed(texts, tok, model, batch_size=16, max_length=128):
    collate = lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    out = []
    for enc in DataLoader(texts, batch_size=batch_size, collate_fn=collate):
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())  # mean over real tokens only
    return torch.cat(out).numpy()


@torch.inference_mode()
def classifier_scores(texts, checkpoint, batch_size=16):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    correct_index = model.config.label2id["correct"]
    scores = []
    for batch in DataLoader(texts, batch_size=batch_size):
        inputs = tokenizer(
            batch, padding=True, truncation=True, max_length=model.config.correctness_max_length,
            return_token_type_ids=False, return_tensors="pt",
        ).to(device)
        probabilities = model(**inputs).logits.float().softmax(dim=-1)
        scores.extend(probabilities[:, correct_index].cpu().tolist())
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score Swedish texts for grammatical correctness (0 = poor, 1 = good).")
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=os.environ.get("CORRECTNESS_REGRESSOR"),
                        help="local joblib regressor for the selected encoder")
    parser.add_argument("--baseline", action="store_true", help="run the starter baseline")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    texts = [row["text"] for row in rows]
    checkpoint = os.environ.get("CORRECTNESS_CLASSIFIER")
    regressor_path = args.model
    if texts and not (args.baseline or checkpoint or regressor_path):
        checkpoint = snapshot_download(
            SUBMISSION_MODEL, revision=SUBMISSION_REVISION, allow_patterns=list(SUBMISSION_FILES),
        )
        regressor_path = os.path.join(checkpoint, "graded-svr.joblib")
    if not texts:
        scores = []
    elif checkpoint and regressor_path and not args.baseline:
        tok = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModel.from_pretrained(checkpoint).to(device).eval()
        embeddings = embed(texts, tok, model, max_length=model.config.correctness_max_length)
        scores = np.clip(joblib.load(regressor_path).predict(embeddings), 0, 1)
    elif checkpoint and not args.baseline:
        scores = classifier_scores(texts, checkpoint)
    else:
        tok, model = load_encoder()
        regressor = joblib.load(regressor_path or "svr.joblib")
        scores = np.clip(regressor.predict(embed(texts, tok, model)), 0, 1)  # SVR can overshoot

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}, allow_nan=False) + "\n")
