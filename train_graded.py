"""Fit the starter SVR to frozen encoder embeddings."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import AutoModel, AutoTokenizer

from predict import classifier_scores, device, embed
from train_classifier import MAX_LENGTH

SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder", help="Override the embedding encoder for a comparison")
    parser.add_argument("--revision", help="Pinned revision for --encoder")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.data.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    texts = [row["text"] for row in rows]
    targets = np.array([row["score"] for row in rows])
    groups = [row["group"] for row in rows]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, dev = next(split.split(texts, groups=groups))
    print(f"{len(train)} training rows and {len(dev)} validation rows", flush=True)

    encoder_id = args.encoder or args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(encoder_id, revision=args.revision)
    encoder = AutoModel.from_pretrained(encoder_id, revision=args.revision).to(device).eval()
    features = embed(texts, tokenizer, encoder,
                     max_length=getattr(encoder.config, "correctness_max_length", MAX_LENGTH))
    regressor = make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=args.epsilon))
    regressor.fit(features[train], targets[train])
    adapted = np.clip(regressor.predict(features[dev]), 0, 1)

    original = classifier_scores([texts[i] for i in dev], args.checkpoint)
    good = [rows[i]["label"] == "good" for i in dev]
    adapted_name = f"{encoder_id} + graded SVR (epsilon={args.epsilon:g})"
    for name, scores in (("DaLAJ classifier", original), (adapted_name, adapted)):
        print(f"{name}: Spearman {spearmanr(targets[dev], scores).correlation:.4f}, "
              f"ROC-AUC {roc_auc_score(good, scores):.4f}")
    joblib.dump(regressor, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
