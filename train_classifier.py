"""Fine-tune ModernBERT on prepared DaLAJ-GED and select by learner dev AUC."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

BASE_MODEL = "AI-Sweden-Models/ModernBERT-base"
BASE_REVISION = "0bf7382"
MAX_LENGTH = 256
LEARNER_SOURCE = "Dalaj.v.2 -- SweLL gold"


def collate(rows, tokenizer):
    inputs = tokenizer(
        [row["text"] for row in rows], padding=True, truncation=True,
        max_length=MAX_LENGTH, return_token_type_ids=False, return_tensors="pt",
    )
    return inputs, torch.tensor([row["target"] for row in rows])


@torch.inference_mode()
def validate(model, batches, rows, device):
    model.eval()
    scores = []
    for inputs, _ in batches:
        logits = model(**inputs.to(device)).logits
        scores.extend(logits.softmax(dim=-1)[:, 1].cpu().tolist())
    labels = [row["target"] for row in rows]
    learner = [i for i, row in enumerate(rows) if row["meta"]["data_source"] == LEARNER_SOURCE]
    return {
        "dev_auc": roc_auc_score(labels, scores),
        "learner_dev_auc": roc_auc_score([labels[i] for i in learner], [scores[i] for i in learner]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, help="Limit the run for a smoke test")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("epochs, batch size and max steps must be positive")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    revision = args.revision or (BASE_REVISION if args.base_model == BASE_MODEL else None)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, revision=revision, attn_implementation="sdpa",
        id2label={0: "incorrect", 1: "correct"}, label2id={"incorrect": 0, "correct": 1},
    ).to(device)
    model.config.correctness_max_length = MAX_LENGTH
    parameters = sum(parameter.numel() for parameter in model.parameters())
    hardware = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    print(f"{parameters:,} parameters on {hardware}", flush=True)

    train, dev = (
        [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        for split in ("train", "dev")
    )
    batch = partial(collate, tokenizer=tokenizer)
    train_batches = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=batch)
    dev_batches = DataLoader(dev, batch_size=args.batch_size, collate_fn=batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best = -1
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, labels in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs.to(device), labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 100 == 0:
                print(f"Step {step}: loss {loss.item():.4f}", flush=True)
            if step == args.max_steps:
                break
        metrics = validate(model, dev_batches, dev, device)
        result = dict(metrics, epoch=epoch, step=step, seed=args.seed, batch_size=args.batch_size,
                      base_model=args.base_model, revision=revision, parameters=parameters, hardware=hardware)
        print(json.dumps(result), flush=True)
        if metrics["learner_dev_auc"] > best:
            best = metrics["learner_dev_auc"]
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)
            (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if step == args.max_steps:
            break


if __name__ == "__main__":
    main()
