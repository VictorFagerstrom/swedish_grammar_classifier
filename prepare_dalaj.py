"""Audit official DaLAJ-GED splits and optionally write experiment JSONL."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

LABELS = {"incorrect": 0, "correct": 1}
SPLITS = ("train", "dev", "test")


def fingerprint(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def read_split(path):
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if row["label"] not in LABELS or not isinstance(row["sentence"], str) or not row["sentence"].strip():
            raise ValueError(f"{path}:{line_number}: invalid sentence or label")
        rows.append(row)
    return rows


def corrected_text(row):
    text = row["sentence"]
    meta = row["meta"]
    start, stop = (meta["error_span"][key] for key in ("start", "stop"))
    pair = meta["confusion_pair"]
    original, correction = pair["incorrect_span"], pair["correction"]
    if (
        isinstance(start, int) and isinstance(stop, int)
        and 0 <= start <= stop <= len(text)
        and isinstance(correction, str)
        and text[start:stop] == (original or "")
        and (start < stop or correction)
    ):
        return text[:start] + correction + text[stop:]
    return None


def family_keys(row):
    texts = [row["sentence"]]
    corrected = corrected_text(row)
    if corrected is not None:
        texts.append(corrected)
    return {key for text in texts if (key := fingerprint(text))}


def audit(data):
    for split, rows in data.items():
        words = sorted(len(row["sentence"].split()) for row in rows)
        by_source = defaultdict(Counter)
        by_text = defaultdict(set)
        for row in rows:
            by_source[row["meta"]["data_source"]][row["label"]] += 1
            by_text[row["sentence"]].add(row["label"])
        incorrect = [row for row in rows if row["label"] == "incorrect"]
        errors = Counter(row["meta"]["error_label"] for row in incorrect)
        print(f"{split}: {len(rows)} rows, {dict(Counter(row['label'] for row in rows))}")
        print(f"  words p50/p95/max: {words[len(words)//2]}/{words[int(.95*len(words))]}/{words[-1]}")
        print(f"  repeated exact rows: {len(rows)-len(by_text)}; conflicting texts: "
              f"{sum(len(labels) > 1 for labels in by_text.values())}")
        print(f"  usable corrections: {sum(corrected_text(row) is not None for row in incorrect)}/{len(incorrect)}")
        print(f"  error tags: {dict(errors.most_common())}")
        for source, labels in by_source.items():
            print(f"  {source}: {dict(labels)}")

    for name, keys in (
        ("exact", lambda row: {row["sentence"]}),
        ("case/punctuation/whitespace normalized", lambda row: {fingerprint(row["sentence"])} - {""}),
        ("including reconstructed corrections", family_keys),
    ):
        split_keys = {split: set().union(*(keys(row) for row in rows)) for split, rows in data.items()}
        for left, right in combinations(data, 2):
            print(f"{name}, {left}/{right}: {len(split_keys[left] & split_keys[right])} shared keys")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("dalaj-ged-superlim"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = {split: read_split(args.source / f"dalaj-ged-superlim_{split}.jsonl") for split in SPLITS}
    audit(data)
    if args.output is None:
        return

    # Give test precedence over dev and both held-out splits precedence over train.
    # Reserve keys from the entire higher-priority split, even if a row is dropped.
    reserved = set()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in reversed(SPLITS):
        rows = data[split]
        keys_by_row = [family_keys(row) for row in rows]
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            kept = 0
            for row, keys in zip(rows, keys_by_row):
                if keys & reserved:
                    continue
                prepared = {**row, "text": row["sentence"], "target": LABELS[row["label"]]}
                stream.write(json.dumps(prepared, ensure_ascii=False) + "\n")
                kept += 1
        print(f"Prepared {split}: {kept}/{len(rows)} retained")
        reserved.update(key for keys in keys_by_row for key in keys)


if __name__ == "__main__":
    main()
