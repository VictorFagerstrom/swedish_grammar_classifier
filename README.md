# Swedish grammatical correctness scorer

Scores Swedish text from 0 to 1. The scorer combines AI Sweden’s ModernBERT-base, fine-tuned on DaLAJ-GED, with a support vector regressor (SVR) fitted on the assignment’s graded examples.

[Model](https://huggingface.co/vfagerstrom/swedish-correctness-modernbert-base) · [Training dataset](https://huggingface.co/datasets/vfagerstrom/dalaj-ged-swedish-correctness) · [Original assignment](https://github.com/nicher92/swedish_correctness_classifier)

## Run predictions

Use Python 3.12. The first run downloads the encoder, tokenizer, and fitted SVR from the model revision pinned in `predict.py`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-baseline.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Input JSONL has one record per line, such as `{"id": 42, "text": "Ska vi börja nästa månad?"}`. Output records preserve each `id` and add a `score` between 0 and 1. The scorer uses up to 256 tokens per input.

## Reproduce training

1. Download the pinned prepared data, or regenerate it with `python prepare_dalaj.py --source dalaj-ged-superlim --output prepared-dalaj` after extracting the original DaLAJ-GED SuperLim v2.0 files. [Original DaLAJ-GED release](https://doi.org/10.23695/kxvz-tx42)

   ```bash
   hf download vfagerstrom/dalaj-ged-swedish-correctness train.jsonl dev.jsonl test.jsonl \
     --repo-type dataset --revision d43090e77802781975fab1a682d18851ece32a74 \
     --local-dir prepared-dalaj
   ```

2. On a Colab GPU, put `train_classifier.py`, `requirements-classifier.txt`, and `prepared-dalaj/` in the runtime’s working directory. The original run used a Tesla T4. Save the complete `classifier-checkpoint/` folder before ending the session.

   ```bash
   python -m pip install -r requirements-classifier.txt
   python -m pip uninstall -y torchaudio
   python train_classifier.py --data prepared-dalaj --output classifier-checkpoint \
     --revision 0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb --epochs 1 --batch-size 16 --seed 42
   ```

3. On your Mac, put the checkpoint at `classifier-checkpoint/` and the assignment’s graded training file at `data/train.jsonl`. The SVR fits on 382 examples and holds out 96 using a grouped split with seed 42. [Pinned assignment data](https://github.com/nicher92/swedish_correctness_classifier/tree/a3f4f81b16694473f528975f20939e4ca586c88a/data)

   ```bash
   python train_graded.py --checkpoint ./classifier-checkpoint --epsilon 0.10 \
     --output ./classifier-checkpoint/graded-svr.joblib
   ```

## Evaluate

Place the assignment’s `test.jsonl` and `test_labels.jsonl` in `data/`. Run `python evaluate.py` for the published model. To evaluate a locally reproduced model, run:

```bash
CORRECTNESS_CLASSIFIER=./classifier-checkpoint \
CORRECTNESS_REGRESSOR=./classifier-checkpoint/graded-svr.joblib python evaluate.py
```

For the starter baseline, run `python train.py` followed by `python evaluate.py --baseline`.

| Model | Spearman | ROC-AUC | Time |
|---|---:|---:|---:|
| Starter baseline | 0.528 | 0.783 | 11.3 s |
| DaLAJ encoder + graded SVR | 0.645 | 0.805 | 6.0 s |

Results are from the assignment’s 120 public examples on a MacBook Air M2 CPU. Timing includes model loading and excludes the initial download.

DaLAJ-GED was created by Elena Volodina and Yousuf Ali Mohammed at Språkbanken Text, University of Gothenburg, and is distributed under CC BY 4.0. [Dataset attribution and preparation details](https://huggingface.co/datasets/vfagerstrom/dalaj-ged-swedish-correctness)
