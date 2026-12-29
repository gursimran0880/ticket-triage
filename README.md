# Ticket triage

A support inbox that sorts bank customers' messages into 77 categories and sends the ones it is unsure about to a person. The model is our own fine-tune: the code is written from scratch in PyTorch, starts from OpenAI's GPT-2 weights (124M) and is trained on bank messages. It is shrunk to 94 MB and runs in the visitor's browser, so messages never leave their device.

[![Tests](https://github.com/gursimran0880/ticket-triage/actions/workflows/tests.yml/badge.svg)](https://github.com/gursimran0880/ticket-triage/actions/workflows/tests.yml)

**Live site:** [ticket-triage-app.pages.dev](https://ticket-triage-app.pages.dev). **Model:** [gursimran0805/ticket-triage](https://huggingface.co/gursimran0805/ticket-triage) on Hugging Face.

**New to this?** [The illustrated guide](docs/ticket-triage-guide.pdf) (PDF, 24 pages) explains the whole project in pictures, with no technical knowledge needed.

![The ticket list: a message the model is 53% sure about is open and waiting for a human, among tickets it routed itself](docs/inbox.jpg)

## The problem

Support teams lose time reading each message just to decide who should answer it. A classifier can do that sorting, but it is sometimes wrong, and a wrong route can cost more than a short wait. So this project asks two questions:

1. How many messages can a model route alone while staying about 95% right?
2. Is a fine-tuned GPT-2 worth it over a much simpler model?

## Results

Measured once, on the 3,080 Banking77 test messages, after both models and their cut-offs were fixed.

| | Baseline (TF-IDF + logistic regression) | Fine-tuned model, 4-bit, as the site runs it |
|---|---|---|
| Accuracy | 90.4% | **93.0%** |
| Macro F1 | 90.4% | **93.0%** |
| Sent to a human | 9.4% | **5.5%** |
| Accuracy on messages handled alone | 95.3% | **95.6%** |

- The fine-tuned model's lead is 2.6 points, with a 95% range of 1.7 to 3.5. It was right on 144 messages the baseline got wrong, and the reverse happened on 64.
- Its main gain is fewer messages for people to read. On the messages each model handles alone, the two are about equally accurate.
- 6 test messages also appear in the published training file. Without them, both accuracies stay the same to one decimal place.
- Shrinking cost nothing measurable: the 496 MB version scored 92.9% on the same test.

Every number comes from a file in [`results/`](results), and the site's results page reads the same files.

## How it works

```mermaid
flowchart TB
  subgraph training [Training, on one laptop]
    data[Banking77 training file] --> split[Train 80%, tune 10%, cut-off 10%]
    weights[Published GPT-2 weights] --> gpt[Our GPT-2 in PyTorch]
    split --> gpt
    split --> base[TF-IDF baseline]
    gpt --> shrink[ONNX export and 4-bit weights]
    shrink --> cut[Choose the confidence cut-off]
    base --> cut
    cut --> test[Final test, run once]
  end
  shrink -->|94 MB file| worker
  subgraph browser [The visitor's browser]
    message[Message] --> worker[Web worker: tokenizer and ONNX Runtime]
    worker --> decide{Confidence at least 60%?}
    decide -->|yes| routed[Routed to a category]
    decide -->|no| human[Needs a human]
  end
```

| Part | Where |
|---|---|
| GPT-2 and the classification head | [`triage/model.py`](triage/model.py) |
| Fine-tuning | [`triage/train.py`](triage/train.py) |
| Splits, metrics, cut-off | [`triage/data.py`](triage/data.py), [`triage/metrics.py`](triage/metrics.py) |
| ONNX export and shrinking | [`triage/export.py`](triage/export.py) |
| Model in the browser | [`web/src/model.worker.ts`](web/src/model.worker.ts), [`web/src/tokenizer.ts`](web/src/tokenizer.ts) |
| Inbox and results page | [`web/src/main.ts`](web/src/main.ts), [`web/src/results.ts`](web/src/results.ts) |

[INTERVIEW.md](INTERVIEW.md) explains the design choices and the hardest problems. [docs/publishing.md](docs/publishing.md) covers hosting. The illustrated guide is made from [`docs/guide/`](docs/guide): after `npm ci` in `web`, run `node docs/guide/build.mjs`.

## Setup

**Run the site.** You only need Node 22. The browser downloads the published model.

```
cd web
npm ci
npm run dev                       # http://localhost:3001
```

**Rebuild the model.** You also need Python 3.14 and an NVIDIA GPU with 4 GB of memory. Fine-tuning took about 6 minutes on a laptop RTX 3050 Ti.

```
python -m venv .venv
.venv\Scripts\activate            # macOS and Linux: source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
```

```
python scripts/download.py        # dataset and GPT-2 weights, 550 MB, checksums verified
python scripts/compare_reference.py
python -m triage.data
python -m triage.baseline
python -m triage.train --name regularised_fast --lr 2e-4 --dropout 0.2 --smoothing 0.1
python scripts/compare_shrinking.py regularised_fast
python scripts/set_cutoff.py
python scripts/package_model.py --run regularised_fast --bits 4
```

The last step also points the site at your own model. These steps replace the measurement files in `results/` with yours. Expect small differences from the numbers above, because GPU training is not exactly repeatable. `scripts/final_test.py` refuses to run while `results/final_test.json` exists, so the published test result cannot be overwritten by accident.

**Tests**

```
python -m pytest
cd web
npm test
```

The tests need no GPU, dataset or weights. GitHub Actions runs them on every push, and the site updates only if they all pass.

## Known limits

- **Banking and English only.** Every message gets one of the 77 categories, even if none fits.
- **Off-topic messages can slip through.** Of 40 written for this check, the fine-tuned model wrongly routed 2 and the baseline 3; the rest went to a human. Forty is too few for a precise rate.
- **Similar categories get mixed up.** The hardest is "Declined transfer", where it recognised 73% of the messages.
- **The lead depends on the target.** When the cut-off was chosen, aiming for 99% instead of 95% would have sent 29.1% of messages to a human with the fine-tuned model and 26.6% with the baseline.
- **One dataset, one training seed.** The range around the lead covers the choice of test messages, not the luck of a training run.
- **It is heavy.** The first visit downloads 94 MB, and an earlier test build used about 600 MB of memory. The baseline file is 22 MB.
- **Long messages are cut** at 128 tokens, roughly 90 words.
- **Tested in Chrome and Edge on one Windows laptop.** Firefox, Safari and real phones are untested.

Not included: generated replies, user accounts and other languages.

## Licence

The code is under the [MIT licence](LICENSE). The dataset, weights and fonts keep their own licences, listed below.

## Credits

- **Data:** [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, CC BY 4.0. Introduced in Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020).
- **Weights:** [GPT-2](https://huggingface.co/openai-community/gpt2) by OpenAI, MIT. The site includes its tokenizer files.
- **Guide:** [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) by Sebastian Raschka, code under Apache 2.0. Chapters 2 to 6 were the learning path; the code here is our own.
- **Fonts:** [Newsreader](https://fonts.google.com/specimen/Newsreader), [Inter](https://fonts.google.com/specimen/Inter), [DM Mono](https://fonts.google.com/specimen/DM+Mono) and [Reenie Beanie](https://fonts.google.com/specimen/Reenie+Beanie), SIL Open Font License 1.1.
- **Libraries:** PyTorch, ONNX Runtime, scikit-learn, Hugging Face Tokenizers and Transformers, Vite and Vitest.
