---
license: mit
language: en
base_model: openai-community/gpt2
base_model_relation: quantized
datasets:
- PolyAI/banking77
pipeline_tag: text-classification
library_name: onnx
tags:
- onnx
- onnxruntime-web
- intent-classification
---

# Ticket triage: GPT-2 for bank support messages

GPT-2 (124M) fine-tuned to sort English banking messages into the 77 categories of Banking77, then shrunk to a 94 MB ONNX file that runs in a web browser. It was made for a support inbox that sends unsure messages to a person.

- **Try it:** https://gpt2-ticket-triage.pages.dev
- **Code, method and full results:** https://github.com/GITHUB_USER/ticket-triage

## Results

Measured once, on the 3,080 Banking77 test messages, with this exact file.

| | Baseline (TF-IDF + logistic regression) | This model |
|---|---|---|
| Accuracy | 90.4% | **93.0%** |
| Macro F1 | 90.4% | **93.0%** |
| Sent to a human | 9.4% | **5.5%** |
| Accuracy on messages handled alone | 95.3% | **95.6%** |

A message goes to a human when confidence is below 0.6022. That cut-off was chosen beforehand on 1,000 separate messages.

## Files

- `classifier.onnx`: the model. Most weights are 4-bit, with one scale for every 32; the word table is 8-bit, with one scale per word.
- `triage.json`: category names, temperature, cut-off, longest input and the model's SHA-256.

## Use it in Python

```python
import json

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

repo = "HF_USER/ticket-triage-gpt2"
rule = json.load(open(hf_hub_download(repo, "triage.json")))
model = ort.InferenceSession(hf_hub_download(repo, "classifier.onnx"))
tokenizer = Tokenizer.from_pretrained("openai-community/gpt2")

text = "The cash machine swallowed my card"
ids = tokenizer.encode(text).ids[: rule["maxTokens"]]
scores = model.run(["logits"], {"ids": np.array([ids]), "last": np.array([len(ids) - 1])})[0][0]
scores = np.exp((scores - scores.max()) / rule["temperature"])
confidence = scores / scores.sum()

best = confidence.argmax()
print(rule["labels"][best] if confidence[best] >= rule["cutoff"] else "needs a human", confidence[best])
```

Messages should be a single line, like the training data: replace line breaks with spaces.

## Limits

- It knows English banking messages only, and picks one of the 77 categories even when none fits. Of 40 off-topic messages written for this check, 2 were wrongly routed.
- Similar categories get mixed up. The hardest is `declined_transfer`, where it recognised 73% of the messages.
- It has been trained once, with one seed, and tested on one dataset. Do not use it for real customers without testing it on their messages.

## Credits

Base weights: [GPT-2](https://huggingface.co/openai-community/gpt2) by OpenAI, MIT. Training data: [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, CC BY 4.0, from Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020).
