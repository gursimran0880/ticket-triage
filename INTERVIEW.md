# Interview notes

## In one minute

Ticket triage sorts bank customers' messages into 77 categories and sends the unsure ones to a person. The model code is written from scratch in PyTorch, loads OpenAI's GPT-2 weights (124M) and was checked against Hugging Face's version. It is then fine-tuned on 7,999 messages, shrunk from 496 MB to 94 MB and run in the browser.

On 3,080 test messages, scored once, it got 93.0% right against 90.4% for TF-IDF with logistic regression. It sent 5.5% of messages to a human against 9.4%, at about the same accuracy on the rest.

## Main design choices

| Choice | Why | Alternatives |
|---|---|---|
| **GPT-2 written from scratch** | The goal was to understand and prove a transformer, not only call one | An encoder such as DistilBERT is a more natural fit for classification and may do as well with a smaller file. Not tested here |
| **Classify from the last real token** | Attention only looks back, so it is the only token that has read the whole message | Averaging all tokens, which mixes in ones that saw little of the message |
| **A strong baseline, tuned on the same data** | Beating a weak baseline proves nothing. Letter groups raised it from 87.1% to 90.0% on the tuning messages | Word features only |
| **Three splits plus the test set** | Weights, settings, cut-off and final score each use different messages | Choosing the cut-off on the tuning messages, which would make it look safer than it is |
| **Cut-off set by a target: 95% right without a human** | It is a goal a support team can understand and change | A fixed confidence such as 0.8, or a cost for each kind of mistake |
| **4-bit weights** | A rule set in advance: use 4-bit if it loses at most 0.5 points. It lost 0.3 | 8-bit was 0.1 points above full precision, but is 136 MB with the same method |
| **Runs in the browser** | Messages stay private and hosting is free | A server is lighter for the visitor, but costs money and receives the messages |
| **WebAssembly, not WebGPU** | Its engine file is 14.2 MiB. The widely compatible WebGPU ones are 27 to 28 MiB, over Cloudflare Pages' 25 MiB limit per file | WebGPU with the engine hosted elsewhere, which may be faster. Not measured |
| **No web framework** | Two pages and one list. Plain TypeScript keeps the page small | React or Svelte, worth it if the inbox grows |

## Hardest problems

**1. Shrinking broke the model without any error.** ONNX Runtime's usual 8-bit recipe got only 2 of 5 simple prompts right on the original GPT-2. My first suspect was the word table, where a single scale covers all 50,257 words. Giving each word its own scale barely helped: the average score error went from 32% to 31%, with 3 of 5 right. What worked was also giving every 32 numbers in the other weights their own scale ([`triage/export.py`](triage/export.py)). That cut the error to 1% and got 5 of 5.

The fine-tuned model later turned out to survive the standard recipe, at 93.5% on the tuning messages. So the custom method was not needed for accuracy at 8 bits. It still matters because it gives the smaller 4-bit file.

**2. Proving the model really is GPT-2.** Text that looks sensible is weak evidence, since small mistakes still produce fluent words. `scripts/compare_reference.py` compares every layer with Hugging Face's. The first version averaged the error over a whole layer, which can hide one bad token, so it now reports the worst token. It also plants four mistakes, such as the wrong GELU and shifted positions, and confirms that each is caught. The worst real gap was about 3.5 parts per million. The smallest planted mistake was about 500 times larger.

**3. Overfitting.** In the first run the training loss fell to 0.003 while tuning accuracy stopped at 91.7%. More dropout and label smoothing raised it to 92.7%, and doubling the learning rate then raised it to 93.2%. Halving the rate gave 91.7%.

**4. Bugs that only using the site revealed.** The category menu moved a ticket on every arrow key, so keyboard users could not browse it. Messages with line breaks were read less well, because the training messages are single lines. Both passed every automated test at the time, and both now have one.

## Ten likely questions

### 1. Why GPT-2 and not BERT, or a large model's API?

Building it was the point: writing attention, loading published weights and proving they match shows more than calling a library. For a product alone I would also try a small encoder, because it reads in both directions and can be smaller. An API would cost money for each message and send customers' text to another company.

### 2. Explain attention using your code.

In `CausalSelfAttention`, each token produces a query, a key and a value. The score between two tokens is the query of one times the key of the other, divided by the square root of the head width so that softmax does not become too sharp. Scores for later tokens are set to minus infinity, so softmax gives them zero weight. The result is a weighted mix of values. Twelve heads do this side by side, each on 64 of the 768 numbers.

### 3. Why is there no padding mask?

Shorter messages in a batch are padded on the right, and the classifier reads the last real token. That token can only look back, so it never sees the padding. `test_padding_does_not_change_a_classification` checks it: a message gets the same scores alone and in a padded batch.

### 4. How did you fine-tune 124 million weights on a 4 GB laptop GPU?

Messages are short, so they are cut at 128 tokens, and messages of similar length go in the same batch to waste less padding. Mixed precision reduces memory further. Lower layers learn more slowly, by a factor of 0.9 per layer, because they hold general language knowledge. The new output layer starts from random numbers, so it learns 10 times faster. Ten epochs took about 6 minutes.

### 5. How did you avoid fooling yourself with the test set?

The normal loader refuses to load it. Exact repeats were removed before splitting, so no message is in two splits. The cut-offs, the model's checksum and the test script were committed before the run, and the script was rehearsed on other messages. It refuses to run twice.

Two details I would volunteer. Six test messages also appear in the published training file, and removing them does not change the accuracies to one decimal place. After the final test, I opened the test messages once more to count line breaks. There were none, and nothing was scored again.

### 6. Is a 2.6-point lead real, and is it worth it?

It is unlikely to be chance in the choice of messages. Resampling the test messages 5,000 times gives a range of 1.7 to 3.5 points. But that covers one dataset and one training seed, so I would repeat the training with several seeds before claiming more.

Whether it is worth it depends on the team. The fine-tuned model sends about 40% fewer messages to people, but it is a 94 MB download against a 22 MB file. If the target were 99% right instead of 95%, the baseline would have sent fewer messages to people on the held-out data. I would start with the baseline if speed and simplicity mattered most.

### 7. How do you turn a score into a decision someone can trust?

First, temperature scaling: one number, 0.78, divides the scores so that confidence matches how often the model is right. It does not change any prediction. It is below 1, so the raw model was underconfident, which label smoothing encourages.

Then `choose_cutoff` finds the lowest confidence at which messages above it are at least 95% right, on 1,000 messages used for nothing else. That gave 0.6022. On the test, 95.6% were right, with a range of 94.9% to 96.4%. So 95% is a target the test supports, not a guarantee.

### 8. How does the 4-bit version work?

Each group of 32 weights is stored as 4-bit whole numbers plus one ordinary scale, so about 5 bits per weight instead of 32. Small groups matter because one extreme weight only spoils its 31 neighbours. The word table uses 8 bits with one scale per word. In all, 496 MB becomes 94 MB. Accuracy on the test was 93.0%, against 92.9% at full size, which is no real difference.

### 9. What happens in the browser, and how do you know messages stay there?

A web worker downloads the model, checks its SHA-256 and saves it for the next visit. It splits the message into tokens with our TypeScript tokenizer and runs the model with ONNX Runtime on up to 4 threads. The page stays responsive because the work is off the main thread. If the threads do not start within 20 seconds, it starts over with one. I added that after seeing one browser stall there forever without an error. On 300 messages the browser chose the same category as Python every time, with a median of 84 ms on my laptop.

For privacy, I switched off every server with the page open, and new messages were still routed. All download calls in the shipped code fetch only the site's own files or the model.

### 10. What would go wrong in production, and what would you do next?

- **Off-topic messages:** the fine-tuned model wrongly routed 2 of 40. I would add a "none of these" class trained on real examples.
- **New products and wording:** accuracy would drift. I would use the corrections people make as new training data, and check a random sample of automatically routed messages.
- **Similar categories:** "Declined transfer" was recognised 73% of the time. I would look at which categories it is confused with, and ask whether the team needs them separate.
- **Older phones:** the model needs about 600 MB of memory. I would test real devices, then try a smaller model.
