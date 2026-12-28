"""Risk check: can the untuned 124M model run in a browser?

The 77-way head is filled with the embeddings of 77 common words, so the scores
are GPT-2's own next-word preferences among them, and a sensible answer shows
that the weights survived export and shrinking.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.export import export_onnx, run, session, shrink, shrink_standard  # noqa: E402
from triage.model import TicketClassifier, pretrained_gpt2  # noqa: E402
from triage.paths import ARTIFACTS, GPT2_DIR, ROOT  # noqa: E402
from triage.tokenizer import encode, load_tokenizer, pad  # noqa: E402

WORDS = (
    "Paris London Rome Berlin Madrid Tokyo Moscow water milk blue green red black white money "
    "bank card time day night home school dog cat fish bird car train plane boat sun moon star "
    "rain snow fire wind tree food bread music book phone door king queen man woman child doctor "
    "teacher one two three four five six seven eight nine ten first last good bad hot cold big "
    "small fast slow old new yes no left right"
).split()
PROMPTS = [
    "The capital of France is",
    "The capital of Japan is",
    "One, two, three, four, five, six,",
    "Roses are red, violets are",
    "I lost my debit card and need help from my",
]


def main():
    tok = load_tokenizer()
    singles = [(w, tok.encode(" " + w).ids) for w in WORDS]
    singles = [(w, ids[0]) for w, ids in singles if len(ids) == 1][:77]
    assert len(singles) == 77, len(singles)
    words, word_ids = zip(*singles)

    gpt = pretrained_gpt2(GPT2_DIR / "model.safetensors", 128, dropout=0.0)
    model = TicketClassifier(gpt, 77).eval()
    with torch.no_grad():
        model.head.weight.copy_(gpt.tokens.weight[list(word_ids)])

    folder = ARTIFACTS / "spike"
    full = folder / "full.onnx"
    if not full.exists():
        export_onnx(model, full)
    recipes = {
        "standard8": lambda out: shrink_standard(full, out),
        "standard8_word_scales": lambda out: shrink_standard(full, out, tables=False),
        "block8": lambda out: shrink(full, out, 8),
        "block4": lambda out: shrink(full, out, 4),
    }
    paths = {name: folder / f"{name}.onnx" for name in recipes}
    with ThreadPoolExecutor(2) as pool:  # two at a time keeps memory use modest
        list(pool.map(lambda name: recipes[name](paths[name]), recipes))

    ids, last = pad(encode(tok, PROMPTS))
    with torch.no_grad():
        reference = model(torch.from_numpy(ids), torch.from_numpy(last)).numpy()
    golden = {"words": words, "ids": encode(tok, PROMPTS), "prompts": PROMPTS, "logits": {}}
    for path in (full, *paths.values()):
        sess = session(path)
        logits = run(sess, ids, last)
        # Softmax ignores a shift shared by all scores, so centre each row first.
        centred = logits - logits.mean(axis=1, keepdims=True)
        truth = reference - reference.mean(axis=1, keepdims=True)
        gap = abs(centred - truth).mean() / truth.std(axis=1).mean()
        picks = [words[i] for i in logits.argmax(1)]
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, average score error {gap:.2%} of spread, {picks}", flush=True)
        # One message at a time, exactly as the browser will send them.
        golden["logits"][path.stem] = [
            run(sess, [seq], [len(seq) - 1])[0].tolist() for seq in golden["ids"]]
    print("pytorch:", [words[i] for i in reference.argmax(1)])

    public = ROOT / "web" / "public" / "model"
    public.mkdir(parents=True, exist_ok=True)
    for path in (paths["block8"], paths["block4"]):
        (public / f"spike-{path.name}").write_bytes(path.read_bytes())
    (public / "spike.json").write_text(json.dumps(golden))


if __name__ == "__main__":
    main()
