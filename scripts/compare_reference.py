"""Prove our GPT-2 equals Hugging Face's on the published 124M weights.

Compares every layer and the next-token scores, then plants known mistakes and
checks that each one is caught, so a pass means something.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import load_split  # noqa: E402
from triage.model import pretrained_gpt2  # noqa: E402
from triage.paths import GPT2_DIR, RESULTS  # noqa: E402
from triage.tokenizer import load_tokenizer  # noqa: E402

TOLERANCE = 1e-4  # relative to the size of the reference values


@torch.inference_mode()
def our_layers(gpt, ids):
    """Same list the reference returns: embeddings, blocks 1-11, final norm. Then scores."""
    seen = []
    hooks = [gpt.drop.register_forward_hook(lambda m, i, o: seen.append(o))]
    hooks += [b.register_forward_hook(lambda m, i, o: seen.append(o)) for b in gpt.blocks[:-1]]
    hooks += [gpt.norm.register_forward_hook(lambda m, i, o: seen.append(o))]
    logits = gpt(ids)
    for h in hooks:
        h.remove()
    return [*seen, logits]


@torch.inference_mode()
def reference_layers(ref, ids):
    out = ref(ids, output_hidden_states=True)
    return [*out.hidden_states, out.logits]


def relative_gaps(ours, theirs):
    assert len(ours) == len(theirs) == 14
    # Judge every token on its own: GPT-2's first token has huge values that would
    # otherwise drown out an error in the rest of the message.
    return [((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item() for a, b in zip(ours, theirs)]


@torch.inference_mode()
def greedy(model, ids, steps, logits_of):
    for _ in range(steps):
        ids = torch.cat([ids, logits_of(model(ids))[:, -1:].argmax(-1)], dim=1)
    return ids


def main():
    from transformers import GPT2LMHeadModel

    torch.manual_seed(0)
    tok = load_tokenizer()
    ref = GPT2LMHeadModel.from_pretrained(GPT2_DIR, attn_implementation="eager").eval()
    ours = pretrained_gpt2(GPT2_DIR / "model.safetensors", dropout=0.0).eval()
    messages = load_split("train")[0]
    inputs = {
        "one token": "Hello",
        "banking message": messages[0],
        "longest training message": max(messages, key=len),
        "accents, emoji and symbols": "Où est ma carte ?! 💳 £4,50 → 日本語",
    }
    encoded = {k: torch.tensor([tok.encode(v).ids]) for k, v in inputs.items()}
    encoded["full 1,024-token window"] = torch.randint(0, 50257, (1, 1024))
    encoded["batch of 4"] = torch.randint(0, 50257, (4, 32))

    report = {"tolerance": TOLERANCE, "inputs": {}, "planted_mistakes": {}}
    for name, ids in encoded.items():
        a, b = our_layers(ours, ids), reference_layers(ref, ids)
        gaps = relative_gaps(a, b)
        same = (a[-1].argmax(-1) == b[-1].argmax(-1)).float().mean().item()
        report["inputs"][name] = {"tokens": ids.numel(), "worst_token_gap": max(gaps),
                                  "largest_score_gap": (a[-1] - b[-1]).abs().max().item(),
                                  "same_top_token": same}
        print(f"{name:28} tokens {ids.numel():5}  worst token gap {max(gaps):.1e}  top token same {same:.2%}  "
              f"largest score gap {report['inputs'][name]['largest_score_gap']:.1e}")

    start = torch.tensor([tok.encode("My bank card was declined because").ids])
    mine = greedy(ours, start, 20, lambda o: o)
    theirs = greedy(ref, start, 20, lambda o: o.logits)
    report["same_20_token_continuation"] = bool(torch.equal(mine, theirs))
    print("same continuation:", report["same_20_token_continuation"], "|", tok.decode(mine[0].tolist()))

    # Plant one mistake at a time and measure the gap it causes.
    ids = encoded["banking message"]
    truth = reference_layers(ref, ids)

    def exact_gelu():
        for b in ours.blocks:
            b.ff.act.approximate = "none"

    def no_mask():
        for b in ours.blocks:
            b.attn.future.zero_()

    def untransposed_weight():
        w = ours.blocks[0].attn.out.weight
        w.data = w.data.T.contiguous()

    def positions_off_by_one():
        ours.positions.weight.data = ours.positions.weight.data.roll(1, 0)

    for mistake in (exact_gelu, no_mask, untransposed_weight, positions_off_by_one):
        ours = pretrained_gpt2(GPT2_DIR / "model.safetensors", dropout=0.0).eval()
        mistake()
        gap = max(relative_gaps(our_layers(ours, ids), truth))
        report["planted_mistakes"][mistake.__name__] = {"worst_token_gap": gap, "caught": gap > TOLERANCE}
        print(f"planted {mistake.__name__:22} worst token gap {gap:.1e}  caught {gap > TOLERANCE}")

    passed = (all(r["worst_token_gap"] < TOLERANCE and r["same_top_token"] == 1 for r in report["inputs"].values())
              and report["same_20_token_continuation"]
              and all(m["caught"] for m in report["planted_mistakes"].values()))
    report["passed"] = passed
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "reference_match.json").write_text(json.dumps(report, indent=2))
    print("PASSED" if passed else "FAILED")
    raise SystemExit(not passed)


if __name__ == "__main__":
    main()
