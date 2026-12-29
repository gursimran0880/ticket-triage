import numpy as np
import pytest
import torch

from triage import train
from triage.model import GPT, GPTConfig, TicketClassifier
from triage.tokenizer import PAD, encode, pad

TINY = GPTConfig(vocab_size=50257, context_length=16, width=8, heads=2, layers=3, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TicketClassifier(GPT(TINY), train.CLASSES).eval()


def test_lower_layers_learn_slower_and_every_weight_is_trained_once(model):
    groups = train.parameter_groups(model, lr=1.0, decay=0.05, layer_decay=0.9)
    rate = {id(p): g["lr"] for g in groups for p in g["params"]}
    decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert sum(len(g["params"]) for g in groups) == len(rate) == len(list(model.parameters()))
    order = [model.gpt.tokens.weight, *(b.attn.qkv.weight for b in model.gpt.blocks), model.head.weight]
    assert [round(rate[id(p)], 4) for p in order] == [0.6561, 0.729, 0.81, 0.9, 10.0]
    assert all(decay[id(p)] == 0 for n, p in model.named_parameters() if p.ndim == 1 or "tokens" in n)


def test_batches_use_every_message_once_and_group_similar_lengths():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 90, 1000)
    out = train.batches(rng.permutation(1000), lengths, 32, rng)
    assert sorted(np.concatenate(out).tolist()) == list(range(1000))
    padded = sum(lengths[b].max() * len(b) for b in out)
    assert padded < lengths.sum() * 1.15


def test_saved_weights_give_the_same_predictions(model, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(train, "GPTConfig", lambda context_length: TINY)
    (tmp_path / "runs" / "x").mkdir(parents=True)
    messages = [[5, 6, 7, 8], [9], [10, 11]]
    before = train.predict_logits(model, messages, "cpu", size=2)
    train.save_weights(model, tmp_path / "runs" / "x" / "best.pt")
    after = train.predict_logits(train.load_classifier("x"), messages, "cpu", size=2)
    np.testing.assert_allclose(before, after, atol=5e-3)
    one = train.predict_logits(model, messages[1:2], "cpu")
    np.testing.assert_allclose(before[1:2], one, atol=1e-5)  # rows come back in the order given


def test_messages_are_cut_and_padded_on_the_right():
    class Words:
        def encode_batch(self, texts):
            return [type("E", (), {"ids": [len(w) for w in t.split()]}) for t in texts]

    sequences = encode(Words(), ["a bb ccc dddd", "a", ""], max_tokens=3)
    assert sequences == [[1, 2, 3], [1], [PAD]]
    ids, last = pad(sequences)
    assert ids.tolist() == [[1, 2, 3], [1, PAD, PAD], [PAD, PAD, PAD]] and last.tolist() == [2, 0, 0]
