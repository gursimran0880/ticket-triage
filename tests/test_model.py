"""Model tests on a tiny random network, so they need no download."""

import pytest
import torch

from triage.model import GPT, GPTConfig, TicketClassifier, load_gpt2_weights
from triage.tokenizer import pad

TINY = GPTConfig(vocab_size=97, context_length=16, width=24, heads=3, layers=2, dropout=0.0)


@pytest.fixture
def gpt():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_matches_reference_implementation(gpt):
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(vocab_size=97, n_positions=16, n_embd=24, n_head=3, n_layer=2)
    config._attn_implementation = "eager"
    ref = transformers.GPT2LMHeadModel(config).eval()
    load_gpt2_weights(gpt, ref.transformer.state_dict())
    ids = torch.randint(0, 97, (3, 16))
    with torch.no_grad():
        torch.testing.assert_close(gpt(ids), ref(ids).logits, atol=1e-5, rtol=1e-5)


def test_later_tokens_do_not_change_earlier_outputs(gpt):
    a = torch.randint(0, 97, (1, 10))
    b = a.clone()
    b[0, 6:] = (b[0, 6:] + 1) % 97
    with torch.no_grad():
        x, y = gpt(a), gpt(b)
    torch.testing.assert_close(x[:, :6], y[:, :6])
    assert not torch.allclose(x[:, 6:], y[:, 6:])


def test_padding_does_not_change_a_classification(gpt):
    model = TicketClassifier(gpt, 5).eval()
    messages = [[3, 1, 4], [1, 5, 9, 2, 6, 5, 3], [8]]
    ids, last = pad(messages)
    ids = ids % 97  # the pad id is outside the tiny vocabulary
    with torch.no_grad():
        together = model(torch.from_numpy(ids), torch.from_numpy(last))
        alone = torch.cat([model(torch.tensor([m]), torch.tensor([len(m) - 1])) for m in messages])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-5)


def test_every_weight_receives_a_gradient(gpt):
    model = TicketClassifier(gpt, 5)
    model(torch.randint(0, 97, (2, 16)), torch.tensor([15, 15])).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_parameter_count_is_gpt2_small():
    with torch.device("meta"):
        model = GPT(GPTConfig())
    assert sum(p.numel() for p in model.parameters()) == 124_439_808


def test_missing_weight_is_an_error(gpt):
    with pytest.raises(KeyError):
        load_gpt2_weights(gpt, {})
