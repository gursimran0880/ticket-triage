"""Export and shrinking on a tiny random network."""

import numpy as np
import onnx
import pytest
import torch
from onnx import numpy_helper

from triage.export import export_onnx, run, session, shrink
from triage.model import GPT, GPTConfig, TicketClassifier
from triage.tokenizer import pad

MESSAGES = [[3, 1, 4], [1, 5, 9, 2, 6, 5, 3, 5, 8], [7]]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = TicketClassifier(GPT(GPTConfig(vocab_size=97, context_length=16, width=64, heads=4, layers=2)), 5).eval()
    with torch.no_grad():
        model.gpt.tokens.weight[96] *= 50  # one extreme word, as in the real table
    path = tmp_path_factory.mktemp("onnx") / "full.onnx"
    export_onnx(model, path)
    return model, path


def score_alone(path):
    sess = session(path, threads=1)
    return np.concatenate([run(sess, [m], [len(m) - 1]) for m in MESSAGES])


def test_export_matches_pytorch_for_any_length_and_batch(exported):
    model, path = exported
    ids, last = pad(MESSAGES)
    ids = ids % 97
    with torch.no_grad():
        expected = model(torch.from_numpy(ids), torch.from_numpy(last)).numpy()
    np.testing.assert_allclose(run(session(path, threads=1), ids, last), expected, atol=1e-4)
    np.testing.assert_allclose(score_alone(path), expected, atol=1e-4)


@pytest.mark.parametrize("bits, allowed", [(8, 0.03), (4, 0.4)])
def test_shrunk_model_is_smaller_and_close(exported, bits, allowed):
    _, path = exported
    small = path.with_name(f"{bits}bit.onnx")
    shrink(path, small, bits)
    full = score_alone(path)
    assert np.abs(score_alone(small) - full).max() < allowed * full.std()
    assert small.stat().st_size < path.stat().st_size * 0.6


def test_an_extreme_word_does_not_spoil_the_others(exported):
    model, path = exported
    small = path.with_name("table.onnx")
    shrink(path, small, 8)
    stored = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(small)).graph.initializer}
    restored = stored["token_table_int8"] * stored["token_table_scale"]
    table = model.gpt.tokens.weight.detach().numpy()
    error = np.abs(restored - table).max(axis=1) / np.abs(table).max(axis=1)
    assert error.max() < 1 / 127
