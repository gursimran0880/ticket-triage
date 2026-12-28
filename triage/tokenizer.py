"""GPT-2 byte-pair tokenizer, loaded from the published tokenizer file."""

import numpy as np

from .paths import GPT2_DIR

MAX_TOKENS = 128
PAD = 50256  # end-of-text; the classifier never reads it, see TicketClassifier


def load_tokenizer(path=GPT2_DIR / "tokenizer.json"):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encode(tokenizer, texts, max_tokens=MAX_TOKENS):
    return [e.ids[:max_tokens] or [PAD] for e in tokenizer.encode_batch(list(texts))]


def pad(sequences):
    """Right-pad to the longest sequence; also return each last real position."""
    ids = np.full((len(sequences), max(map(len, sequences))), PAD, dtype=np.int64)
    for row, seq in zip(ids, sequences):
        row[: len(seq)] = seq
    return ids, np.array([len(s) - 1 for s in sequences], dtype=np.int64)
