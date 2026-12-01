"""Hypothesis properties of the fixed-token chunker (round 3).

Covers the tail rebalance added after round 2 on both tokenizer paths:
TiktokenTokenizer (offset fast path) and the generic Tokenizer path.
"""

from __future__ import annotations

import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import hunt  # noqa: F401  (honours HUNT_CODE)
from lightrag.chunker.token_size import _token_windows, chunking_by_token_size
from lightrag.utils import TiktokenTokenizer, Tokenizer

pytestmark = pytest.mark.offline

EXAMPLES = int(os.environ.get("HUNT_EXAMPLES", "400"))

_TIK = TiktokenTokenizer("gpt-4o-mini")


class _GenericWrap:
    """Same token ids as tiktoken, but no decode_with_offsets -> generic path."""

    def __init__(self, enc):
        self._enc = enc

    def encode(self, text):
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids):
        return self._enc.decode(ids)


class _CharTok:
    """One token per character (monotonic, trivially exact)."""

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


_GENERIC = Tokenizer("generic-tiktoken", _GenericWrap(_TIK.tokenizer))
_CHAR = Tokenizer("char", _CharTok())

TOKENIZERS = {"tiktoken": _TIK, "generic": _GENERIC, "char": _CHAR}

_alphabet = st.sampled_from(
    list("abc xyz.,\n\t")
    + ["東", "京", "タ", "ワ", "é", "🚀", "Δ", " the", "  ", "​", "ü", "👩‍💻"]
)
texts = st.lists(_alphabet, min_size=0, max_size=600).map("".join)


def _check_windows(tok, text, windows, size):
    assert windows or not text
    if not text:
        return
    assert windows[0][0] == 0, windows[:2]
    assert windows[-1][1] == len(text), (windows[-2:], len(text))
    for i, (s, e, n) in enumerate(windows):
        assert s < e, (i, windows)
        assert n == len(tok.encode(text[s:e])), (i, n)
        assert n <= size, (i, n, size)
        if i:
            ps, pe, _ = windows[i - 1]
            assert s <= pe, ("gap", i, windows[i - 1], windows[i])
            assert s > ps and e > pe, ("no progress / contained", i, windows)


@pytest.mark.parametrize("tok_name", sorted(TOKENIZERS))
@settings(
    max_examples=EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    text=texts,
    size=st.integers(min_value=4, max_value=80),
    overlap_frac=st.floats(min_value=0, max_value=0.9),
)
def test_windows_cover_and_fit(tok_name, text, size, overlap_frac):
    tok = TOKENIZERS[tok_name]
    overlap = min(size - 1, int(size * overlap_frac))
    try:
        windows = _token_windows(tok, text, size, overlap)
    except Exception as exc:  # a single code point above budget is legal
        if "ChunkTokenLimitExceeded" in type(exc).__name__:
            return
        raise
    _check_windows(tok, text, windows, size)


@pytest.mark.parametrize("tok_name", sorted(TOKENIZERS))
@settings(max_examples=EXAMPLES, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(
    text=texts,
    size=st.integers(min_value=8, max_value=80),
    overlap_frac=st.floats(min_value=0, max_value=0.9),
    delim=st.sampled_from([None, "\n", ".", "\n\n"]),
)
def test_chunks_lose_no_text(tok_name, text, size, overlap_frac, delim):
    tok = TOKENIZERS[tok_name]
    overlap = min(size - 1, int(size * overlap_frac))
    try:
        chunks = chunking_by_token_size(
            tok, text, split_by_character=delim,
            chunk_overlap_token_size=overlap, chunk_token_size=size,
            _emit_source_span=True,
        )
    except Exception as exc:
        if "ChunkTokenLimitExceeded" in type(exc).__name__:
            return
        raise
    # Every non-whitespace character of the input is inside some chunk span.
    covered = [False] * len(text)
    for c in chunks:
        sp = c.get("_source_span")
        if sp is None:
            continue
        s = sp.get("start", sp.get("char_start"))
        e = sp.get("end", sp.get("char_end"))
        if s is None:
            continue
        for i in range(s, e):
            covered[i] = True
        assert text[s:e].strip() == c["content"], (sp, c["content"][:40])
    if chunks and chunks[0].get("_source_span") is not None:
        missing = [
            i for i, ch in enumerate(text)
            if not covered[i] and not ch.isspace() and (delim is None or ch not in delim)
        ]
        assert not missing, (missing[:5], repr(text[missing[0]:missing[0] + 20]))
    orders = [c["chunk_order_index"] for c in chunks]
    assert orders == list(range(len(chunks)))
