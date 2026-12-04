"""Property: EmbeddingFunc rejects any result holding a non-finite value and
returns every all-finite result unchanged (same object).

Run: .venv/bin/python -m pytest -p no:cacheprovider hunt/r5/probes/prop_nonfinite.py (needs the fix branch checked out under it) -q
"""
import asyncio
import logging

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.offline
logging.getLogger("lightrag").disabled = True
DIM = 4

float_arrays = st.sampled_from([np.float16, np.float32, np.float64]).flatmap(
    lambda dt: hnp.arrays(
        dt,
        st.tuples(st.integers(1, 6), st.just(DIM)),
        elements=hnp.from_dtype(np.dtype(dt), allow_nan=True, allow_infinity=True),
    )
)
int_arrays = hnp.arrays(
    st.sampled_from([np.int8, np.int32, np.uint8, np.bool_]),
    st.tuples(st.integers(1, 6), st.just(DIM)),
)
object_arrays = st.integers(1, 6).flatmap(
    lambda n: st.lists(
        st.lists(st.one_of(st.floats(), st.none()), min_size=DIM, max_size=DIM),
        min_size=n,
        max_size=n,
    )
).map(lambda rows: np.array(rows, dtype=object))


def _call(arr):
    async def embed(texts):
        return arr

    return asyncio.run(EmbeddingFunc(embedding_dim=DIM, func=embed)(["t"] * arr.shape[0]))


@settings(max_examples=3000, deadline=None)
@given(st.one_of(float_arrays, int_arrays, object_arrays))
def test_non_finite_rejected_finite_unchanged(arr):
    as_float = arr.astype(np.float64)
    bad_rows = int((~np.isfinite(as_float)).any(axis=1).sum())
    if bad_rows:
        with pytest.raises(ValueError, match=f"non-finite values in {bad_rows} of {arr.shape[0]}"):
            _call(arr)
    else:
        snapshot = arr.copy()
        out = _call(arr)
        assert out is arr
        np.testing.assert_array_equal(out, snapshot)
