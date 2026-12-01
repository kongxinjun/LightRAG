"""Round 3: normalize_entity_name is idempotent (a stored name re-normalizes to itself)."""
import os
import pytest
from hypothesis import HealthCheck, given, settings, example
from hypothesis import strategies as st

import hunt  # noqa: F401
from lightrag.utils import normalize_entity_name

pytestmark = pytest.mark.offline
EX = int(os.environ.get("HUNT_EXAMPLES", "3000"))

atoms = st.sampled_from(list('ab AZ09.-_\'"“”‘’「」《》（）()—–-    \t\n\r 東京大学北京”“《》,，。:：;；!！?？<>/\\|&%$#@*~`') + [" ", "  ", "1", "12", "1.2", "Apple", "苹果"])
names = st.lists(atoms, min_size=1, max_size=25).map("".join)

@settings(max_examples=EX, deadline=None, suppress_health_check=list(HealthCheck))
@given(names)
def test_idempotent(s):
    a = normalize_entity_name(s)
    b = normalize_entity_name(a)
    assert a == b, (s, a, b)
