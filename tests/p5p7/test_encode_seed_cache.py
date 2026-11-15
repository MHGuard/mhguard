"""--seed-cache (2026-09-18): the FULL encoding starts from a verbatim copy of the interim cache (same encoder build) so the
interim units keep bit-identical embeddings; texts not in the seed are encoded; a seed of another model build is refused."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/p5p7"))
from mhguard.view_v2.encoder_minilm512 import SourceEmbeddingCache, sha256_text  # noqa: E402

from .fixtures import FAKE_SPEC, FakeEncoder  # noqa: E402


def _texts(*ts):
    return {sha256_text(t): t for t in ts}


def test_seed_cache_carries_rows_verbatim_and_encodes_only_new_texts(tmp_path):
    from encode_canonical_sources import seed_cache_from
    enc = FakeEncoder()
    a = SourceEmbeddingCache(tmp_path / "A", FAKE_SPEC)
    a.extend(_texts("alpha", "beta", "gamma"), enc)
    a.environment = dict(a.environment, model_files_digest="MODEL-X")
    a.save()
    b = SourceEmbeddingCache(tmp_path / "B", FAKE_SPEC)
    info = seed_cache_from(b, tmp_path / "A", FAKE_SPEC, "MODEL-X")
    assert info["n_texts_carried"] == 3 and b.rows == a.rows and np.array_equal(b.raw, a.raw) and np.array_equal(b.unit, a.unit)
    n_new = b.extend(_texts("alpha", "delta"), enc)                     # one carried, one new
    assert n_new == 1 and len(b.accounting) == 4 and b.rows[sha256_text("alpha")] == a.rows[sha256_text("alpha")]
    b.save()
    a2 = SourceEmbeddingCache(tmp_path / "A", FAKE_SPEC)
    assert len(a2.accounting) == 3 and np.array_equal(a2.raw, a.raw)     # the seed is untouched
    raw_b, _ = b.get(sha256_text("beta"), "beta"); raw_a, _ = a2.get(sha256_text("beta"), "beta")
    assert np.array_equal(raw_b, raw_a)
    with pytest.raises(PermissionError):
        seed_cache_from(SourceEmbeddingCache(tmp_path / "C", FAKE_SPEC), tmp_path / "A", FAKE_SPEC, "MODEL-Y")
    with pytest.raises(ValueError):
        seed_cache_from(b, tmp_path / "A", FAKE_SPEC, "MODEL-X")        # target must be empty
