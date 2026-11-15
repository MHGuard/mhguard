"""Frozen fake-encoder embedding cache.

No real SentenceBERT model, no torch, no network, no gradient concept: the
fake encoder is a PURE function of ``(spec_hash, text)`` computed from
iterated sha256 blocks, so vectors are exactly reproducible across processes
and across encoder instances sharing the same spec.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from ._phase2_serialize_bridge import canonical_json
from .io_atomic import write_json_atomic, write_jsonl_atomic

ENCODER_CACHE_SCHEMA_VERSION = "mhguard-embedding-cache-v1"


class CacheMismatchError(ValueError):
    """A cached vector no longer matches a fresh recomputation. Fail closed."""


@dataclass(frozen=True)
class FrozenEncoderSpec:
    model_id: str
    immutable_revision: str
    tokenizer: str
    pooling: str
    max_length: int
    normalization: str
    output_dimension: int
    weights_or_artifact_hash: str

    def spec_hash(self) -> str:
        body = {
            "model_id": self.model_id,
            "immutable_revision": self.immutable_revision,
            "tokenizer": self.tokenizer,
            "pooling": self.pooling,
            "max_length": self.max_length,
            "normalization": self.normalization,
            "output_dimension": self.output_dimension,
            "weights_or_artifact_hash": self.weights_or_artifact_hash,
        }
        return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


class DeterministicFakeEncoder:
    """A pure sha256-derived stand-in for a frozen SentenceBERT encoder.

    NOT a real embedding model. ``model_id`` must be namespaced under
    ``"mock/"`` so it can never be confused for a real, downloadable model id
    -- constructing this class is refused otherwise.
    """

    def __init__(self, spec: FrozenEncoderSpec):
        if not spec.model_id.startswith("mock/"):
            raise ValueError(
                f"DeterministicFakeEncoder refuses a non-mock model_id "
                f"{spec.model_id!r}; only 'mock/...' ids are a legitimate "
                "fake encoder")
        self.spec = spec
        self.call_count = 0

    def encode(self, text: str) -> List[float]:
        self.call_count += 1
        dim = self.spec.output_dimension
        spec_hash = self.spec.spec_hash()
        out: List[float] = []
        block_index = 0
        while len(out) < dim:
            payload = f"{spec_hash}|{text}|{block_index}".encode("utf-8")
            digest = hashlib.sha256(payload).digest()
            for i in range(0, len(digest), 4):
                if len(out) >= dim:
                    break
                as_int = int.from_bytes(digest[i:i + 4], "big")
                out.append((as_int / 0xFFFFFFFF) * 2.0 - 1.0)  # -> [-1, 1]
            block_index += 1
        if self.spec.normalization == "l2":
            norm = math.sqrt(sum(v * v for v in out)) or 1.0
            out = [v / norm for v in out]
        return out


class EmbeddingCache:
    """Keyed by ``(source_utterance_id, encoder spec_hash)``.

    ``encode_sources`` calls the encoder exactly once per unique
    ``source_utterance_id`` (never once per delivery event, since a
    ``source_table`` already has exactly one row per source utterance).
    """

    def __init__(self) -> None:
        self._vectors: Dict[Tuple[str, str], List[float]] = {}
        self._texts: Dict[Tuple[str, str], str] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def encode_sources(self, source_table: Mapping[str, dict],
                       encoder: DeterministicFakeEncoder) -> None:
        spec_hash = encoder.spec.spec_hash()
        for source_utterance_id, row in source_table.items():
            key = (source_utterance_id, spec_hash)
            if key in self._vectors:
                continue
            text = row["detector_visible_utterance_text"]
            self._vectors[key] = encoder.encode(text)
            self._texts[key] = text

    def get(self, source_utterance_id: str, spec_hash: str) -> List[float]:
        return list(self._vectors[(source_utterance_id, spec_hash)])

    def tamper(self, source_utterance_id: str, spec_hash: str,
              vector: List[float]) -> None:
        """Test-only hook: overwrite a cached vector to prove the integrity
        check fails closed. Never called by production code."""
        self._vectors[(source_utterance_id, spec_hash)] = list(vector)

    def verify_integrity(self, encoder: DeterministicFakeEncoder) -> None:
        """Recompute every cached vector for ``encoder``'s spec and compare.

        Raises ``CacheMismatchError`` (fail closed) on the first mismatch --
        whether from tampering or from any other drift between the cached
        value and a fresh recomputation.
        """
        spec_hash = encoder.spec.spec_hash()
        for (source_utterance_id, cached_spec_hash), vector in self._vectors.items():
            if cached_spec_hash != spec_hash:
                continue
            text = self._texts[(source_utterance_id, cached_spec_hash)]
            recomputed = encoder.encode(text)
            if recomputed != vector:
                raise CacheMismatchError(
                    f"cached vector for source_utterance_id "
                    f"{source_utterance_id!r} does not match a fresh "
                    "recomputation: cache is stale or tampered")

    def to_records(self, spec_hash: str) -> List[dict]:
        rows = [
            {"source_utterance_id": source_utterance_id, "spec_hash": sh,
             "vector": vector}
            for (source_utterance_id, sh), vector in self._vectors.items()
            if sh == spec_hash
        ]
        rows.sort(key=lambda r: r["source_utterance_id"])
        return rows

    def write(self, embeddings_path, index_path, spec_hash: str) -> None:
        rows = self.to_records(spec_hash)
        write_jsonl_atomic(embeddings_path, rows)
        index = {
            "schema_version": ENCODER_CACHE_SCHEMA_VERSION,
            "spec_hash": spec_hash,
            "count": len(rows),
            "source_utterance_ids": sorted(r["source_utterance_id"] for r in rows),
        }
        write_json_atomic(index_path, index)


__all__ = [
    "ENCODER_CACHE_SCHEMA_VERSION", "CacheMismatchError", "FrozenEncoderSpec",
    "DeterministicFakeEncoder", "EmbeddingCache",
]
