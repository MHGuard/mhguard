"""MINILM512_SOURCE_HISTORY_CACHE_V1 -- frozen MiniLM encoder + content-bound cache.

Contract (P5/7 §2.1, user decision 2026-09-09): sentence-transformers
``all-MiniLM-L6-v2`` at the pinned revision, ``max_seq_length = 512`` (510
content WordPieces + [CLS]/[SEP]), right truncation by the frozen tokenizer,
``embedding_raw`` = attention-mask mean pooling **before** the checkpoint's
Normalize module, ``embedding_unit`` = L2 of that raw vector. Canonical text is
never sliced; original / encoded / omitted content-token counts are recorded
per text. The cache is keyed by the full encoder specification plus the
immutable UTF-8 content digest; a lookup must present the text again and is
refused when the digest disagrees (fail closed).

Offline only: ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE`` are forced in this
process; no download is attempted. Weights are read from the local HF cache.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CACHE_POLICY_ID = "MINILM512_SOURCE_HISTORY_CACHE_V1"
CACHE_SCHEMA = "mhguard-minilm512-source-cache-v1"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EncoderSpec:
    encoder_family: str = "sentence-transformers"
    model_id: str = MODEL_ID
    revision: str = PINNED_REVISION
    max_seq_length: int = 512
    special_tokens: int = 2
    truncation_side: str = "right"
    pooling: str = "attention_mask_mean_before_Normalize"
    unit_projection: str = "l2_of_raw"
    dim: int = 384
    cache_policy_id: str = CACHE_POLICY_ID

    @property
    def content_capacity(self) -> int:
        return self.max_seq_length - self.special_tokens

    def spec_hash(self) -> str:
        return sha256_text(json.dumps(dataclasses.asdict(self), sort_keys=True))


@dataclass(frozen=True)
class EncodeResult:
    raw: np.ndarray                    # [n, D] float32, pre-Normalize mean pooling
    unit: np.ndarray                   # [n, D] float32, L2 of raw
    tokens_original: Tuple[int, ...]   # content WordPieces without truncation
    tokens_encoded: Tuple[int, ...]    # content WordPieces actually seen by the model
    tokens_omitted: Tuple[int, ...]


class Encoder(Protocol):
    spec: EncoderSpec

    def encode(self, texts: Sequence[str]) -> EncodeResult: ...


class MiniLM512Encoder:
    """Lazy, offline, deterministic (eval mode, no dropout, no gradient)."""

    def __init__(self, spec: EncoderSpec = EncoderSpec(), device: str = "cpu", batch_size: int = 32):
        self.spec = spec
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self.environment: Dict[str, str] = {}

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        import sentence_transformers
        import transformers
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(self.spec.model_id, revision=self.spec.revision, device=self.device)
        names = [type(x).__name__ for x in m]
        if names != ["Transformer", "Pooling", "Normalize"]:
            raise RuntimeError(f"unexpected checkpoint modules {names}")
        if m.get_sentence_embedding_dimension() != self.spec.dim:
            raise RuntimeError("embedding dimension differs from the spec")
        if m[0].auto_model.config.max_position_embeddings < self.spec.max_seq_length:
            raise RuntimeError("position range below the requested max_seq_length")
        pool_cfg = m[1].get_config_dict()
        is_mean = (pool_cfg.get("pooling_mode") == "mean") or (
            bool(pool_cfg.get("pooling_mode_mean_tokens")) and not pool_cfg.get("pooling_mode_cls_token")
            and not pool_cfg.get("pooling_mode_max_tokens"))
        if not is_mean:
            raise RuntimeError(f"pooling module is not plain mean pooling: {pool_cfg}")
        m.max_seq_length = self.spec.max_seq_length
        if m.tokenizer.truncation_side != self.spec.truncation_side:
            raise RuntimeError("tokenizer truncation side differs from the spec")
        m.eval()
        self._model = m
        self.environment = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                            "transformers": transformers.__version__, "python": platform.python_version(),
                            "device": self.device}
        return m

    def _features(self, m, chunk: List[str]):
        pre = getattr(m, "preprocess", None)
        feats = pre(chunk) if callable(pre) else m.tokenize(chunk)
        return {k: (v.to(m.device) if hasattr(v, "to") else v) for k, v in feats.items()}

    def encode(self, texts: Sequence[str]) -> EncodeResult:
        import torch
        m = self._load()
        texts = list(texts)
        if any((not isinstance(t, str)) or t == "" for t in texts):
            raise ValueError("every source text must be a non-empty str")
        raw_parts, orig, enc = [], [], []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            chunk = [texts[i] for i in idx]
            full = m.tokenizer(chunk, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            feats = self._features(m, chunk)
            with torch.no_grad():
                pooled = m[1](m[0](feats))["sentence_embedding"]
            seen = (feats["attention_mask"].sum(dim=1) - self.spec.special_tokens).tolist()
            for j, i in enumerate(idx):
                orig.append((i, len(full[j])))
                enc.append((i, int(seen[j])))
            raw_parts.append((idx, pooled.detach().float().cpu().numpy()))
        raw = np.zeros((len(texts), self.spec.dim), dtype=np.float32)
        for idx, arr in raw_parts:
            raw[idx] = arr
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        if not np.all(np.isfinite(raw)) or np.any(norms == 0):
            raise RuntimeError("non-finite or zero embedding")
        unit = (raw / norms).astype(np.float32)
        o = [0] * len(texts)
        e = [0] * len(texts)
        for i, n in orig:
            o[i] = n
        for i, n in enc:
            e[i] = n
        for i in range(len(texts)):
            if e[i] != min(o[i], self.spec.content_capacity):
                raise RuntimeError(f"token accounting disagrees for text {i}: original {o[i]} encoded {e[i]}")
        return EncodeResult(raw, unit, tuple(o), tuple(e), tuple(oi - ei for oi, ei in zip(o, e)))


class CacheMismatchError(ValueError):
    """Stored spec/content and the presented spec/text disagree. Never repaired."""


class SourceEmbeddingCache:
    """Append-only content cache: ``index.json`` + ``raw.npy`` + ``unit.npy``."""

    def __init__(self, cache_dir: os.PathLike | str, spec: EncoderSpec = EncoderSpec()):
        self.dir = Path(cache_dir)
        self.spec = spec
        self.rows: Dict[str, int] = {}
        self.accounting: List[dict] = []
        self.raw = np.zeros((0, spec.dim), dtype=np.float32)
        self.unit = np.zeros((0, spec.dim), dtype=np.float32)
        self.environment: Dict[str, str] = {}
        if (self.dir / "index.json").is_file():
            self._load()

    # -- persistence ---------------------------------------------------------------
    def _load(self) -> None:
        idx = json.loads((self.dir / "index.json").read_text(encoding="utf-8"))
        if idx.get("schema") != CACHE_SCHEMA or idx.get("spec_hash") != self.spec.spec_hash():
            raise CacheMismatchError("cache on disk was built for a different encoder specification")
        self.accounting = list(idx["rows"])
        self.rows = {r["sha"]: i for i, r in enumerate(self.accounting)}
        self.environment = dict(idx.get("encoder_environment") or {})
        self.raw = np.load(self.dir / "raw.npy")
        self.unit = np.load(self.dir / "unit.npy")
        if self.raw.shape != (len(self.accounting), self.spec.dim) or self.unit.shape != self.raw.shape:
            raise CacheMismatchError("cache arrays do not match the index")

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema": CACHE_SCHEMA, "spec": dataclasses.asdict(self.spec), "spec_hash": self.spec.spec_hash(),
                   "rows": self.accounting, "encoder_environment": self.environment, "n": len(self.accounting)}
        for name, arr in (("raw.npy", self.raw), ("unit.npy", self.unit)):
            tmp = self.dir / (name + ".tmp")
            np.save(tmp, arr)
            os.replace(str(tmp) + (".npy" if not str(tmp).endswith(".npy") else ""), self.dir / name)
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(json.dumps(payload, sort_keys=True, indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / "index.json")

    # -- content binding ---------------------------------------------------------------
    def missing(self, texts_by_sha: Mapping[str, str]) -> List[str]:
        return sorted(s for s in texts_by_sha if s not in self.rows)

    def extend(self, texts_by_sha: Mapping[str, str], encoder: Encoder) -> int:
        if encoder.spec != self.spec:
            raise CacheMismatchError("encoder spec differs from the cache spec")
        todo = self.missing(texts_by_sha)
        if not todo:
            return 0
        texts = []
        for s in todo:
            t = texts_by_sha[s]
            if sha256_text(t) != s:
                raise CacheMismatchError(f"presented text does not hash to {s[:12]}")
            texts.append(t)
        res = encoder.encode(texts)
        base = len(self.accounting)
        for k, s in enumerate(todo):
            self.rows[s] = base + k
            self.accounting.append({"sha": s, "tokens_original": res.tokens_original[k],
                                    "tokens_encoded": res.tokens_encoded[k], "tokens_omitted": res.tokens_omitted[k],
                                    "chars": len(texts[k])})
        self.raw = np.concatenate([self.raw, res.raw], axis=0)
        self.unit = np.concatenate([self.unit, res.unit], axis=0)
        self.environment = dict(getattr(encoder, "environment", {}) or self.environment)
        return len(todo)

    def get(self, sha: str, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Both the digest and the text must be presented; they must agree."""
        if sha256_text(text) != sha:
            raise CacheMismatchError("presented text does not match its declared digest")
        i = self.rows.get(sha)
        if i is None:
            raise KeyError(sha)
        if self.accounting[i]["sha"] != sha or self.accounting[i]["chars"] != len(text):
            raise CacheMismatchError("stored row disagrees with the presented content")
        return self.raw[i], self.unit[i]

    def tokens(self, sha: str) -> dict:
        return dict(self.accounting[self.rows[sha]])

    def __len__(self) -> int:
        return len(self.accounting)
