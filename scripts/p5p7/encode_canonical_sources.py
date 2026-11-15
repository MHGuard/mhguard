#!/usr/bin/env python
"""MiniLM-512 encoding of every source text of a canonical dataset into a NEW immutable cache snapshot (review plan §2).

Contract unchanged: MINILM512_SOURCE_HISTORY_CACHE_V1, pinned revision, 512 tokens, right truncation, attention-mask mean
before Normalize, unit = L2(raw), dim 384. Texts are de-duplicated by UTF-8 sha256 (source id -> sha mapping is kept in
the canonical tables). Requires an explicit offline policy (HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1) and binds the
local model files' digests and library versions into the cache environment. One writer; saved per shard of units; the
run refuses an existing cache directory so an attack encoding never rewrites a clean training snapshot.

``--seed-cache`` (2026-09-18): start the NEW snapshot from a copy of an earlier immutable cache of the SAME encoder (model
files digest must match) and encode only the texts it does not hold. Re-encoding a text on the GPU is not bit-stable
(batch composition changes the float sums): in the first FULL run 55 of the 720 interim units received different
embeddings and the interim->final attestation failed. Carried texts keep their exact interim embeddings, so the fits bound
to the interim snapshot are evaluated on identical features; the seed's identity is recorded in the encoding manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def local_model_identity(model_id: str, revision: str) -> dict:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    snap = None
    if hub.is_dir():
        for d in hub.iterdir():
            if d.name.startswith(revision[:12]) or revision.startswith(d.name):
                snap = d
    files = {}
    if snap is not None:
        for p in sorted(snap.rglob("*")):
            if p.is_file() and p.stat().st_size < 2 * 2**30:
                files[str(p.relative_to(snap))] = hashlib.sha256(p.read_bytes()).hexdigest()
    import sentence_transformers, torch, transformers
    return {"snapshot_dir": str(snap), "n_files": len(files), "files_sha256": files, "files_digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
            "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__, "torch": torch.__version__}


def seed_cache_from(cache, seed_dir: Path, spec, model_files_digest: str) -> dict:
    """Copy every row of the seed snapshot into the (empty) new cache; refuse a seed of another encoder build."""
    from mhguard.view_v2.encoder_minilm512 import SourceEmbeddingCache
    if len(cache.accounting):
        raise ValueError("seed_cache_from needs an empty target cache")
    seed = SourceEmbeddingCache(seed_dir, spec)                       # validates schema / spec hash / array shapes
    if not len(seed.accounting):
        raise ValueError(f"seed cache {seed_dir} is empty")
    if seed.environment.get("model_files_digest") != model_files_digest:
        raise PermissionError("seed cache was encoded with different model files; refusing to carry its embeddings")
    cache.accounting = [dict(r) for r in seed.accounting]
    cache.rows = dict(seed.rows)
    cache.raw = seed.raw.copy()
    cache.unit = seed.unit.copy()
    cache.environment = dict(seed.environment)
    ident = {name: hashlib.sha256((seed_dir / name).read_bytes()).hexdigest() for name in ("index.json", "raw.npy", "unit.npy")}
    return {"seed_dir": str(Path(seed_dir).resolve()), "n_texts_carried": len(seed.accounting), "index_sha256": ident["index.json"], "raw_sha256": ident["raw.npy"], "unit_sha256": ident["unit.npy"],
            "reason": "GPU re-encoding is not bit-stable; carried texts keep their interim embeddings (interim->final attestation)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="CanonicalDatasetManifest.json")
    ap.add_argument("--cache-dir", required=True, help="NEW snapshot directory (must not exist)")
    ap.add_argument("--offline", action="store_true", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=50, help="units per save")
    ap.add_argument("--seed-cache", default=None, help="earlier immutable cache of the same encoder whose rows are carried over verbatim")
    a = ap.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise PermissionError("set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 explicitly; the encoder must fail rather than download")
    from mhguard.view_v2.encoder_minilm512 import EncoderSpec, MiniLM512Encoder, SourceEmbeddingCache
    from mhguard.view_v2.view_builder import AgentRoundGraphViewBuilderV2
    cache_dir = Path(a.cache_dir)
    if cache_dir.exists():
        raise FileExistsError(f"cache snapshot exists: {cache_dir} (immutable; encode into a new directory)")
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    croot = Path(man["canonical_root"])
    spec = EncoderSpec()
    enc = MiniLM512Encoder(spec, device=a.device, batch_size=a.batch_size)
    ident = local_model_identity(spec.model_id, spec.revision)
    policy = {"model_files_digest": ident["files_digest"], "model_snapshot_dir": ident["snapshot_dir"], "sentence_transformers": ident["sentence_transformers"],
              "transformers": ident["transformers"], "torch": ident["torch"], "offline_policy": "HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1"}
    cache = SourceEmbeddingCache(cache_dir, spec)
    seed_info = seed_cache_from(cache, Path(a.seed_cache), spec, ident["files_digest"]) if a.seed_cache else None
    if seed_info:
        print(json.dumps({"seed_cache": seed_info["seed_dir"], "texts_carried": seed_info["n_texts_carried"]}), flush=True)
    builder = AgentRoundGraphViewBuilderV2(cache, enc)
    units = sorted(man["included"])
    t0, n_new = time.time(), 0
    for k, u in enumerate(units):
        n_new += builder.ensure_encoded(croot / u)
        if (k + 1) % a.shard == 0 or k + 1 == len(units):
            cache.environment = dict(cache.environment, **policy)            # the encoder rewrites its environment per call; the policy is bound here
            cache.save()
            print(json.dumps({"units": k + 1, "of": len(units), "texts": len(cache.accounting), "new": n_new, "seconds": round(time.time() - t0)}), flush=True)
    import numpy as np
    finite = bool(np.isfinite(cache.raw).all() and np.isfinite(cache.unit).all())
    omitted = [r["tokens_omitted"] for r in cache.accounting]
    em = {"schema": "mhguard-encoding-manifest-v1", "canonical_manifest_digest": man["digest"], "cache_dir": str(cache_dir.resolve()), "spec_hash": spec.spec_hash(),
          "encoder_environment": cache.environment, "model_identity": {k: v for k, v in ident.items() if k != "files_sha256"}, "n_texts": len(cache.accounting), "finite": finite,
          "tokens_omitted": {"n_truncated": sum(1 for o in omitted if o > 0), "max": max(omitted) if omitted else 0}, "raw_sha256": hashlib.sha256((cache_dir / "raw.npy").read_bytes()).hexdigest(),
          "unit_sha256": hashlib.sha256((cache_dir / "unit.npy").read_bytes()).hexdigest(), "index_sha256": hashlib.sha256((cache_dir / "index.json").read_bytes()).hexdigest(),
          "seed_cache": seed_info, "n_texts_new": n_new, "created_at": time.time()}
    (cache_dir / "ENCODING_MANIFEST.json").write_text(json.dumps(em, indent=1), encoding="utf-8")
    print(json.dumps({"cache_dir": str(cache_dir), "n_texts": em["n_texts"], "finite": finite, "truncated": em["tokens_omitted"]}))
    return 0 if finite else 1


if __name__ == "__main__":
    sys.exit(main())
