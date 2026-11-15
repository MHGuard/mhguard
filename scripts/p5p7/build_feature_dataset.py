#!/usr/bin/env python
"""FeatureDatasetV1 for a frozen scope: views with production admission (binding receipt from the CanonicalDatasetManifest),
identity-bound unit files, an immutable FeatureDatasetManifest, and the InterimDfitCleanBinding (review plan §2–§3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import seeds as SD  # noqa: E402
from mhguard.view_v2.encoder_minilm512 import EncoderSpec, SourceEmbeddingCache  # noqa: E402
from mhguard.view_v2.view_builder import Admission, AgentRoundGraphViewBuilderV2  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="CanonicalDatasetManifest.json")
    ap.add_argument("--cache-dir", required=True, help="encoded cache snapshot (read-only here)")
    ap.add_argument("--out", required=True, help="feature root: <out>/views/<unit>.pt, <out>/FeatureDatasetManifest.json")
    ap.add_argument("--purpose", choices=["INTERIM_DFIT_CLEAN", "FINAL_COLLECTION"], required=True)
    ap.add_argument("--design", default=str(REPO / "configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json"))
    ap.add_argument("--split", default=str(REPO / "configs/phase2/task_split_successor_v4.json"))
    ap.add_argument("--write-interim-binding", action="store_true")
    a = ap.parse_args(argv)
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    receipt = {u: r["canonical_digest"] for u, r in man["included"].items()}
    cache = SourceEmbeddingCache(Path(a.cache_dir), EncoderSpec())
    adm = Admission(a.purpose, receipt, man["digest"])
    builder = AgentRoundGraphViewBuilderV2(cache, encoder=None, admission=adm)
    out = Path(a.out); views_dir = out / "views"
    units = sorted(man["included"])
    digests = FC.build_feature_cache(Path(man["canonical_root"]), views_dir, builder, units)
    snap = FC.freeze_feature_snapshot(views_dir, units, out / "FeatureDatasetManifest.json", scope=a.purpose,
                                      extra={"canonical_manifest_digest": man["digest"], "encoder_spec_hash": cache.spec.spec_hash(), "encoder_environment": cache.environment,
                                             "admission_receipt_digest": man["digest"]})
    print(json.dumps({"units": len(digests), "snapshot_digest": snap["digest"][:16]}))
    if a.write_interim_binding:
        design = DS.FrozenUnitDesign.load(Path(a.design), Path(a.split))
        scope = design.interim_dfit_clean()
        code = CE.build_registry(sorted((REPO / "src/mhguard/p8j1").glob("*.py")), sorted((REPO / "tests/p5p7").glob("test_p8j1_*.py")))["implementation_digest"]
        b = BD.interim_binding(scope=scope, canonical_manifest=man, feature_snapshot=snap,
                               encoder_identity={"spec_hash": cache.spec.spec_hash(), "environment": cache.environment, "projection_schema": FC.PROJECTION_SCHEMA},
                               code_digest=code, seed_rule=SD.RULE_VERSION, split_sha256=design.split_sha256, out_path=out / "InterimDfitCleanBinding.json")
        print(json.dumps({"binding_digest": b["digest"][:16], "counts": b["counts"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
