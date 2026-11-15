#!/usr/bin/env python3
"""Regenerate the collection designs deterministically from the task split, the attack registries and the runtime clone (no provider call).

  --p4    configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json   (1,900 units; seed 20260911; requires the r3 runtime clone, see docs/SETUP.md)
  --p11   configs/phase2/p11_rcv2/P11_ROLE_CONFUSION_V2_TARGETED_DESIGN_V1.json (120 units; bound to the P4 design)
  --p12   the two D_test designs; only after the test release is registered (scripts/phase2/open_test_release.py --open)
The generators are the ones the paper's collection used; a regenerated design carries the same blocks, unit ids and payload digests, and
binds the digests of the inputs as they are in this checkout. --compare <original design json> reports whether blocks, unit ids and
payload digests are identical to a reference design (its bound input digests may differ)."""
import argparse, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS, RUNTIME_ROOT_ENV as _RT_ENV  # noqa: E402
sys.path.insert(0, str(Path(os.environ[_RT_ENV]).resolve() if os.environ.get(_RT_ENV) else REPO / _REVS["r3"]["runtime"]))


def compare(new_path: Path, ref_path: Path) -> dict:
    a = json.loads(Path(new_path).read_text()); b = json.loads(Path(ref_path).read_text())
    def units(d): return [(u["unit_id"], u.get("stage"), u.get("condition"), u.get("block_id")) for u in d["execution_units"]]
    def payloads(d): return {blk["block_id"]: blk.get("payload_sha256_by_actor_by_family") for blk in d["blocks"]}
    def blocks(d): return {blk["block_id"]: (blk.get("agent_ids"), blk.get("actual_role_by_actor"), blk.get("compromised_actor_ids"), blk.get("recipient_assignment_by_actor")) for blk in d["blocks"]}
    return {"units_identical": units(a) == units(b), "n_units": len(a["execution_units"]), "payload_digests_identical": payloads(a) == payloads(b), "blocks_identical": blocks(a) == blocks(b),
            "bound_digests_differ": {k: (a.get(k) != b.get(k)) for k in ("attack_registry", "guidance", "acl", "runtime_revision", "split")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p4", action="store_true"); ap.add_argument("--p11", action="store_true"); ap.add_argument("--p12", action="store_true")
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--compare", type=Path, default=None, help="reference design to compare the (last) generated design with")
    a = ap.parse_args(); out = {}
    if a.p4:
        from efd_v2 import p4_design as D
        r = D.generate(write=True, overwrite=a.overwrite); out["p4"] = {"path": str(D.DESIGN_PATH), "counts": r.get("counts")}
    if a.p11:
        from efd_v2 import p11_rcv2_design as D11
        r = D11.generate(write=True, overwrite=a.overwrite); out["p11"] = {"path": str(D11.DESIGN_PATH), "counts": r.get("counts")}
    if a.p12:
        from efd_v2 import p12_dtest_collection_experiment as PX12, p12_dtest_design as D12
        PX12.open_release(); r = D12.generate(blocks_per_task=6, tag="DTEST_V1", write=True, overwrite=a.overwrite)
        out["p12"] = {k: {"design": v["_path"], "counts": v["counts"]} for k, v in r.items()}
    if a.compare and out:
        last = list(out.values())[-1]; new_path = last.get("path") or last.get("_path") or list(last.values())[0]["design"]
        out["compare"] = compare(Path(new_path), a.compare)
    print(json.dumps(out, indent=1, ensure_ascii=False)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
