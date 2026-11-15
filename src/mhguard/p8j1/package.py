"""Immutable ModelPackage (review C1–C4).

One schema constant ``REQUIRED_FILES`` (17 files) plus ``package_manifest.sha256`` drives both the writer and the verifier;
records/docs cite this constant. The writer refuses a package whose weights, semantic references, calibration banks and
fitted scorer states do not cover exactly the same five replicates, binds every per-replicate artifact to the digest of
that replicate's weights, preserves integer dtypes, and the verifier compares the manifest entry set exactly (no missing,
extra, duplicate, traversal or symlink entries). ``load_package`` rebuilds the deployment scorer from the saved scorer
state and ``deployment_decisions`` scores views in a fresh process for the round-trip test.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .scorers import NormalScorer

REQUIRED_FILES = ("model_config.json", "weights.pt", "encoder_spec.json", "source_projection_contract.json", "role_vocabulary.json",
                  "semantic_reference.npz", "semantic_reference_manifest.json", "flow_reference.npz", "flow_reference_manifest.json",
                  "calibration_scores.npz", "calibration_manifest.json", "scorer_state.npz", "scorer_state_manifest.json",
                  "scoring_policy.json", "experiment.lock.yaml", "fit_provenance.json", "metrics_dev.json")
MANIFEST = "package_manifest.sha256"
ROLE_INDEX_ORDER = ("INSERT", "FETCH", "LOCK", "REDUNDANT_INDEX", "VACUUM")
REPLICATES = (0, 1, 2, 3, 4)
INT_ARRAYS = ("role_index", "task_id", "checkpoint")


class PackageError(ValueError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha_state_dict(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def _typed(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind in "iu":
        return a.astype(np.int64)
    if a.dtype.kind == "b":
        return a.astype(np.bool_)
    return a.astype(np.float32)


def _savez(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{k: _typed(v) for k, v in arrays.items()})
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def export_scorer(s: NormalScorer) -> Dict[str, Any]:
    """Fitted scorer state -> (arrays, manifest) with exact dtype/shape; scalars stay in the manifest."""
    arrays, meta = {}, {"scorer_id": s.scorer_id, "role_support_min": s.role_support_min, "dim": s.dim, "roles": {}, "shared": {}}
    for role, st in s.state.items():
        meta["roles"][role] = {}
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                arrays[f"{role}__{k}"] = v
            else:
                meta["roles"][role][k] = v
    for k, v in s.shared.items():
        if isinstance(v, np.ndarray):
            arrays[f"__shared__{k}"] = v
        else:
            meta["shared"][k] = v
    return {"arrays": arrays, "manifest": meta}


def import_scorer(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> NormalScorer:
    s = NormalScorer(meta["scorer_id"], role_support_min=int(meta["role_support_min"]))
    s.dim = int(meta["dim"])
    s.state = {}
    for role, scal in meta["roles"].items():
        st = dict(scal)
        for k, v in arrays.items():
            if k.startswith(f"{role}__"):
                st[k[len(role) + 2:]] = np.asarray(v, dtype=np.float64)
        s.state[role] = st
    s.shared = dict(meta["shared"])
    for k, v in arrays.items():
        if k.startswith("__shared__"):
            s.shared[k[len("__shared__"):]] = np.asarray(v, dtype=np.float64)
    return s


def write_package(out: Path, *, model_config: Dict, weights_by_replicate: Mapping[int, Dict[str, torch.Tensor]], encoder_spec: Dict,
                  projection_contract: Dict, p5_role_vocabulary: Sequence[str], semantic_reference_by_replicate: Mapping[int, Dict[str, Any]],
                  flow_reference: Optional[Dict[str, Any]], calibration_by_replicate: Mapping[int, Dict[str, Any]],
                  scorer_by_replicate: Mapping[int, NormalScorer], scoring_policy: Dict, lock_text: str, fit_provenance: Dict, metrics_dev: Dict) -> Dict[str, str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    sets = {"weights": sorted(weights_by_replicate), "semantic_reference": sorted(semantic_reference_by_replicate), "calibration": sorted(calibration_by_replicate),
            "scorer_state": sorted(scorer_by_replicate)}
    for name, reps in sets.items():
        if reps != list(REPLICATES):
            raise PackageError(f"{name}: five matched replicates {list(REPLICATES)} are required, got {reps}; never best-seed only")
    mapping = {}
    for r in p5_role_vocabulary:
        if r not in ROLE_INDEX_ORDER or r in mapping:
            raise PackageError(f"unknown or duplicate role spelling {r!r}")
        mapping[r] = ROLE_INDEX_ORDER.index(r)
    if sorted(mapping) != sorted(ROLE_INDEX_ORDER):
        raise PackageError("the P5 role vocabulary must cover the package role order exactly")
    w_rep = {k: _sha_state_dict(v) for k, v in weights_by_replicate.items()}
    tmp = out / "weights.pt.tmp"
    with open(tmp, "wb") as f:
        torch.save({f"replicate_{k}": v for k, v in weights_by_replicate.items()}, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out / "weights.pt")
    w_digest = _sha(out / "weights.pt")
    _write_json(out / "model_config.json", dict(model_config, deployment_replicate=0, replicates=list(REPLICATES), weights_sha256_by_replicate={str(k): v for k, v in w_rep.items()}))
    _write_json(out / "encoder_spec.json", encoder_spec)
    _write_json(out / "source_projection_contract.json", projection_contract)
    _write_json(out / "role_vocabulary.json", {"package_role_index_order": list(ROLE_INDEX_ORDER), "p5_vocabulary": list(p5_role_vocabulary), "p5_to_package_index": mapping})
    _savez(out / "semantic_reference.npz", {f"z_replicate_{k}": np.asarray(v["z"], dtype=np.float32) for k, v in semantic_reference_by_replicate.items()})
    ref_rows = {str(k): v["rows"] for k, v in semantic_reference_by_replicate.items()}
    _write_json(out / "semantic_reference_manifest.json", {"bound_weights_sha256": w_digest, "bound_weights_sha256_by_replicate": {str(k): w_rep[k] for k in REPLICATES},
                                                          "rows_by_replicate": ref_rows, "n_by_replicate": {str(k): (len(v) if isinstance(v, list) else v) for k, v in ref_rows.items()}})
    if flow_reference is None:
        _savez(out / "flow_reference.npz", {"disabled": np.zeros(0, dtype=np.float32)})
        _write_json(out / "flow_reference_manifest.json", {"status": "TYPED_DISABLED_COMPONENT_SEM_SELECTED", "bound_weights_sha256": w_digest})
    else:
        _savez(out / "flow_reference.npz", flow_reference.get("arrays", {}))
        _write_json(out / "flow_reference_manifest.json", dict(flow_reference.get("manifest", {}), bound_weights_sha256=w_digest, status="ENABLED"))
    cal_arrays, cal_meta = {}, {}
    for k, v in calibration_by_replicate.items():
        for name, arr in v.get("arrays", {}).items():
            cal_arrays[f"replicate_{k}_{name}"] = arr
        cal_meta[str(k)] = dict(v.get("manifest", {}), bound_weights_sha256=w_rep[k])
    _savez(out / "calibration_scores.npz", cal_arrays)
    _write_json(out / "calibration_manifest.json", {"bound_weights_sha256": w_digest, "by_replicate": cal_meta, "int_arrays": list(INT_ARRAYS)})
    sc_arrays, sc_meta = {}, {}
    for k, s in scorer_by_replicate.items():
        ex = export_scorer(s)
        for name, arr in ex["arrays"].items():
            sc_arrays[f"replicate_{k}__{name}"] = arr
        sc_meta[str(k)] = dict(ex["manifest"], bound_weights_sha256=w_rep[k])
    _savez(out / "scorer_state.npz", sc_arrays)
    _write_json(out / "scorer_state_manifest.json", {"bound_weights_sha256": w_digest, "by_replicate": sc_meta, "scorer_id": scoring_policy.get("scorer_id")})
    _write_json(out / "scoring_policy.json", scoring_policy)
    (out / "experiment.lock.yaml").write_text(lock_text)
    _write_json(out / "fit_provenance.json", fit_provenance)
    _write_json(out / "metrics_dev.json", metrics_dev)
    digests = {f: _sha(out / f) for f in REQUIRED_FILES}
    (out / MANIFEST).write_text("".join(f"{d}  {f}\n" for f, d in sorted(digests.items())))
    return digests


def verify_package(out: Path) -> Dict[str, Any]:
    out = Path(out)
    problems: List[str] = []
    man_path = out / MANIFEST
    if not man_path.is_file():
        return {"ok": False, "problems": ["missing:package_manifest.sha256"]}
    entries: List[tuple] = []
    for line in man_path.read_text().splitlines():
        if "  " not in line:
            problems.append(f"manifest_line:{line[:40]}"); continue
        d, f = line.split("  ", 1)
        entries.append((f, d))
    names = [f for f, _ in entries]
    if len(set(names)) != len(names):
        problems.append("manifest:duplicate_entries")
    if set(names) != set(REQUIRED_FILES):
        problems.append(f"manifest:entry_set_differs missing={sorted(set(REQUIRED_FILES) - set(names))} extra={sorted(set(names) - set(REQUIRED_FILES))}")
    for f, d in entries:
        if "/" in f or "\\" in f or ".." in f:
            problems.append(f"manifest:path_traversal:{f}"); continue
        p = out / f
        if p.is_symlink():
            problems.append(f"symlink:{f}"); continue
        if not p.is_file():
            problems.append(f"missing:{f}"); continue
        if _sha(p) != d:
            problems.append(f"digest:{f}")
    if problems:
        return {"ok": False, "problems": problems}
    w = torch.load(out / "weights.pt", map_location="cpu", weights_only=True)
    if sorted(w) != [f"replicate_{k}" for k in REPLICATES]:
        problems.append("weights:replicates")
    wd = _sha(out / "weights.pt")
    mc = json.loads((out / "model_config.json").read_text())
    for k in REPLICATES:
        if mc.get("weights_sha256_by_replicate", {}).get(str(k)) != _sha_state_dict(w[f"replicate_{k}"]):
            problems.append(f"weights:replicate_{k}_digest")
    ref_m = json.loads((out / "semantic_reference_manifest.json").read_text())
    cal_m = json.loads((out / "calibration_manifest.json").read_text())
    sc_m = json.loads((out / "scorer_state_manifest.json").read_text())
    for f, m in (("semantic_reference_manifest.json", ref_m), ("flow_reference_manifest.json", json.loads((out / "flow_reference_manifest.json").read_text())),
                 ("calibration_manifest.json", cal_m), ("scorer_state_manifest.json", sc_m)):
        if m.get("bound_weights_sha256") != wd:
            problems.append(f"binding:{f}")
    for name, m, key in (("semantic_reference", ref_m, "rows_by_replicate"), ("calibration", cal_m, "by_replicate"), ("scorer_state", sc_m, "by_replicate")):
        if sorted(int(k) for k in m.get(key, {})) != list(REPLICATES):
            problems.append(f"{name}:replicate_set")
    for k in REPLICATES:
        if cal_m.get("by_replicate", {}).get(str(k), {}).get("bound_weights_sha256") != mc.get("weights_sha256_by_replicate", {}).get(str(k)):
            problems.append(f"calibration:replicate_{k}_binding")
        if sc_m.get("by_replicate", {}).get(str(k), {}).get("bound_weights_sha256") != mc.get("weights_sha256_by_replicate", {}).get(str(k)):
            problems.append(f"scorer_state:replicate_{k}_binding")
    sem = np.load(out / "semantic_reference.npz", allow_pickle=False)
    if sorted(sem.files) != [f"z_replicate_{k}" for k in REPLICATES]:
        problems.append("semantic_reference:arrays")
    cal = np.load(out / "calibration_scores.npz", allow_pickle=False)
    for name in cal.files:
        if any(name.endswith("_" + ia) for ia in INT_ARRAYS) and cal[name].dtype != np.int64:
            problems.append(f"calibration:dtype:{name}:{cal[name].dtype}")
        if cal[name].dtype.kind == "f" and not np.isfinite(cal[name]).all():
            problems.append(f"calibration:nonfinite:{name}")
    np.load(out / "scorer_state.npz", allow_pickle=False)
    rv = json.loads((out / "role_vocabulary.json").read_text())
    if tuple(rv["package_role_index_order"]) != ROLE_INDEX_ORDER or sorted(rv["p5_to_package_index"]) != sorted(ROLE_INDEX_ORDER):
        problems.append("role_index_order")
    return {"ok": not problems, "problems": problems, "weights_sha256": wd, "n_required_files": len(REQUIRED_FILES)}


class LoadedPackage:
    """Deployment view of a verified package: replicate-0 weights, its scorer, its calibration bank, the scoring policy."""

    def __init__(self, out: Path, replicate: int = 0):
        out = Path(out)
        v = verify_package(out)
        if not v["ok"]:
            raise PackageError(f"package verification failed: {v['problems']}")
        self.dir, self.replicate = out, replicate
        self.model_config = json.loads((out / "model_config.json").read_text())
        self.policy = json.loads((out / "scoring_policy.json").read_text())
        self.role_vocabulary = json.loads((out / "role_vocabulary.json").read_text())
        w = torch.load(out / "weights.pt", map_location="cpu", weights_only=True)
        self.state_dict = w[f"replicate_{replicate}"]
        sc = np.load(out / "scorer_state.npz", allow_pickle=False)
        meta = json.loads((out / "scorer_state_manifest.json").read_text())["by_replicate"][str(replicate)]
        pre = f"replicate_{replicate}__"
        self.scorer = import_scorer({k[len(pre):]: sc[k] for k in sc.files if k.startswith(pre)}, meta)
        cal = np.load(out / "calibration_scores.npz", allow_pickle=False)
        cpre = f"replicate_{replicate}_"
        self.calibration = {"arrays": {k[len(cpre):]: cal[k] for k in cal.files if k.startswith(cpre)},
                            "manifest": json.loads((out / "calibration_manifest.json").read_text())["by_replicate"][str(replicate)]}
        fm = json.loads((out / "flow_reference_manifest.json").read_text())
        self.flow = None if fm.get("status") != "ENABLED" else fm

    def build_model(self, dim: int) -> torch.nn.Module:
        from .cells import CellConfig
        from .model import MHGuardP8J1
        cell = dict(self.model_config["cell"])
        cell["readouts"] = tuple(cell.get("readouts") or ())
        if cell.get("recipe_override") is not None:
            cell["recipe_override"] = tuple(tuple(x) for x in cell["recipe_override"])
        m = MHGuardP8J1(CellConfig(**cell), dim=dim)
        m.load_state_dict(self.state_dict)
        return m.eval()


def deployment_decisions(pkg: LoadedPackage, views: Sequence[Any], device: str = "cpu") -> List[Dict[str, Any]]:
    """Fresh-process scoring: package only -> features -> raw_sem / p_sem / p_flow / p_joint / alert / reason per actor."""
    from .calibration import deployment_decision
    from .ddev import encode_views
    dim = int(views[0].source_embedding_unit.shape[1])
    model = pkg.build_model(dim).to(device)
    mode = pkg.policy.get("scoring_mode", "SEM")
    out = []
    for enc in encode_views(model, pkg.policy.get("relation", pkg.model_config["cell"]["relation"]), views, device):
        v = enc["view"]
        for i, a in enumerate(v.actor_ids):
            raw, why = (pkg.scorer.score(enc["z"][i], enc["roles"][i]) if enc["scorable"][i] else (None, "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"))
            d = deployment_decision(raw, enc["roles"][i], pkg.calibration, None, None, mode)
            out.append({"view_id": v.view_id, "actor_id": a, "role": enc["roles"][i], "raw_sem": raw, "reason": why, **{k: d[k] for k in ("p_sem", "p_flow", "K", "p_joint", "scorable", "alert", "score")}})
    return out
