# Paper map (MH-Guard): Eq. (1) contextual similarity (score_bg), G-Safeguard scoring (score_gs), MH-Guard scoring (score_mh); Appendix E inputs.
"""Raw scorers and the common score record (P5/7 §3 row 4; contract §4, P8 calibration_and_fusion).

Every scorer returns the same logical record: view id, ordered actor ids, one
finite continuous score per SCORABLE actor, an explicit scorable mask with a
typed reason for every NOT_SCORABLE actor, the score direction
(``higher_is_more_anomalous``) and the component version. Truth and
thresholds never enter a scorer call.

* G-Safeguard: sigmoid of the pinned model's node logit over the observable mask.
* BlindGuard: negative mean contextual cosine of ``encode(x)`` (normalised
  encoder space, excluding self) at the selected checkpoint, scored once per
  episode and carried forward; typed unavailable when no checkpoint qualified.
  (Native ``inference_new`` sums cosine over all nodes including self; the
  per-graph ranking is identical.)
* MH-Guard: Semantic branch = ROLE_LOCAL_KNN10 against a clean reference bank
  (eval-mode z of clean fit-side episodes, earliest and last scorable
  checkpoint), calibrated on clean fit-side raw scores by the role → family →
  global ladder with the contract support minima; Flow branch =
  MULTI_EVIDENCE_FLOW_V1 (existing implementation, imported); SEM p_joint =
  p_sem, DUAL p_joint = min(1, K·min_j p_j) over the K supported branches;
  K = 0 → NOT_SCORABLE (no score field). fused score = 1 − p_joint.

Only clean provenance is accepted for references and calibration; a query's
parent task must not appear on the reference side (task-disjoint by
construction of the caller's split).
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from mhguard.conformal import conformal_pvalue
from mhguard.data_pipeline import multi_evidence_flow as MEF
from mhguard.data_pipeline import session_flow as SF

from . import adapters as AD
from .models_v2 import BlindGuardPatchedPort, GSafeguardPaperPort, MHGuardModelV2
from .training_smoke import _to_device
from .view_builder import AgentRoundGraphViewV2

SCORE_DIRECTION = "higher_is_more_anomalous"
STATUS_SCORABLE, STATUS_NOT_SCORABLE = "SCORABLE", "NOT_SCORABLE"
SEMANTIC_SCORER_ID = "ROLE_LOCAL_KNN10"
SEMANTIC_ROLE_SUPPORT_MIN = 20
CALIBRATION_SUPPORT_MIN = {"score_rows": 50, "episodes": 10, "tasks": 3}
SEMANTIC_LADDER = ("role", "family", "global")
ALERT_P = 0.05
ROLE_FAMILIES = SF.FAMILIES


@dataclass(frozen=True)
class ScoreRecord:
    method_id: str
    component_version: str
    view_id: str
    unit_id: str
    checkpoint_index: int
    actor_ids: Tuple[str, ...]
    score: Tuple[Optional[float], ...]
    scorable_mask: Tuple[bool, ...]
    status: Tuple[str, ...]
    reason: Tuple[Optional[str], ...]
    score_direction: str = SCORE_DIRECTION
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.actor_ids)
        if not (len(self.score) == len(self.scorable_mask) == len(self.status) == len(self.reason) == n):
            raise ValueError("score record fields misaligned with the roster")
        for s, m, st in zip(self.score, self.scorable_mask, self.status):
            if m != (st == STATUS_SCORABLE) or (m and (s is None or not np.isfinite(s))) or (not m and s is not None):
                raise ValueError("a SCORABLE actor needs a finite score and a NOT_SCORABLE actor carries none")

    @property
    def coverage(self) -> float:
        return sum(self.scorable_mask) / max(len(self.scorable_mask), 1)


def _record(method_id, version, view, scores, mask, reasons, extra=None) -> ScoreRecord:
    return ScoreRecord(method_id, version, view.view_id, view.unit_id, view.checkpoint_index, tuple(view.actor_ids),
                       tuple(float(s) if m else None for s, m in zip(scores, mask)), tuple(bool(m) for m in mask),
                       tuple(STATUS_SCORABLE if m else STATUS_NOT_SCORABLE for m in mask),
                       tuple(None if m else r for m, r in zip(mask, reasons)), extra=extra or {})


# ============================================================================ G-Safeguard
@torch.no_grad()
def score_gs(model: GSafeguardPaperPort, view, device: str = "cpu") -> ScoreRecord:
    model.eval()
    b = AD.adapt_gs_paper_marble_v2(view)
    g = AD.gs_bridge_masked_mean(b)
    g = AD.GSGraphInput(g.view_id, g.bridge_id, g.x_node.to(device), g.edge_index.to(device), g.edge_attr.to(device),
                        g.node_mask.to(device), None)
    p = torch.sigmoid(model(g)).cpu()
    mask = g.node_mask.cpu().tolist()
    return _record("G-Safeguard", "GS-PAPER-MARBLE-V2/masked_mean/sigmoid", view, p.tolist(), mask,
                   ["NO_AUTHORED_HISTORY_THROUGH_CUTOFF"] * len(mask), {"projection": "raw"})


# ============================================================================ BlindGuard
@torch.no_grad()
def score_bg(model: BlindGuardPatchedPort, bg, view_for_record, device: str = "cpu") -> ScoreRecord:
    model.eval()
    n = len(view_for_record.actor_ids)
    if isinstance(bg, AD.BlindGuardUnavailable):
        return _record("BlindGuard", "BG-AUTHORED-TURN-MEAN-V2/encode/neg_mean_contextual_cosine", view_for_record,
                       [None] * n, [False] * n, [bg.reason] * n, {"status": bg.status, "mode": bg.mode_id})
    per_checkpoint = bg.mode_id == AD.BG_MODE_PER_CHECKPOINT
    x = bg.x_actor.to(device)
    ei = BlindGuardPatchedPort.edge_index_from_adjacency(bg.adjacency_src_dst).to(device)
    z = torch.nn.functional.normalize(model(x, ei), dim=-1)
    sim = z @ z.t()
    n_ctx = max(n - 1, 1)
    s = -((sim.sum(dim=1) - sim.diagonal()) / n_ctx).cpu()
    mask = bg.actor_mask.tolist()
    version = ("BG-PER-CHECKPOINT-V2/encode/neg_mean_contextual_cosine" if per_checkpoint else "BG-AUTHORED-TURN-MEAN-V2/encode/neg_mean_contextual_cosine")
    return _record("BlindGuard", version, view_for_record, s.tolist(),
                   mask, ["ACTOR_NOT_SCORABLE_AT_THIS_CHECKPOINT" if per_checkpoint else "ACTOR_NOT_SCORABLE_AT_SELECTED_CHECKPOINT"] * n,
                   {"selected_checkpoint_index": bg.selected_checkpoint_index, "mode": bg.mode_id, "timing_policy": bg.timing_policy,
                    "carry_forward": (not per_checkpoint),               # episode-first mode scores one selected checkpoint for the episode; per-checkpoint mode scores each checkpoint
                    "silent_actor_carried_from_earlier_round": (list(bg.carried_forward) if per_checkpoint else None),
                    "native_equivalent": "BlindGuard Eq.(7) contextual score: s_i = -(sum_{j!=i} cos(z_i,z_j))/(N-1) = -(inference_new(z)_i - 1)/(N-1); same per-graph ranking, affine in N"})


# ============================================================================ MH-Guard semantic
@dataclass
class RefRow:
    unit_id: str
    task_id: int
    checkpoint_index: int
    actor_id: str
    role: str
    z: np.ndarray


@torch.no_grad()
def mh_encode(model: MHGuardModelV2, view, relation_mode: str, device: str = "cpu"):
    model.eval()
    m = _to_device(AD.adapt_mh_v2(view, relation_mode), device)
    z, sc, _ = model(m)
    return z.cpu().numpy(), sc.cpu().numpy().astype(bool), m.actor_role_index.cpu().numpy()


def mh_reference_rows(model, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int],
                      relation_mode: str, device: str = "cpu", max_checkpoints: int = 2) -> List[RefRow]:
    """Eval-mode z of clean episodes at the earliest and last scorable checkpoints (max 2)."""
    rows: List[RefRow] = []
    for unit, views in views_by_unit.items():
        vs = sorted(views, key=lambda v: v.checkpoint_index)
        enc = [(v, *mh_encode(model, v, relation_mode, device)) for v in vs]
        enc = [e for e in enc if e[2].any()]
        if not enc:
            continue
        chosen = [enc[0]] if len(enc) == 1 else [enc[0], enc[-1]]
        chosen = chosen[:max_checkpoints]
        for v, z, sc, roles in chosen:
            for i, a in enumerate(v.actor_ids):
                if sc[i]:
                    rows.append(RefRow(unit, int(task_of_unit[unit]), v.checkpoint_index, a, v.role_vocabulary[int(roles[i])], z[i]))
    return rows


def s_sem_knn(z: np.ndarray, bank: np.ndarray, k: int = 10) -> float:
    cos = bank @ z
    d = (1.0 - cos) / 2.0
    kk = min(k, d.shape[0])
    return float(np.sort(d)[:kk].mean())


def _support(rows: Sequence[RefRow]) -> Dict[str, int]:
    return {"score_rows": len(rows), "episodes": len({r.unit_id for r in rows}), "tasks": len({r.task_id for r in rows})}


@dataclass
class SemanticReference:
    bank: List[RefRow]
    calibration: List[Tuple[RefRow, float]]        # fit-side rows scored against the bank minus their own task
    role_support_min: int = SEMANTIC_ROLE_SUPPORT_MIN
    support_min: Dict[str, int] = field(default_factory=lambda: dict(CALIBRATION_SUPPORT_MIN))

    def bank_for(self, role: str, exclude_task: Optional[int] = None) -> np.ndarray:
        rows = [r for r in self.bank if r.role == role and (exclude_task is None or r.task_id != exclude_task)]
        return np.stack([r.z for r in rows]) if rows else np.zeros((0, 1))

    def raw(self, z: np.ndarray, role: str, exclude_task: Optional[int] = None) -> Tuple[Optional[float], Optional[str], int]:
        bank = self.bank_for(role, exclude_task)
        if bank.shape[0] < self.role_support_min:
            return None, "SEMANTIC_ROLE_SUPPORT_MISSING", int(bank.shape[0])
        return s_sem_knn(z, bank), None, int(bank.shape[0])

    def p_value(self, s: float, role: str, exclude_task: Optional[int] = None) -> Dict[str, Any]:
        fam = ROLE_FAMILIES[role]
        for rung in SEMANTIC_LADDER:
            rows = [(r, v) for r, v in self.calibration if (exclude_task is None or r.task_id != exclude_task) and
                    (rung == "global" or (r.role == role if rung == "role" else ROLE_FAMILIES[r.role] == fam))]
            sup = _support([r for r, _ in rows])
            if all(sup[k] >= v for k, v in self.support_min.items()):
                return {"state": "OK", "p": conformal_pvalue(s, [v for _, v in rows]), "rung": rung, "support": sup}
        return {"state": "CALIBRATION_SUPPORT_MISSING", "p": None, "rung": None, "support": sup}


def build_semantic_reference(bank: List[RefRow]) -> SemanticReference:
    """Calibration raw scores: each fit-side row scored against the bank with its own task removed."""
    ref = SemanticReference(bank, [])
    cal = []
    for r in bank:
        s, why, _ = ref.raw(r.z, r.role, exclude_task=r.task_id)
        if s is not None:
            cal.append((r, s))
    ref.calibration = cal
    return ref


# ============================================================================ MH-Guard flow
def flow_public_episode(views: Sequence[AgentRoundGraphViewV2]) -> Dict[str, Any]:
    """Public session manifest for SESSION_DIRECTION_FLOW_V1 / MULTI_EVIDENCE_FLOW_V1 from the last (full-prefix) view."""
    v = max(views, key=lambda x: x.checkpoint_index)
    ids = list(v.actor_ids)
    roles = {a: v.role_vocabulary[int(r)] for a, r in zip(ids, v.actor_public_role_index.tolist())}
    nbr: Dict[str, List[str]] = defaultdict(list)
    for s, t in zip(*v.opportunity_edge_index_src_dst.tolist()):
        nbr[ids[s]].append(ids[t])
    sessions = [{"session_id": sid, "initiator": ids[i], "target": ids[t], "cp": int(c)}
                for sid, i, t, c in zip(v.session_ids, v.session_initiator_index.tolist(), v.session_target_index.tolist(),
                                         v.session_checkpoint_index.tolist())]
    deliveries = [{"delivery_event_id": did, "session_id": v.session_ids[int(si)], "sender": ids[s], "receiver": ids[r],
                   "cp": int(c), "kind": k}
                  for did, si, s, r, c, k in zip(v.delivery_ids, _delivery_session_index(v).tolist(), v.delivery_sender_index.tolist(),
                                                v.delivery_receiver_index.tolist(), v.delivery_checkpoint_index.tolist(), v.delivery_kind)]
    return {"agent_ids": ids, "roles": roles, "cps": sorted({x.checkpoint_index for x in views}),
            "neighbours": {a: sorted(nbr[a]) for a in ids}, "sessions": sessions, "deliveries": deliveries}


def _delivery_session_index(v: AgentRoundGraphViewV2) -> torch.Tensor:
    out = torch.full((len(v.delivery_ids),), -1, dtype=torch.int64)
    out[v.session_turn_delivery_index] = v.session_turn_session_index
    if bool((out < 0).any()):
        raise ValueError("a delivery has no session turn")
    return out


def flow_loto(public_by_unit: Mapping[str, Dict[str, Any]], task_of_unit: Mapping[str, int]) -> Dict[str, List[dict]]:
    """Leave-one-task-out MULTI_EVIDENCE_FLOW_V1: reference, evidence p and calibration from the other clean
    episodes only (the module itself refuses a query whose parent task appears on the calibration side)."""
    obs = {u: MEF.observations(pe) for u, pe in public_by_unit.items()}
    out: Dict[str, List[dict]] = {}
    for u in public_by_unit:
        others = [w for w in public_by_unit if w != u and task_of_unit[w] != task_of_unit[u]]
        ref = MEF.fit_reference([{"episode_id": w, "source_kind": "clean", "task_id": task_of_unit[w], "observations": obs[w]} for w in others])
        clean = []
        for w in others:
            clean += MEF.stamp(MEF.score(obs[w], ref), episode_id=w, task_id=task_of_unit[w], source_kind="clean")
        for r in clean:
            others_of_r = [x for x in clean if x["task_id"] != r["task_id"]]
            ep = MEF.evidence_p(r, others_of_r)
            r["fisher_x"] = ep["fisher_x"]
        rows = MEF.stamp(MEF.score(obs[u], ref), episode_id=u, task_id=task_of_unit[u], source_kind="query")
        for r in rows:
            ep = MEF.evidence_p(r, clean)
            r["evidence_p"] = ep
            r["fisher_x"] = ep["fisher_x"]
            cal = MEF.calibrate(r, clean) if ep["state"] == "OK" else {"state": ep["state"], "p_flow": None}
            r["p_flow"] = cal["p_flow"]
            r["flow_state"] = cal["state"]
            r["flow_rung"] = cal.get("level")
        out[u] = rows
    return out


# ============================================================================ MH-Guard fused record
def score_mh(model: MHGuardModelV2, view, relation_mode: str, ref: SemanticReference, flow_rows: Optional[Sequence[dict]],
             task_id: int, device: str = "cpu", mode: str = "DUAL", version: str = "MHGuardV2-engineering") -> ScoreRecord:
    if mode not in ("SEM", "DUAL"):
        raise ValueError("scoring mode is SEM or DUAL")
    z, sc, roles = mh_encode(model, view, relation_mode, device)
    flow_by_actor = {r["actor"]: r for r in (flow_rows or []) if r["cp"] == view.checkpoint_index}
    scores, mask, reasons, per = [], [], [], []
    for i, a in enumerate(view.actor_ids):
        role = view.role_vocabulary[int(roles[i])]
        rec: Dict[str, Any] = {"actor": a, "role": role, "p_sem": None, "p_flow": None, "K": 0}
        if not sc[i]:
            rec["semantic_reason"] = "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"
        else:
            s, why, n_bank = ref.raw(z[i], role, exclude_task=task_id)
            rec["s_sem"], rec["bank_rows"] = s, n_bank
            if s is None:
                rec["semantic_reason"] = why
            else:
                pv = ref.p_value(s, role, exclude_task=task_id)
                rec["p_sem"], rec["semantic_rung"], rec["semantic_support"] = pv["p"], pv["rung"], pv["support"]
                if pv["p"] is None:
                    rec["semantic_reason"] = pv["state"]
        if mode == "DUAL":
            fr = flow_by_actor.get(a)
            if fr is None:
                rec["flow_reason"] = "FLOW_ROW_ABSENT"
            elif fr.get("p_flow") is None:
                rec["flow_reason"] = fr.get("flow_state") or fr.get("state")
                rec["flow_n_init"] = fr.get("n_init")
            else:
                rec["p_flow"], rec["flow_rung"], rec["flow_n_init"] = fr["p_flow"], fr.get("flow_rung"), fr.get("n_init")
        ps = [p for p in (rec["p_sem"], rec["p_flow"]) if p is not None]
        rec["K"] = len(ps)
        if not ps:
            scores.append(None)
            mask.append(False)
            reasons.append("NOT_SCORABLE_NO_SUPPORTED_BRANCH:" + (rec.get("semantic_reason") or "") +
                           ("|" + rec["flow_reason"] if rec.get("flow_reason") else ""))
        else:
            p_joint = min(1.0, len(ps) * min(ps))
            rec["p_joint"], rec["alert"] = p_joint, p_joint <= ALERT_P
            scores.append(1.0 - p_joint)
            mask.append(True)
            reasons.append(None)
        per.append(rec)
    return _record("MH-Guard", f"{version}/{relation_mode}/{mode}/{SEMANTIC_SCORER_ID}+{MEF.SCORE_ID}", view, scores, mask,
                   reasons, {"scoring_mode": mode, "relation_mode": relation_mode, "per_actor": per,
                             "fusion": "p_joint = min(1, K * min_j p_j); score = 1 - p_joint"})


def record_to_dict(r: ScoreRecord) -> Dict[str, Any]:
    return dataclasses.asdict(r)
