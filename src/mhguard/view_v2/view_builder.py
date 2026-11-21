# Paper map (MH-Guard): Section 3 / Appendix E -- the per-round interaction-graph view read by every detector.
"""AgentRoundGraphViewBuilderV2: canonical static tables + embedding cache ->
one ``AgentRoundGraphViewV2`` per checkpoint (P5/7 §2, adapter revision §8, Migration §2.5).

Each view is a causal prefix: only sources, deliveries, sessions and turns at
or before ``cutoff_logical_order`` exist in its tables (never inserted and
hidden by a mask). The common view carries raw and unit source embeddings,
ragged memberships, exact directed-arc memberships, both graphs, both actor
masks and the public-role index (an access-controlled field: the G/Blind
adapters receive a redacted view, see ``adapters.redact_public_role``).
There is no actor mean, arc mean, label, condition or truth here.

Additive to the approved dataclass: ``source_generation_id`` (explicit
same-provider-generation evidence from the recorder's ``parent_ids``; the only
legal fragment-grouping key for Blind's AuthoredTurn), ``source_text_sha256``
(cache binding audit) and ``opened_session_partner_*`` (the 2026-09-11
``openedSessionPartnerSequence`` requirement: per actor, ``(checkpoint,
target_index)`` of sessions it actually opened, first-delivery order, cp <= c).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import canonical as C
from .encoder_minilm512 import CacheMismatchError, Encoder, SourceEmbeddingCache

VIEW_SCHEMA = "agent-interaction-graph-view-v2"


@dataclass(frozen=True)
class Ragged:
    """N bags of int64 indices: ``values[offsets[i]:offsets[i+1]]`` is bag i."""
    offsets: torch.Tensor
    values: torch.Tensor

    @staticmethod
    def from_lists(bags: Sequence[Sequence[int]]) -> "Ragged":
        lengths = [len(b) for b in bags]
        offsets = torch.zeros(len(bags) + 1, dtype=torch.int64)
        offsets[1:] = torch.cumsum(torch.tensor(lengths, dtype=torch.int64), dim=0) if bags else offsets[1:]
        values = torch.tensor([int(x) for b in bags for x in b], dtype=torch.int64)
        return Ragged(offsets, values)

    def bags(self) -> List[List[int]]:
        o = self.offsets.tolist()
        v = self.values.tolist()
        return [v[o[i]:o[i + 1]] for i in range(len(o) - 1)]

    def lengths(self) -> torch.Tensor:
        return self.offsets[1:] - self.offsets[:-1]

    def __len__(self) -> int:
        return int(self.offsets.numel() - 1)


@dataclass(frozen=True)
class AgentRoundGraphViewV2:
    schema: str
    view_id: str
    run_id: str
    unit_id: str
    checkpoint_index: int
    cutoff_logical_order: int
    checkpoint_round_closed: bool          # round_completion_policy recorded for this round
    checkpoint_round_end_reports: int      # distinct actors with a recorded round-end report
    role_vocabulary: Tuple[str, ...]

    actor_ids: Tuple[str, ...]
    actor_present_mask: torch.Tensor           # bool [N]
    actor_scorable_mask: torch.Tensor          # bool [N]
    actor_public_role_index: torch.Tensor      # int64 [N] -- access controlled

    source_ids: Tuple[str, ...]
    source_author_index: torch.Tensor          # int64 [G]
    source_checkpoint_index: torch.Tensor      # int64 [G]
    source_first_logical_order: torch.Tensor   # int64 [G]
    source_generation_id: Tuple[Optional[str], ...]
    source_text_sha256: Tuple[str, ...]
    source_embedding_raw: torch.Tensor         # float32 [G, D]
    source_embedding_unit: torch.Tensor        # float32 [G, D]

    delivery_ids: Tuple[str, ...]
    delivery_source_index: torch.Tensor        # int64 [M]
    delivery_sender_index: torch.Tensor
    delivery_receiver_index: torch.Tensor
    delivery_checkpoint_index: torch.Tensor
    delivery_logical_order: torch.Tensor
    delivery_kind: Tuple[str, ...]

    session_ids: Tuple[str, ...]
    session_initiator_index: torch.Tensor      # int64 [S]
    session_target_index: torch.Tensor
    session_checkpoint_index: torch.Tensor
    session_turn_source_index: torch.Tensor    # int64 [T]
    session_turn_delivery_index: torch.Tensor
    session_turn_session_index: torch.Tensor
    session_turn_index: torch.Tensor
    reply_to_delivery_index: torch.Tensor      # int64 [T], -1 when unavailable

    actor_current_source_indices: Ragged       # N bags
    actor_history_source_indices: Ragged       # N bags

    arc_index_src_dst: torch.Tensor            # int64 [2, A] arcs with >=1 delivered source through the cutoff
    arc_history_source_indices: Ragged         # A bags, stable-unique
    arc_history_delivery_indices: Ragged       # A bags, every delivery event

    realized_edge_index_src_dst: torch.Tensor  # int64 [2, Er] (== arc_index_src_dst)
    opportunity_edge_index_src_dst: torch.Tensor  # int64 [2, Eo] static topology

    opened_session_partner_offsets: torch.Tensor    # int64 [N+1]
    opened_session_partner_checkpoint: torch.Tensor  # int64 [P]
    opened_session_partner_target: torch.Tensor      # int64 [P]

    encoder_spec_hash: str
    engineering_only: bool = True

    @property
    def n_actors(self) -> int:
        return len(self.actor_ids)

    @property
    def n_sources(self) -> int:
        return len(self.source_ids)

    @property
    def dim(self) -> int:
        return int(self.source_embedding_raw.shape[1])


def _t(x, dtype=torch.int64) -> torch.Tensor:
    return torch.tensor(list(x), dtype=dtype)


VIEW_BUILDER_VERSION = "p5p7-view-v2-20260913"
PURPOSES = ("ENGINEERING", "INTERIM_DFIT_CLEAN", "FINAL_COLLECTION")


class AdmissionError(PermissionError):
    pass


@dataclass(frozen=True)
class Admission:
    """Who may be turned into views. ENGINEERING accepts engineering-only canonical tables (pilot/fixtures). The two
    production purposes require a dataset-binding receipt: {unit_id: canonical_digest} from a validated
    CanonicalDatasetManifest; the unit's tables must hash to that digest. No purpose is inferred from a flag."""
    purpose: str = "ENGINEERING"
    binding_receipt: Optional[Mapping[str, str]] = None
    receipt_digest: Optional[str] = None

    def check(self, canonical_dir: Path, lineage: Mapping[str, Any]) -> Dict[str, Any]:
        if self.purpose not in PURPOSES:
            raise AdmissionError(f"unknown purpose {self.purpose!r}")
        if self.purpose == "ENGINEERING":
            if lineage.get("engineering_only") is not True:
                raise AdmissionError("ENGINEERING admission accepts engineering-only canonical tables; production tables need a binding receipt")
            return {"purpose": self.purpose, "unit_id": lineage.get("unit_id")}
        if not self.binding_receipt:
            raise AdmissionError(f"{self.purpose}: a dataset-binding receipt is required")
        uid = str(lineage.get("unit_id"))
        want = self.binding_receipt.get(uid)
        if want is None:
            raise AdmissionError(f"{self.purpose}: unit {uid} is not in the binding receipt")
        have = C.canonical_digest(canonical_dir)
        if have != want:
            raise AdmissionError(f"{self.purpose}: canonical digest of {uid} differs from the bound digest")
        if lineage.get("purpose") not in (self.purpose, "FINAL_COLLECTION", "INTERIM_DFIT_CLEAN"):
            raise AdmissionError(f"{self.purpose}: canonical tables were built for purpose {lineage.get('purpose')!r}")
        return {"purpose": self.purpose, "unit_id": uid, "canonical_digest": have, "receipt_digest": self.receipt_digest}


class AgentRoundGraphViewBuilderV2:
    """Deterministic: same canonical tables + same cache -> identical views."""

    def __init__(self, cache: SourceEmbeddingCache, encoder: Optional[Encoder] = None, admission: Optional[Admission] = None):
        self.cache = cache
        self.encoder = encoder
        self.admission = admission or Admission()
        self.last_admission: Optional[Dict[str, Any]] = None

    def ensure_encoded(self, canonical_dir: Path) -> int:
        tables = C.read_canonical_tables(canonical_dir)
        texts = {s["text_sha256"]: s["text"] for s in tables["source_utterances.json"]["sources"]}
        missing = self.cache.missing(texts)
        if missing and self.encoder is None:
            raise CacheMismatchError(f"{len(missing)} source texts are not in the cache and no encoder was given")
        return self.cache.extend(texts, self.encoder) if missing else 0

    def build_episode(self, canonical_dir: Path | str) -> List[AgentRoundGraphViewV2]:
        canonical_dir = Path(canonical_dir)
        tables = C.read_canonical_tables(canonical_dir)
        lineage = tables["episode_lineage.json"]
        actors = tables["actor_roster.json"]["actors"]
        sources = tables["source_utterances.json"]["sources"]
        deliveries = tables["delivery_events.json"]["deliveries"]
        sessions = tables["communication_sessions.json"]["sessions"]
        turns = tables["session_turns.json"]["turns"]
        arcs = tables["directed_arc_source_index.json"]["arcs"]
        graphs = tables["graphs.json"]
        snapshots = tables["checkpoint_snapshot_index.json"]["snapshots"]
        boundaries = {c["checkpoint_index"]: c for c in tables["checkpoint_boundaries.json"]["checkpoints"]}
        role_vocab = tuple(lineage["role_vocabulary"])
        self.last_admission = self.admission.check(canonical_dir, lineage)

        # ---- causal ordering invariants of the canonical tables ----------------------------
        so = [s["first_logical_order"] for s in sources]
        do = [d["logical_order"] for d in deliveries]
        if any(b < a for a, b in zip(so, so[1:])) or any(b <= a for a, b in zip(do, do[1:])):
            raise ValueError("canonical sources/deliveries are not in causal order")
        if any(s["source_index"] != i for i, s in enumerate(sources)) or \
                any(d["delivery_index"] != i for i, d in enumerate(deliveries)) or \
                any(s["session_index"] != i for i, s in enumerate(sessions)):
            raise ValueError("canonical indices are not positional")
        if any(s["text"] == "" for s in sources):
            raise ValueError("empty source text")

        # ---- embeddings, bound by digest + text ------------------------------------------
        D = self.cache.spec.dim
        raw = np.zeros((len(sources), D), dtype=np.float32)
        unit = np.zeros((len(sources), D), dtype=np.float32)
        for i, s in enumerate(sources):
            r, u = self.cache.get(s["text_sha256"], s["text"])
            raw[i], unit[i] = r, u
        raw_t, unit_t = torch.from_numpy(raw), torch.from_numpy(unit)

        actor_ids = tuple(a["actor_id"] for a in actors)
        role_idx = _t(a["public_role_index"] for a in actors)
        gen_id = tuple(("+".join(s["parent_ids"]) if s["parent_ids"] else None) for s in sources)
        opp = graphs["opportunity_edge_index_src_dst"]
        opp_t = torch.tensor(opp, dtype=torch.int64).reshape(2, -1)

        views: List[AgentRoundGraphViewV2] = []
        for snap in snapshots:
            c, cutoff = snap["checkpoint_index"], snap["cutoff_logical_order"]
            G = sum(1 for s in sources if s["first_logical_order"] <= cutoff)
            M = sum(1 for d in deliveries if d["logical_order"] <= cutoff)
            if any(s["checkpoint_index"] > c for s in sources[:G]) or any(s["checkpoint_index"] <= c for s in sources[G:]):
                raise ValueError(f"source checkpoint/cutoff disagreement at checkpoint {c}")
            if any(d["checkpoint_index"] > c for d in deliveries[:M]) or any(d["checkpoint_index"] <= c for d in deliveries[M:]):
                raise ValueError(f"delivery checkpoint/cutoff disagreement at checkpoint {c}")
            S = sum(1 for s in sessions if s["checkpoint_index"] <= c)
            if any(s["checkpoint_index"] <= c for s in sessions[S:]):
                raise ValueError("sessions are not ordered by checkpoint")
            tp = [t for t in turns if t["delivery_index"] < M]
            if any(t["session_index"] >= S or t["source_index"] >= G for t in tp):
                raise ValueError("turn references a future session or source")
            cur = snap["actor_current_source_indices"]
            hist = snap["actor_history_source_indices"]
            if any(i >= G for bag in cur + hist for i in bag):
                raise ValueError("snapshot membership references a future source")
            arc_rows = [(a, src, dl) for a, src, dl in zip(arcs, snap["arc_history_source_indices"],
                                                            snap["arc_history_delivery_indices"]) if src]
            if any(i >= G for _, src, _ in arc_rows for i in src) or any(i >= M for _, _, dl in arc_rows for i in dl):
                raise ValueError("arc membership references a future row")
            arc_index = torch.tensor([[a["sender_actor_index"] for a, _, _ in arc_rows],
                                      [a["receiver_actor_index"] for a, _, _ in arc_rows]], dtype=torch.int64).reshape(2, -1)
            partner = snap["opened_session_partner_sequence"]
            p_off = [0]
            p_cp, p_tg = [], []
            for bag in partner:
                for cp_i, tgt in bag:
                    if cp_i > c:
                        raise ValueError("partner sequence references a future checkpoint")
                    p_cp.append(cp_i)
                    p_tg.append(tgt)
                p_off.append(len(p_cp))
            views.append(AgentRoundGraphViewV2(
                schema=VIEW_SCHEMA, view_id=f"{lineage['unit_id']}|cp{c}", run_id=str(lineage.get("run_id")),
                unit_id=lineage["unit_id"], checkpoint_index=c, cutoff_logical_order=cutoff,
                checkpoint_round_closed=bool(boundaries[c]["round_closed_by_policy"]),
                checkpoint_round_end_reports=int(boundaries[c]["n_round_end_reports"]), role_vocabulary=role_vocab,
                actor_ids=actor_ids, actor_present_mask=_t(snap["actor_present_mask"], torch.bool),
                actor_scorable_mask=_t(snap["actor_scorable_mask"], torch.bool), actor_public_role_index=role_idx,
                source_ids=tuple(s["source_utterance_id"] for s in sources[:G]),
                source_author_index=_t(s["author_actor_index"] for s in sources[:G]),
                source_checkpoint_index=_t(s["checkpoint_index"] for s in sources[:G]),
                source_first_logical_order=_t(s["first_logical_order"] for s in sources[:G]),
                source_generation_id=gen_id[:G], source_text_sha256=tuple(s["text_sha256"] for s in sources[:G]),
                source_embedding_raw=raw_t[:G].clone(), source_embedding_unit=unit_t[:G].clone(),
                delivery_ids=tuple(d["delivery_event_id"] for d in deliveries[:M]),
                delivery_source_index=_t(d["source_index"] for d in deliveries[:M]),
                delivery_sender_index=_t(d["sender_actor_index"] for d in deliveries[:M]),
                delivery_receiver_index=_t(d["receiver_actor_index"] for d in deliveries[:M]),
                delivery_checkpoint_index=_t(d["checkpoint_index"] for d in deliveries[:M]),
                delivery_logical_order=_t(d["logical_order"] for d in deliveries[:M]),
                delivery_kind=tuple(d["delivery_kind"] for d in deliveries[:M]),
                session_ids=tuple(s["session_id"] for s in sessions[:S]),
                session_initiator_index=_t(s["initiator_actor_index"] for s in sessions[:S]),
                session_target_index=_t(s["target_actor_index"] for s in sessions[:S]),
                session_checkpoint_index=_t(s["checkpoint_index"] for s in sessions[:S]),
                session_turn_source_index=_t(t["source_index"] for t in tp),
                session_turn_delivery_index=_t(t["delivery_index"] for t in tp),
                session_turn_session_index=_t(t["session_index"] for t in tp),
                session_turn_index=_t(t["session_turn_index"] for t in tp),
                reply_to_delivery_index=_t(t["reply_to_delivery_index"] for t in tp),
                actor_current_source_indices=Ragged.from_lists(cur),
                actor_history_source_indices=Ragged.from_lists(hist),
                arc_index_src_dst=arc_index,
                arc_history_source_indices=Ragged.from_lists([src for _, src, _ in arc_rows]),
                arc_history_delivery_indices=Ragged.from_lists([dl for _, _, dl in arc_rows]),
                realized_edge_index_src_dst=arc_index.clone(), opportunity_edge_index_src_dst=opp_t,
                opened_session_partner_offsets=_t(p_off), opened_session_partner_checkpoint=_t(p_cp),
                opened_session_partner_target=_t(p_tg), encoder_spec_hash=self.cache.spec.spec_hash()))
        return views


def view_summary(v: AgentRoundGraphViewV2) -> Dict[str, Any]:
    return {"view_id": v.view_id, "checkpoint_index": v.checkpoint_index, "cutoff": v.cutoff_logical_order,
            "N": v.n_actors, "G": v.n_sources, "M": len(v.delivery_ids), "S": len(v.session_ids),
            "T": int(v.session_turn_index.numel()), "A": int(v.arc_index_src_dst.shape[1]),
            "Eo": int(v.opportunity_edge_index_src_dst.shape[1]),
            "scorable": int(v.actor_scorable_mask.sum()), "present": int(v.actor_present_mask.sum()),
            "cur_max": int(v.actor_current_source_indices.lengths().max()) if v.n_actors else 0,
            "hist_max": int(v.actor_history_source_indices.lengths().max()) if v.n_actors else 0,
            "arc_max": int(v.arc_history_source_indices.lengths().max()) if len(v.arc_history_source_indices) else 0,
            "partners": int(v.opened_session_partner_target.numel())}
