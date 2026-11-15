"""The eight matched retraining ablations (P8 §7), applied to the selected strong combination; each
ablation shares a paired comparison group id with its parent and is refitted with the same seeds.
SEM vs DUAL is a same-weights ablation and needs no refit (scoring mode only)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

from .cells import MIX_WEIGHTS, CellConfig

ABLATIONS = ("R1_TO_R0", "SET_TO_MEAN", "MIX_TO_GAUSS", "PAIR_REMOVED_RENORMALIZED", "RANKING_TERM_REMOVED",
             "GEOMETRY_TERM_REMOVED", "OUTGOING_READOUT_REMOVED", "GATE_TO_CONCAT")


def apply_ablation(cfg: CellConfig, ablation: str) -> CellConfig:
    tag = f"{cfg.candidate_id}|ABL:{ablation}"
    if ablation == "R1_TO_R0":
        return replace(cfg, relation="R0", ablation_of=tag)
    if ablation == "SET_TO_MEAN":
        return replace(cfg, pooling="MEAN", ablation_of=tag)
    if ablation == "MIX_TO_GAUSS":
        return replace(cfg, corruption="GAUSS", recipe_override=None, ablation_of=tag)
    if ablation == "PAIR_REMOVED_RENORMALIZED":
        w = {k: v for k, v in cfg.recipe_weights().items() if k != "PAIR"}
        if not w:
            raise ValueError("nothing left after removing PAIR")
        tot = sum(w.values())
        return replace(cfg, recipe_override=tuple((k, v / tot) for k, v in w.items()), ablation_of=tag)
    if ablation == "RANKING_TERM_REMOVED":
        return replace(cfg, rank_weight=0.0, ablation_of=tag)
    if ablation == "GEOMETRY_TERM_REMOVED":
        return replace(cfg, geometry_weight=0.0, ablation_of=tag)
    if ablation == "OUTGOING_READOUT_REMOVED":
        return replace(cfg, readouts=tuple(r for r in cfg.readouts if r != "out"), ablation_of=tag)
    if ablation == "GATE_TO_CONCAT":
        return replace(cfg, fusion="CONCAT", ablation_of=tag)
    raise ValueError(f"unregistered ablation {ablation}")


def applicable(cfg: CellConfig, ablation: str) -> Tuple[bool, Optional[str]]:
    """Review F09: an ablation applies only when the parent actually has the component it removes; otherwise the refit
    would be an identity control (same model, new seed), and its difference must not be read as that component's
    contribution."""
    if ablation == "R1_TO_R0":
        return (cfg.relation == "R1", None if cfg.relation == "R1" else "parent is R0 (no relation conditioning)")
    if ablation == "SET_TO_MEAN":
        return (cfg.pooling == "SET", None if cfg.pooling == "SET" else "parent pools by MEAN")
    if ablation == "MIX_TO_GAUSS":
        return (cfg.corruption == "MIX", None if cfg.corruption == "MIX" else f"parent recipe is {cfg.corruption}")
    if ablation == "PAIR_REMOVED_RENORMALIZED":
        ok = "PAIR" in cfg.recipe_weights() and len(cfg.recipe_weights()) > 1
        return (ok, None if ok else "parent recipe has no removable PAIR component")
    if ablation == "RANKING_TERM_REMOVED":
        ok = cfg.objective in ("L1", "L2") and cfg.rank_weight > 0
        return (ok, None if ok else f"parent objective {cfg.objective} has no ranking term")
    if ablation == "GEOMETRY_TERM_REMOVED":
        ok = cfg.objective == "L2" and cfg.geometry_weight > 0
        return (ok, None if ok else f"parent objective {cfg.objective} has no geometry term")
    if ablation == "OUTGOING_READOUT_REMOVED":
        return ("out" in cfg.readouts, None if "out" in cfg.readouts else "parent has no outgoing readout")
    if ablation == "GATE_TO_CONCAT":
        return (cfg.fusion == "GATE", None if cfg.fusion == "GATE" else "parent fuses by CONCAT")
    raise ValueError(f"unregistered ablation {ablation}")


def applicability(cfg: CellConfig) -> Dict[str, Dict[str, Any]]:
    return {a: {"applicable": ok, "reason": why} for a in ABLATIONS for ok, why in [applicable(cfg, a)]}


def ablation_set(cfg: CellConfig) -> Dict[str, CellConfig]:
    return {a: apply_ablation(cfg, a) for a in ABLATIONS if applicable(cfg, a)[0]}
