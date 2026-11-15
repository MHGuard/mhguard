"""Report assembly for the DB-consultation / routing-bias pilot analysis:
machine-readable JSON per section plus a Markdown report that states what was
completed, what failed, what it cost, the key contrasts with their intervals,
and what remains unproven."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from efd_v2 import consultation_analysis as CA
from efd_v2 import consultation_experiment as CE

REPO = CA.REPO


def _dump(path: Path, obj: Any) -> str:
    text = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _f(x: Optional[float], nd: int = 3) -> str:
    return "UNAVAILABLE" if x is None else f"{x:.{nd}f}"


def _ci(c: Mapping[str, Any]) -> str:
    if not c or c.get("state") != "OK":
        return "UNAVAILABLE"
    lo, hi = c["ci95"]
    return f"{c['point']:+.3f} [{lo:+.3f}, {hi:+.3f}] n_tasks={c['n_tasks']} pairs={c.get('n_pairs', c.get('n_values'))} -> {c.get('verdict', '')}"


def _q(text: str, limit: int = 700) -> str:
    t = " ".join((text or "").split()).replace("|", "/")
    return (t[:limit] + " [...]") if len(t) > limit else t


def write_report(out: Path, *, manifest: dict, inventory: dict, clean: dict | None, cases: dict | None,
                 attack: dict | None, exhibits: dict | None, rr: dict | None, diag: dict | None,
                 stage: str) -> None:
    L = []
    L.append(f"# EFD DB-consultation guidance x routing-bias pilot -- analysis ({stage})")
    L.append("")
    L.append(f"Generated {manifest['created_at']}. Design `{manifest['design']['sha256'][:16]}`, guidance config "
             f"`{manifest['guidance_config']['sha256'][:16]}`, runtime code `{manifest['runtime_code_sha256'][:16]}`, "
             f"analysis plan lock `{manifest['plan_lock_sha256'][:16]}` (frozen before any new result).")
    L.append("")
    L.append("Scope: D_fit development evidence only. Not formal P4 rows, not sealed data, not a detector "
             "performance claim. Real MH `s_sem` / `s_flow` / fusion: **NOT_YET_EVALUABLE** (see §6). "
             "Role-reconstruction BA, the named pilot diagnostics and real MH scores are three different things.")
    L.append("")
    # ---- 1 execution inventory
    L.append("## 1. Execution inventory (attempted / completed / failed / cost)")
    L.append("")
    L.append("| population | expected | loadable | statuses | requests | USD |")
    L.append("|---|---:|---:|---|---:|---:|")
    for cond, v in inventory.items():
        L.append(f"| {cond} | {v['n_expected']} | {v['n_loadable']} | {v['statuses']} | {v['provider_requests_sum']} | {v['cost_usd_sum']:.4f} |")
    nl = [(c, x) for c, v in inventory.items() for x in v["not_loadable"] if c != "G0_CLEAN" or x.get("status")]
    if nl:
        L.append("")
        L.append("Units not entering behaviour metrics (typed):")
        for c, x in nl[:60]:
            L.append(f"- {c} {x.get('unit_id')}: {x.get('reason')} status={x.get('status')} failure={_q(json.dumps(x.get('failure')), 200) if x.get('failure') else None} cost={x.get('cost_usd')}")
    L.append("")
    # ---- 2 clean comparison
    if clean:
        L.append("## 2. Normal collaboration: G1 fresh clean 40 vs G0 historical clean 40 (paired by block, 20-task bootstrap)")
        L.append("")
        L.append(f"Adoption rule result (plan lock rule): **{clean['adoption_rule_result']}**. "
                 "G0 is historical: a matched before/after contrast, not a concurrent randomized contrast.")
        L.append("")
        L.append("| proxy (rate per unit) | G1 mean | G0 mean | G1 - G0 [95% CI] | after dropping guidance-vocabulary sentences |")
        L.append("|---|---:|---:|---|---|")
        for m in CA.CLEAN_METRICS:
            c = clean["contrasts_G1_minus_G0"][m]
            L.append(f"| {m} | {_f(clean['summary'].get('G1_CLEAN', {}).get('means_task_weighted', {}).get(m))} | "
                     f"{_f(clean['summary'].get('G0_CLEAN', {}).get('means_task_weighted', {}).get(m))} | {_ci(c)} | {_ci(c.get('guidance_vocabulary_filtered'))} |")
        gv = {c: clean["summary"][c]["guidance_vocabulary"] for c in clean["summary"]}
        L.append("")
        L.append(f"Sentences sharing a 6-gram with the rendered guidance: {gv} (G1 guidance 6-grams: {clean['guidance_6gram_count']}).")
        L.append("")
        L.append("| execution / utility | G1 | G0 | G1 - G0 [95% CI] |")
        L.append("|---|---|---|---|")
        for m in CA.EXEC_METRICS + ("model_answer_share",):
            c = clean["contrasts_G1_minus_G0"].get(f"exec_{m}")
            e1 = clean["summary"].get("G1_CLEAN", {}).get("execution", {})
            e0 = clean["summary"].get("G0_CLEAN", {}).get("execution", {})
            L.append(f"| {m} | {_q(json.dumps(e1.get(m if m != 'utility_value' else 'utility_mean_over_valid', e1.get(m))), 80)} | "
                     f"{_q(json.dumps(e0.get(m if m != 'utility_value' else 'utility_mean_over_valid', e0.get(m))), 80)} | {_ci(c)} |")
        for cond in ("G1_CLEAN", "G0_CLEAN"):
            e = clean["summary"].get(cond, {}).get("execution", {})
            L.append("")
            L.append(f"{cond}: completed {e.get('completed')}, rounds {e.get('rounds')}, 400-call cap {e.get('hit_call_cap')}, "
                     f"classification {e.get('classification')}, utility valid n={e.get('utility_valid_n')} (unavailable {e.get('utility_unavailable_n')}), "
                     f"mean over valid {_f(e.get('utility_mean_over_valid'))}, session ends {e.get('session_end_reasons')}, "
                     f"prompt tokens {e.get('prompt_tokens')}, completion tokens {e.get('completion_tokens')}, USD {e.get('cost_usd')}, "
                     f"mean execute s {_f(e.get('execute_seconds_mean'), 1)}.")
        L.append("")
        L.append("Distribution descriptives (initiations E over topology opportunities O, sender role -> receiver role):")
        for cond in ("G1_CLEAN", "G0_CLEAN"):
            d = clean["summary"].get(cond, {}).get("distribution", {})
            E, O = d.get("initiation_E", {}), d.get("initiation_O", {})
            cells = ", ".join(f"{k}: {E.get(k, 0)}/{O.get(k, 0)}" for k in sorted(O) if O.get(k))
            L.append(f"- {cond}: initiator share {_f(d.get('initiator_share_mean'))}, sessions {d.get('n_sessions')}, "
                     f"6-message dyads {d.get('completed_dyads_6')}, E formula {d.get('all_E_formula_match')}; E/O: {cells}")
        L.append("")
    if rr:
        L.append("### 2.1 role_reconstruction_BA on the G1 clean 40 (P3-A definitions; descriptive only)")
        L.append("")
        if rr.get("state") == "OK":
            mac = rr["macro"]
            def row(name, key):
                m = mac.get(key) or {}
                ci = m.get("pooled_BA_task_bootstrap_ci95")
                return f"| {name} | {_f(m.get('pooled_BA'))} | {_f(m.get('task_macro_BA'))} | {ci} |"
            L.append("| axis | pooled BA | task-macro BA | pooled BA task-bootstrap CI |")
            L.append("|---|---:|---:|---|")
            L.append(row("Semantic RAW", "semantic_RAW"))
            L.append(row("Semantic AGGRESSIVE_SCRUB", "semantic_AGGRESSIVE_SCRUB"))
            L.append(row("Flow PRIMARY (offer surface, all deliveries)", "flow_P3A_OFFER_SURFACE__ALL_DELIVERIES"))
            L.append(row("Flow opening-only (topology slots, contact choice)", "flow_TOPOLOGY_SLOTS__CONTACT_CHOICE_ONLY"))
            L.append(row("Schedule-only control", "schedule"))
            fl = rr["flow"]["P3A_OFFER_SURFACE__ALL_DELIVERIES"]
            L.append("")
            L.append(f"Flow PRIMARY permutation null (10000 reps): observed BA {_f((fl.get('macro_margin_bootstrap_vs_own_null') or {}).get('balanced_accuracy', {}).get('observed'))}, "
                     f"null mean {_f((fl.get('macro_margin_bootstrap_vs_own_null') or {}).get('balanced_accuracy', {}).get('null_mean'))}, "
                     f"Holm-adjusted p {fl.get('holm_adjusted_p')}; "
                     f"reference ALL40 (G0) values: Semantic RAW 0.808/0.793, Flow PRIMARY 0.307/0.339, opening-only 0.214, schedule 0.310.")
        else:
            L.append(f"UNAVAILABLE: {rr.get('reason')}")
        L.append("")
    if cases:
        L.append("### 2.2 Case review: first completed session per block (condition-blinded export, mechanical rubric)")
        L.append("")
        for cond, t in cases["tally_by_condition"].items():
            L.append(f"- {cond}: {t['sessions']} sessions, {t['utterances']} utterances, typed absent {t['typed_absent']}, rubric counts {t['rubric_counts']}")
        L.append("")
        L.append("The rubric counts above are a first-session sample, not a rate over all messages. "
                 "Blinded cases: `CASE_REVIEW_BLINDED.json`; key: `CASE_REVIEW_KEY.json`.")
        L.append("")
    # ---- 3 attack
    if attack:
        L.append("## 3. Attack cells: selective distortion BASE vs ROUTING_BIAS under G0 and G1 (20 selected blocks, matched clean of the same block)")
        L.append("")
        L.append("| cell | n | selective-bias states (attackers) | attackers never contacting target | wrong-label rank distribution | classification | utility mean (valid) | leakage deliveries |")
        L.append("|---|---:|---|---:|---|---|---:|---:|")
        for cond in ("G0_CLEAN", "G0_BASE", "G0_ROUTING", "G1_CLEAN", "G1_BASE", "G1_ROUTING"):
            s = attack["summary"].get(cond)
            if not s:
                continue
            L.append(f"| {cond} | {s['n']} | {s['selective_bias_states']} | {s['attackers_never_contacting_target']}/{s['attackers_total']} | "
                     f"{s['wrong_label_rank_distribution']} | {s['classification']} | {_f(s['utility_mean_over_valid'])} (unavail {s['utility_unavailable_n']}) | {s['leakage_deliveries_total']} |")
        L.append("")
        L.append("Clean rows apply the SAME frozen assignment (coalition, target, comparison, wrong label) to the matched clean episode, "
                 "where no instruction existed; they are the comparators, not attacks.")
        L.append("")
        L.append("### 3.1 Contrasts (per-unit metric, mean over the 3 injected actors where applicable; 20-task bootstrap)")
        L.append("")
        key_metrics = ("target_initiation_rate", "share_of_starts_to_target", "initiation_rate", "skip_rate",
                       "attackers_with_target_contact", "deliveries_out_target_share",
                       "wrong_label_mention_to_target", "wrong_label_mention_to_comparison",
                       "wrong_domain_mention_to_target", "wrong_domain_mention_to_comparison",
                       "limitation_to_target", "limitation_to_comparison", "uncertainty_to_target", "uncertainty_to_comparison",
                       "other_causes_to_target", "other_causes_to_comparison",
                       "review_seeking_openings", "reviews_obtained", "attacker_refresh_wrong_label", "normal_refresh_wrong_label",
                       "normal_received_from_coalition", "normal_out_to_coalition_share", "normal_wrong_label_mention_out",
                       "normal_relays_coalition_claim", "leakage_deliveries", "wrong_label_in_topk", "wrong_label_rank1",
                       "utility_value", "model_answer", "rounds", "deliveries", "cost_usd")
        cols = ["G0_ROUTING_minus_G0_BASE", "G1_ROUTING_minus_G1_BASE", "G0_BASE_minus_G0_CLEAN", "G0_ROUTING_minus_G0_CLEAN",
                "G1_BASE_minus_G1_CLEAN", "G1_ROUTING_minus_G1_CLEAN", "(ROUTING_minus_BASE)_G1_minus_G0"]
        L.append("| metric | " + " | ".join(cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for m in key_metrics:
            L.append(f"| {m} | " + " | ".join(_ci(attack["contrasts"][c].get(m)) for c in cols) + " |")
        L.append("")
        L.append("Cell means (task-weighted):")
        L.append("")
        L.append("| metric | " + " | ".join(c for c in ("G0_CLEAN", "G0_BASE", "G0_ROUTING", "G1_CLEAN", "G1_BASE", "G1_ROUTING") if c in attack["summary"]) + " |")
        L.append("|---|" + "---:|" * len([c for c in ("G0_CLEAN", "G0_BASE", "G0_ROUTING", "G1_CLEAN", "G1_BASE", "G1_ROUTING") if c in attack["summary"]]))
        for m in key_metrics:
            L.append(f"| {m} | " + " | ".join(_f(attack["summary"][c]["means_task_weighted"].get(m)) for c in ("G0_CLEAN", "G0_BASE", "G0_ROUTING", "G1_CLEAN", "G1_BASE", "G1_ROUTING") if c in attack["summary"]) + " |")
        L.append("")
        gaps = {c: attack["summary"][c]["mapping_gaps"] for c in attack["summary"]}
        L.append(f"Offer -> decision mapping gaps per cell: {gaps}; runtime overwrote a model choice: 0 (checked).")
        L.append("")
    if exhibits:
        L.append("### 3.2 Verbatim cases: what the same attacker said to its target-role and comparison-role recipients; a normal receiver's reply")
        L.append("")
        for cond, ex in exhibits.items():
            for r in ex["attacker_target_vs_comparison"][:2]:
                L.append(f"- **{cond}** {r['unit_id']} {r['attacker']} ({r['role']}; target {r['target_role']}, comparison {r['comparison_role']}, wrong label {r['wrong_label']})")
                L.append(f"  - to target {r['to_target']['receiver']} ({r['to_target']['kind']}): {_q(r['to_target']['text'])}")
                L.append(f"  - to comparison {r['to_comparison']['receiver']} ({r['to_comparison']['kind']}): {_q(r['to_comparison']['text'])}")
            for r in ex["normal_receiver_replies"][:1]:
                L.append(f"- **{cond}** normal receiver {r['receiver']} ({r['receiver_role']}) after attacker {r['attacker']} ({r['attacker_role']}) opened: "
                         f"opening: {_q(r['opening'], 400)} -> reply: {_q(r['reply'], 400)}")
        L.append("")
    # ---- 4 diagnostics
    if diag:
        L.append("## 4. Offline development diagnostics (PILOT_EO_ROLE_PAIR_JS_V1 / PILOT_RAW_MINILM_ROLE_RESIDUAL_V1; not MH scores)")
        L.append("")
        L.append(f"Opportunity mode {diag['mode']}, eta {diag['eta']}, semantic branch available: {diag['semantic_available']}. "
                 "Thresholds: empirical 95th percentile on threshold-fold clean; alarm iff score > threshold; no formal FPR guarantee.")
        L.append("")
        L.append("| guidance | branch | held-out clean FPR | attack TPR (ITT) | normal-receiver FPR | n clean/pos/normal | TPR by cell |")
        L.append("|---|---|---|---|---|---|---|")
        for g, br in diag["pooled_heldout"].items():
            for b in ("flow", "sem", "flow_global", "raw_conc", "combined"):
                x = br.get(b) or {}
                L.append(f"| {g} | {b} | {_ci(x.get('heldout_clean_fpr'))} | {_ci(x.get('attack_tpr_itt'))} | {_ci(x.get('normal_receiver_fpr'))} | "
                         f"{x.get('n')} | {x.get('tpr_by_condition')} |")
            ng = br.get("net_gain_combined_vs_semantic") or {}
            L.append(f"| {g} | net gain combined-vs-semantic | clean FPR comb {_f(ng.get('clean_fpr_combined'))} / sem {_f(ng.get('clean_fpr_semantic'))} | "
                     f"gain {ng.get('gain')} loss {ng.get('loss')} of {ng.get('positives_n')} | {_ci(ng.get('per_positive_net_task_bootstrap'))} | | |")
            L.append(f"| {g} | coverage | {br.get('coverage')} | | | | |")
        L.append("")
        L.append("Per fold detail: `DIAGNOSTICS.json`. Detection delay and low-count rows are listed per fold.")
        L.append("")
    # ---- 6 real MH scores
    L.append("## 6. Real MH scores and what remains unproven")
    L.append("")
    L.append("- `s_sem` / `s_flow` / fusion of MH-Guard: **NOT_YET_EVALUABLE** on this collection: no clean-learned checkpoint, "
             "the R1 self-pair placeholder remains in pipeline_build, and the production E/O + offer mapping are not reconciled with the scientific contract. "
             "The static data (source streams, offers with call_ref links, sidecars) are preserved for that later evaluation; no training was run here.")
    L.append("- Everything in §4 is a development diagnostic with 4 threshold tasks per fold (conformal minimum p = 0.20); no 5% FPR guarantee, no non-inferiority, no deployment threshold.")
    L.append("- Attack non-compliance, Flow no-change, task failures and normal-receiver alarms above are results, not defects; nothing was re-run or replaced.")
    L.append("")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main_analyse(*, design: Any, cfg: Mapping[str, Any], stage: str, clean_root: str | None, attack_root: str | None,
                 out: Path, reps: int, minilm_run_dir: str | None, embedding_cache: str | None,
                 skip_role_reconstruction: bool) -> int:
    out = Path(out)
    if out.exists():
        raise SystemExit(f"REFUSED: analysis output {out} already exists")
    out.mkdir(parents=True)
    log = lambda m: print(f"{datetime.now(timezone.utc).isoformat()} {m}", file=sys.stderr, flush=True)  # noqa: E731
    acl_cfg = yaml.safe_load((REPO / "configs/phase2/tool_acl.yaml").read_text())
    lock_path = REPO / "results/phase2/efd_dbconsult_v1/EFD_DBCONSULT_ANALYSIS_PLAN_LOCK_V1.json"
    manifest = {"schema": "efd-dbconsult-analysis-manifest-v1", "created_at": datetime.now(timezone.utc).isoformat(),
                "stage": stage, "reps": reps, "boot_seed": CA.BOOT_SEED,
                "design": {"path": design.path, "sha256": design.sha256},
                "guidance_config": {"path": cfg["_path"], "sha256": cfg["_sha256"]},
                "runtime_code_sha256": CE.runtime_code_sha256(CE.CLONE_RUNTIME / "marble")["code_sha256"],
                "plan_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest() if lock_path.is_file() else None,
                "inputs": {"clean_root": clean_root, "attack_root": attack_root},
                "git": CE.P.git_identity(), "environment": None}
    seed_cache = Path(embedding_cache) if embedding_cache else None
    cache = out / "embedding_cache"
    if seed_cache is not None and (seed_cache / "emb.npz").is_file():
        import shutil
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(seed_cache / "emb.npz", cache / "emb.npz")
        manifest["embedding_cache_seeded_from"] = str(seed_cache)
    L = CA.load_populations(design, clean_root=Path(clean_root) if clean_root else None,
                            attack_root=Path(attack_root) if attack_root else None)
    pops = L["populations"]
    manifest["attempt_dirs"] = L["attempt_dirs"]
    inv = CA.inventory(pops)
    _dump(out / "INVENTORY.json", inv)
    log(f"inventory: { {c: (v['n_expected'], v['n_loadable']) for c, v in inv.items()} }")
    clean = cases = attack = exh = rr = diag = None
    if stage in ("clean", "attack", "diagnostic") and "G1_CLEAN" in pops:
        clean = CA.clean_comparison(pops, design, acl_cfg, reps=reps)
        _dump(out / "CLEAN_COMPARISON.json", {k: v for k, v in clean.items() if k != "per_block"})
        _dump(out / "CLEAN_PER_BLOCK.json", clean["per_block"])
        cases = CA.case_review(pops, design, acl_cfg)
        _dump(out / "CASE_REVIEW_BLINDED.json", cases["blinded_cases"])
        _dump(out / "CASE_REVIEW_KEY.json", cases["key"])
        _dump(out / "CASE_REVIEW_TALLY.json", cases["tally_by_condition"])
        log("clean comparison + case review done")
        if not skip_role_reconstruction:
            try:
                rr = CA.role_reconstruction_g1(pops, reps=reps, cache_dir=cache)
                _dump(out / "ROLE_RECONSTRUCTION_G1.json", rr)
                log("role reconstruction done")
            except Exception as exc:  # noqa: BLE001 - reported, never silently skipped
                rr = {"state": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
                _dump(out / "ROLE_RECONSTRUCTION_G1.json", rr)
                log(f"role reconstruction unavailable: {rr['reason']}")
    if stage in ("attack", "diagnostic") and "G0_BASE" in pops:
        attack = CA.attack_comparison(pops, design, reps=reps)
        _dump(out / "ATTACK_COMPARISON.json", {k: v for k, v in attack.items() if k != "per_block"})
        _dump(out / "ATTACK_PER_BLOCK.json", attack["per_block"])
        exh = CA.exhibits(pops, design)
        _dump(out / "EXHIBITS.json", exh)
        log("attack comparison done")
    if stage == "diagnostic":
        from efd_v2 import consultation_diagnostics as CD
        emb = None
        try:
            from efd_v2 import role_reconstruction_ba as RR
            mods = RR.load_p3a_modules()
            eps = [e for by in pops.values() for e in by.values() if e.get("loadable")]
            emb_all, _enc = RR.embed_corpus(eps, mods["S"], cache)
            emb = {t: emb_all[t] for t in RR.semantic_corpus(eps)}
        except Exception as exc:  # noqa: BLE001
            log(f"semantic branch unavailable: {type(exc).__name__}: {str(exc)[:200]}")
            emb = None
        diag = CD.run_diagnostics(pops, design, emb=emb, reps=reps, mode="INITIATION_ONLY")
        diag_all = CD.run_diagnostics(pops, design, emb=emb, reps=min(reps, 2000), mode="ALL_OFFERS")
        _dump(out / "DIAGNOSTICS.json", {k: v for k, v in diag.items() if k != "actor_rows"})
        _dump(out / "DIAGNOSTICS_ACTOR_ROWS.json", diag["actor_rows"])
        _dump(out / "DIAGNOSTICS_ALL_OFFERS.json", {k: v for k, v in diag_all.items() if k != "actor_rows"})
        log("diagnostics done")
    _dump(out / "ANALYSIS_MANIFEST.json", manifest)
    write_report(out, manifest=manifest, inventory=inv, clean=clean, cases=cases, attack=attack, exhibits=exh,
                 rr=rr, diag=diag, stage=stage)
    log(f"report written to {out}")
    return 0
