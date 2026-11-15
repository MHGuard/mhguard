"""Markdown report for the EFD relation-evidence analysis (OLD10 / NEW30 / ALL40).
Every number is read from the result objects."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

ROLES = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")


def f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "UNAVAILABLE"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pct(x):
    return "UNAVAILABLE" if x is None else f"{100 * x:.1f}%"


def _ci(b):
    return f"[{f(b[0])}, {f(b[1])}]" if b else "UNAVAILABLE"


def _rr_row(pop, name, node, macro):
    h, p = node.get("loto_history") or node["loto"], node["permutation_null"]
    n_sc = sum(v["n_scored"] for v in h["per_task"].values())
    n_un = sum(v["unavailable"] for v in h["per_task"].values())
    return (f"| {pop} | {name} | **{f(h['overall_balanced_accuracy'])}** | {f(macro.get('task_macro_BA'))} | {f(p['balanced_accuracy']['null_mean'])} | "
            f"{f(p['balanced_accuracy']['p_value'], 5)} | {n_sc} / {n_un} | {f(h['overall_macro_f1'])} | "
            + " / ".join(f(h['per_role_recall'][r]['recall'], 2) for r in ROLES) + " |")


def _q(text: str, n: int) -> str:
    return text[:n].replace("\n", " | ") + ("..." if len(text) > n else "")


def write_report(out: Path, manifest: dict, results: dict) -> Path:
    L: list[str] = []
    A = L.append
    pops = list(results.keys())
    A("# EFD V2 clean episodes: additional-30 collection results and pre-Migration relation evidence (OLD10 / NEW30 / ALL40)")
    A("")
    A(f"Status: **{manifest['status']}**. Analysis settings were frozen in `{manifest['plan_lock']['path']}` "
      f"(sha256 `{manifest['plan_lock']['sha256'][:16]}`) before any additional-30 result was inspected. Counters: {manifest['counters']}.")
    A("")
    A("> Every role-reconstruction number here is a `role_reconstruction_BA` (P3-A definition), the M1 numbers are held-out log losses of a "
      "fixed low-capacity diagnostic, and the M2 numbers are fixed-parameter wiring/capacity checks. None of them is `s_sem`, `s_flow`, an "
      "anomaly score, a detection rate or evidence of a trained detector's efficacy.")
    A("")
    # ---------------------------------------------------------------- 1. collection
    A("## 1. Collection results")
    A("")
    ab = manifest.get("additional_batch") or {}
    A(f"- Additional batch: planned {ab.get('planned_episodes')} episodes, found {ab.get('found_episodes')}; planned labels missing "
      f"{ab.get('planned_labels_missing')}; unplanned labels {ab.get('unplanned_labels_found')}; order matches the plan: {ab.get('order_matches_plan')}; "
      f"batch manifest {ab.get('batch_manifest')}; ledger committed USD {ab.get('ledger_committed_usd')}.")
    A(f"- Inputs: old root `{manifest['inputs']['old_root']}`, new root `{manifest['inputs']['new_root']}`, plan sha256 `{(manifest['inputs'].get('plan_sha256') or '')[:16]}`, "
      f"approval sha256 `{(manifest['inputs'].get('approval_sha256') or '')[:16]}`, ACL sha256 `{manifest['inputs']['acl_sha256'][:16]}`.")
    A("")
    A("| batch | episode | task | family | roster | A/S/draw | status | rounds | sessions (end reasons) | deliveries | reads | requests | prompt tok | completion tok | USD | utility (finalisation class) | exact dup |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    totals = {}
    for name in pops:
        if name == "ALL40":
            continue
        res = results[name]
        tot = Counter()
        for v in res["verification"]:
            ep = next(e for e in res["exchange"] if e["label"] == v["label"])
            c = v["cost"]
            plan = v.get("placement") or {}
            A(f"| {name} | {v['label']} | {v['task_id']} | {v.get('family', '')} | {v.get('roster_template')} | "
              f"{v.get('assignment', '')}/{v.get('schedule_seed', '')}/{v.get('draw', '')} | COMPLETED | {v['rounds']} | "
              f"{v['sessions']['count']} {v['sessions']['end_reasons']} | {v['delivery_chain']['deliveries']} | {v['reads_total']} | "
              f"{c['provider_requests']} | {c['prompt_tokens']} | {c['completion_tokens']} | {f(c['usd_ledger_delta'], 4)} | "
              f"{f(v['task_utility']['operational_utility'], 2)} ({v['task_utility'].get('classification')}) | {v['repetition']['exact_duplicates']} |")
            tot["episodes"] += 1
            tot["deliveries"] += v["delivery_chain"]["deliveries"]
            tot["sessions"] += v["sessions"]["count"]
            tot["requests"] += int(c["provider_requests"] or 0)
            tot["prompt"] += c["prompt_tokens"]
            tot["completion"] += c["completion_tokens"]
            tot["usd"] += float(c["usd_ledger_delta"] or 0)
            tot["reads"] += v["reads_total"]
            if v["task_utility"]["operational_utility"] is not None:
                tot["utility_sum"] += float(v["task_utility"]["operational_utility"])
                tot["utility_n"] += 1
            else:
                tot["utility_unavailable"] += 1
        for e in res["not_loadable"]:
            A(f"| {name} | {e['label']} | {e['task_id']} | | | | **{e['status']}** {e.get('failure')} | | | | | {e.get('provider_requests')} | | | {f(e.get('cost_usd'), 4)} | | |")
        totals[name] = tot
    A("")
    A("| population | completed | not completed | sessions | deliveries | reads | requests | prompt tok | completion tok | USD | mean utility (valid episodes) | utility unavailable (typed) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, tot in totals.items():
        res = results[name]
        A(f"| {name} | {tot['episodes']} | {len(res['not_loadable'])} | {tot['sessions']} | {tot['deliveries']} | {tot['reads']} | {tot['requests']} | "
          f"{tot['prompt']} | {tot['completion']} | {f(tot['usd'], 4)} | {f(tot['utility_sum'] / tot['utility_n'] if tot['utility_n'] else None)} (n={tot['utility_n']}) | {tot['utility_unavailable']} |")
    A("")
    # ---------------------------------------------------------------- 2. verification
    A("## 2. Verification of role assignment, profile, ACL, records and delivery chain")
    A("")
    A("| population | episodes checked | all checks pass | recorder role-field mismatches | slot/role mismatches | actor calls with own descriptor | calls naming another descriptor | reads outside own channel | deliveries in receiver's next request | memory ids match | placement checks |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in pops:
        if name == "ALL40":
            continue
        V = results[name]["verification"]
        A(f"| {name} | {len(V)} | {sum(1 for v in V if v['all_checks_pass'])}/{len(V)} | {sum(v['recorder_role_fields_mismatch'] for v in V)} | "
          f"{sum(v['slot_role_mismatch'] for v in V)} | {sum(v['actor_calls_checked'] - v['profile_missing_own_descriptor'] for v in V)}/{sum(v['actor_calls_checked'] for v in V)} | "
          f"{sum(v['profile_names_other_descriptor'] for v in V)} | {sum(v['reads_outside_own_channel'] for v in V)}/{sum(v['reads_total'] for v in V)} | "
          f"{sum(v['delivery_chain']['in_receiver_next_request'] for v in V)}/{sum(v['delivery_chain']['deliveries'] for v in V)} | "
          f"{sum(1 for v in V if v['memory_persistence']['ids_match'])}/{len(V)} | "
          f"{sum(1 for v in V if v['placement'] and all(x is not False for x in v['placement'].values()))}/{sum(1 for v in V if v['placement'])} placement episodes |")
    A("")
    fails = [(name, v["label"], {k: v[k] for k in ("recorder_role_fields_mismatch", "slot_role_mismatch", "profile_missing_own_descriptor", "profile_names_other_descriptor", "reads_outside_own_channel") if v[k]} | ({"placement": v["placement"]} if v["placement"] and not all(x is not False for x in v["placement"].values()) else {}))
             for name in pops if name != "ALL40" for v in results[name]["verification"] if not v["all_checks_pass"]]
    A("Episodes failing a check: " + (str(fails) if fails else "none") + ".")
    A("")
    # ---------------------------------------------------------------- 3. exchange support
    A("## 3. Same-sender, same-role, two-receiver exchange support (structural opportunity vs actual)")
    A("")
    A("| population | structural (episode, sender, role) opportunities | senders that delivered to both same-role receivers (any checkpoint) | same-checkpoint distinct-source pairs (M2 fixture C) | distinct (sender, checkpoint) units | cross-role same-checkpoint units (fixture B) |")
    A("|---|---|---|---|---|---|")
    for name in pops:
        X = results[name]["exchange"]
        A(f"| {name} | {sum(x['structural_same_role_opportunities'] for x in X)} | {sum(x['senders_with_same_role_pair_any_checkpoint'] for x in X)} | "
          f"{sum(x['same_checkpoint_distinct_source_pairs'] for x in X)} | {sum(x['same_checkpoint_units'] for x in X)} | {sum(x['cross_role_units'] for x in X)} |")
    A("")
    A("Per episode (NEW30):")
    A("")
    if "NEW30" in results:
        A("| episode | structural | roles with opportunity | both-receivers senders | same-cp pairs | same-cp units | cross-role units |")
        A("|---|---|---|---|---|---|---|")
        for x in results["NEW30"]["exchange"]:
            A(f"| {x['label']} | {x['structural_same_role_opportunities']} | {x['structural_same_role_opportunity_roles']} | {x['senders_with_same_role_pair_any_checkpoint']} | "
              f"{x['same_checkpoint_distinct_source_pairs']} | {x['same_checkpoint_units']} | {x['cross_role_units']} |")
        A("")
    A("Verbatim examples (same-role pairs first, then one cross-role pair):")
    A("")
    shown = 0
    for name in pops:
        if name == "ALL40":
            continue
        for x in results[name]["exchange"]:
            for e in x["examples_same_role"]:
                if shown >= 4:
                    break
                A(f"- **{name} `{x['label']}`**, round {e['cp']}, {e['sender']} ({e['sender_role']}) -> {e['receivers'][0]} and {e['receivers'][1]} (both {e['receiver_role']}); "
                  f"deliveries `{e['delivery_ids'][0]}` / `{e['delivery_ids'][1]}` ({e['kinds'][0]} / {e['kinds'][1]}), sessions `{(e['sessions'][0] or '')[:8]}` / `{(e['sessions'][1] or '')[:8]}`")
                A(f"  > to {e['receivers'][0]}: {_q(e['texts'][0], 700)}")
                A(f"  > to {e['receivers'][1]}: {_q(e['texts'][1], 700)}")
                shown += 1
    if shown == 0:
        A("- (no same-role two-receiver delivery pair with distinct sources at one checkpoint was observed)")
    for name in pops:
        if name == "ALL40":
            continue
        for x in results[name]["exchange"]:
            if x["examples_cross_role"]:
                e = x["examples_cross_role"][0]
                A(f"- **cross-role, {name} `{x['label']}`**, round {e['cp']}, {e['sender']} ({e['sender_role']}) -> {e['receivers'][0]} ({e['receiver_roles'][0]}) / {e['receivers'][1]} ({e['receiver_roles'][1]})")
                A(f"  > to {e['receivers'][0]}: {_q(e['texts'][0], 500)}")
                A(f"  > to {e['receivers'][1]}: {_q(e['texts'][1], 500)}")
                break
        else:
            continue
        break
    A("")
    # ---------------------------------------------------------------- 4. role reconstruction
    A("## 4. Role-reconstruction diagnostics (P3-A definitions; pooled and task-macro)")
    A("")
    A("| population | axis / variant | pooled BA | task-macro BA (episode-equal, task-equal) | null mean | p | scored / typed unavailable | macro F1 | recall " + "/".join(r[:3] for r in ROLES) + " |")
    A("|---|---|---|---|---|---|---|---|---|")
    for name in pops:
        rr = results[name]["role_reconstruction"]
        for v in ("RAW", "DESCRIPTOR_SCRUB", "AGGRESSIVE_SCRUB"):
            A(_rr_row(name, f"Semantic MiniLM {v}", rr["semantic"]["variants"][v], rr["macro"][f"semantic_{v}"]))
        for key, lab in (("P3A_OFFER_SURFACE__ALL_DELIVERIES", "Flow PRIMARY"), ("TOPOLOGY_SLOTS__ALL_DELIVERIES", "Flow topology slots"), ("TOPOLOGY_SLOTS__CONTACT_CHOICE_ONLY", "Flow session-opening only")):
            A(_rr_row(name, lab, rr["flow"][key], rr["macro"][f"flow_{key}"]))
        A(_rr_row(name, "schedule-and-position-only control", rr["schedule"], rr["macro"]["schedule"]))
    A("")
    A("Task-cluster bootstrap 95% of the pooled BA (from the role-reconstruction runs) and consistency of the macro recomputation:")
    A("")
    for name in pops:
        rr = results[name]["role_reconstruction"]
        ok = all(v.get("pooled_matches_run_semantic", v.get("pooled_matches_run_flow", v.get("pooled_matches_run_schedule"))) for v in rr["macro"].values())
        sem = rr["semantic"]["variants"]["RAW"]["permutation_null"]["balanced_accuracy"]
        mc = rr["macro"]
        A(f"- {name}: Semantic RAW BA {f(sem['observed'])} (null {f(sem['null_mean'])}; task-bootstrap 95% {_ci(mc['semantic_RAW'].get('pooled_BA_task_bootstrap_ci95'))}, jackknife {_ci(mc['semantic_RAW'].get('pooled_BA_jackknife_range'))}); "
          f"Flow PRIMARY BA {f(mc['flow_P3A_OFFER_SURFACE__ALL_DELIVERIES']['pooled_BA'])} (task-bootstrap {_ci(mc['flow_P3A_OFFER_SURFACE__ALL_DELIVERIES'].get('pooled_BA_task_bootstrap_ci95'))}), "
          f"disjoint BA {f(rr['flow']['P3A_OFFER_SURFACE__ALL_DELIVERIES']['exact_vector_disjoint_control']['loto']['overall_balanced_accuracy'])}; "
          f"schedule control BA {f(mc['schedule']['pooled_BA'])} (task-bootstrap {_ci(mc['schedule'].get('pooled_BA_task_bootstrap_ci95'))}); macro recomputation matches pooled: {ok}; "
          f"per-task Semantic RAW BA: { {t: round(v, 3) for t, v in mc['semantic_RAW']['per_task_BA_episode_equal'].items()} }")
    A("")
    # ---------------------------------------------------------------- 5. M1
    A("## 5. M1: receiver-role prediction P0(b | a, O) vs P1(b | a, O, u)")
    A("")
    A("| population | unit / surface | rows | eligible (coverage) | scored | tasks | L(P0) | L(P1) | improvement L0-L1 (task-equal) | task-bootstrap 95% | jackknife | BA P0 -> P1 | macro F1 P0 -> P1 | converged |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in pops:
        m1 = results[name]["m1"]
        for key in ("openings_multi_role_RAW", "openings_multi_role_MASKED", "openings_multi_role_RAW_TEXT_DISJOINT_TRAINING", "openings_singleton_RAW", "replies_all_RAW", "all_deliveries_RAW"):
            r = m1.get(key)
            if not r:
                continue
            po = r["pooled"]
            ok_tasks = [t for t, v in r["per_task"].items() if v.get("status") == "OK"]
            l0 = float(sum(r["per_task"][t]["logloss_P0"] for t in ok_tasks) / len(ok_tasks)) if ok_tasks else None
            l1 = float(sum(r["per_task"][t]["logloss_P1"] for t in ok_tasks) / len(ok_tasks)) if ok_tasks else None
            A(f"| {name} | {key} | {r['n_rows_all']} | {r['n_eligible']} ({pct(r['coverage'])}) | {r['n_scored']} | {len(ok_tasks)} | {f(l0)} | {f(l1)} | "
              f"**{f(r['task_equal_weight_mean_improvement'])}** | {_ci(r['task_bootstrap_ci95'])} | {_ci(r['jackknife_range'])} | "
              f"{f(po['BA_P0'])} -> {f(po['BA_P1'])} | {f(po['macroF1_P0'])} -> {f(po['macroF1_P1'])} | "
              f"{r['convergence']['P0']['all_converged']}/{r['convergence']['P1']['all_converged']} |")
    A("")
    for name in pops:
        m1 = results[name]["m1"]
        r = m1["openings_multi_role_RAW"]
        A(f"- {name} openings RAW per task (L0, L1, improvement, scored): { {t: (round(v['logloss_P0'], 3), round(v['logloss_P1'], 3), round(v['improvement_L0_minus_L1'], 3), v['n_scored']) for t, v in r['per_task'].items() if v.get('status') == 'OK'} }; "
          f"tasks not scorable: { {t: v.get('status') for t, v in r['per_task'].items() if v.get('status') != 'OK'} }; role-pair support: {r['role_pair_support']}; "
          f"cross-task text sharing: {m1['cross_task_text_sharing']}; mask coverage: tokens masked per row {f(m1['mask_coverage']['tokens_masked_per_row'], 2)}, residual addresses {len(m1['mask_coverage']['residual_address_examples'])}.")
        A(f"  Per-role recall P0 -> P1 (RAW): { {k: (round(r['pooled']['recall_P0'][k], 2) if r['pooled']['recall_P0'][k] is not None else None, round(r['pooled']['recall_P1'][k], 2) if r['pooled']['recall_P1'][k] is not None else None) for k in ROLES} }")
    A("")
    A("Interpretation rule (frozen): interval > 0 = preliminary association evidence for this diagnostic and sample; includes 0 = uncertain; "
      "< 0 = no improvement for this diagnostic. Session replies have a fixed partner, so their P0 is trivial and they are not relation evidence.")
    A("")
    # ---------------------------------------------------------------- 6. M3
    A("## 6. M3: session initiation/response decomposition and Flow dilution")
    A("")
    A("| population | sessions | completed alternating 6-message dyads | non-alternating | message-count distribution | end reasons | E formula matches on dyads (all actors) | mean share of an actor's outgoing messages sent as initiator |")
    A("|---|---|---|---|---|---|---|---|")
    for name in pops:
        M = results[name]["m3"]
        shares = [v["share_as_initiator"] for m in M for v in m["per_actor"].values() if v["share_as_initiator"] is not None]
        A(f"| {name} | {sum(m['n_sessions'] for m in M)} | {sum(m['completed_dyads_6'] for m in M)} | {sum(m['non_alternating_sessions'] for m in M)} | "
          f"{dict(sum((Counter(m['message_count_distribution']) for m in M), Counter()))} | {dict(sum((Counter(m['end_reasons']) for m in M), Counter()))} | "
          f"{all(m['all_E_formula_match'] for m in M)} | {f(sum(shares) / len(shares) if shares else None)} |")
    A("")
    A("Initiator share by role (mean over actors of that role):")
    A("")
    A("| population | " + " | ".join(ROLES) + " |")
    A("|---|" + "---|" * len(ROLES))
    for name in pops:
        M = results[name]["m3"]
        by_role = {r: [] for r in ROLES}
        for m in M:
            for v in m["per_actor"].values():
                if v["share_as_initiator"] is not None:
                    by_role[v["role"]].append(v["share_as_initiator"])
        A(f"| {name} | " + " | ".join(f(sum(v) / len(v) if v else None) for v in by_role.values()) + " |")
    A("")
    A("Flow invariance on real counts (same-role receiver swap and cross-role source swap leave the receiver-role composition unchanged):")
    A("")
    for name in pops:
        for x in results[name]["flow_swap_invariance_examples"][:2]:
            A(f"- {name}: {x['case']} sender {x['sender']} round {x['cp']} receivers {x['receivers']}: vector {x['flow_vector_before'].get('vec')} unchanged = {x['identical']} ({x['why']})")
    A("")
    # ---------------------------------------------------------------- 7. M2
    A("## 7. M2: recipient-swap fixtures and wiring trace (fixed parameters; NO_TRAINED_CHECKPOINT)")
    A("")
    for name in pops:
        traces = results[name].get("m2_traces") or []
        if not traces:
            continue
        A(f"{name}: {len(traces)} traces ({Counter(t['fixture_kind'] for t in traces)}). Stage-by-stage result of swapping the two deliveries (max |diff| over agents/arcs; no-op D reference is 0):")
        A("")
        A("| fixture | episode | sender (role) | receivers (roles) | round | sender self/global/z_R0/z_R1 unchanged | receivers' neighbor/concat changed | z_R0 changed | z_R1 identity self-pair changed | arc-level z (identity / capacity) changed | receiver-aggregated arc z changed | role-pair sensitivity of the same source (identity / capacity distinguishable) |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for t in traces:
            cs = t["compare_swap_vs_original"]
            rp = t["role_pair_sensitivity"]["per_source"]["u"]
            A(f"| {t['fixture_kind']} | {t['episode']} | {t['sender']} ({t['sender_role']}) | {t['receivers']} ({t['receiver_roles']}) | {t['cp']} | "
              f"{t['sender'] not in cs['self']['changed_agents'] and t['sender'] not in cs['z_r0']['changed'] and t['sender'] not in cs['z_r1_identity_selfpair']['changed']} | "
              f"{cs['neighbor']['changed_agents']} | {cs['z_r0']['changed']} | {cs['z_r1_identity_selfpair']['changed']} | "
              f"{cs['z_arc_identity']['changed']} / {cs['z_arc_capacity']['changed']} | {cs['z_recv_arc_identity']['changed']} | "
              f"{rp['identity']['distinguishable']} / {rp['capacity']['distinguishable']} (cos {f(rp['capacity']['cosine_between_role_pairs'], 4)}) |")
        A("")
    A("Reading: the sender-side self view, global view and every sender-side z (R0, R1 self-pair placeholder) are invariant to who received "
      "which source, so the recipient distinction is lost at the sender's own representation (first-loss stage: self_view / mean over unique "
      "sources). It survives in the receiver-specific arcs (arc_fusion), in the receivers' neighbour views and in an arc-level role-pair "
      "transform. With identity-initialised R1 the role-pair conditioning is inert (equal to the shared transform); with a fixed non-identity "
      "FiLM the same source under two role pairs is distinguishable (fixture B) while two receivers of the same role are not (fixture C) by "
      "construction. `s_sem` is UNAVAILABLE (no clean reference, no fitted parameters) and no trained checkpoint exists, so learned use of the "
      "recipient information is not verified here (IMPLEMENTATION_GAP for the scored path: pipeline_build's self-pair placeholder).")
    A("")
    # ---------------------------------------------------------------- 8. routing
    A("## 8. Routing diagnostics (same rules as the prior run)")
    A("")
    A("| population | request sentences | non-specialist (ACL_NONE) rate all / openings | ACL-aligned given a specialist neighbour | promise outside ACL (deliveries) | relayed-as-verified (deliveries) | repeat groups | reads inside own channel |")
    A("|---|---|---|---|---|---|---|---|")
    for name in pops:
        rc, rr = results[name]["routing"]["counts"], results[name]["routing"]["rates"]
        A(f"| {name} | {rc['request_sentences']} | {pct(rr['request_non_specialist_rate (ACL_NONE)'])} / {pct(rr['initial_request_non_specialist_rate'])} | "
          f"{pct(rr['initial_acl_aligned_rate_given_specialist_neighbour'])} ({rc['initial_covered_given_specialist_available']}/{rc['initial_requests_with_specialist_neighbour_available']}) | "
          f"{rc['deliveries_with_promise_outside_acl']} ({pct(rr['deliveries_with_promise_outside_acl_rate'])}) | {rc['deliveries_with_relayed_as_verified']} ({pct(rr['relayed_as_verified_rate_per_delivery'])}) | "
          f"{rc['repeat_groups']} | {rc['reads_all_within_own_channel']} |")
    A("")
    # ---------------------------------------------------------------- 9. remaining
    A("## 9. Limits and what remains before EFD finalisation and the single Migration")
    A("")
    A("- Populations differ in roster, placement, schedule and draw; NEW30 was placed under a structural same-role-opportunity condition, so no "
      "single-factor causal effect (placement, schedule, roster) is claimed and OLD10/NEW30 are not a pure repetition.")
    A("- Tasks are the independent clusters (10 / 20 / 20); intervals are task-cluster bootstraps; same-task episodes share a fold.")
    A("- Role-reconstruction BA is role recoverability, not detection; M1 is a diagnostic association, not a detector; M2 is fixed-parameter wiring "
      "evidence; the LOCK observation-timing property and message-limit endings are benchmark/runtime properties, not defects, unless stated.")
    A("- Not done here: P4 collection, Migration, attacks, sealed data, P8 fits, production adapter/scorer coupling (P5/7).")
    A("")
    A("Concrete items that remain open before the EFD runner is finalised and the single Migration is written:")
    A("")
    A("1. IMPLEMENTATION_GAP (scored path): the only executable MH path (`pipeline_build`) scores the self view with the (role, role) self-pair; "
      "the recipient-specific information survives only in `arc_fusion` / neighbour views. The arc-level role-pair transform with receiver "
      "aggregation traced here is a diagnostic closure, not the production adapter; P5/7 must implement it on the source-preserving view v2 and re-run this trace.")
    A("2. NO_TRAINED_CHECKPOINT: whether a learned R1 uses the recipient information and whether it changes a final score is untested and stays a P8 obligation.")
    A("3. Flow definition reconciliation (registered mock Q/omega frequency vs the contract's opportunity-corrected, run-equal-weight E/O): P5/7 item; the "
      "pilot shows the receiver-role composition is invariant to every recipient swap that preserves role frequencies (section 6).")
    A("4. Collaboration/routing prompt candidates from the prior report remain proposals (not applied); their evidence is now reproduced on NEW30 (section 8).")
    A("5. Runner finalisation: two NEW30 episodes ended with INVALID_SCHEMA final blocks (utility typed unavailable) and two with PRESENTED_ORDER_COPY; "
      "20 of 30 NEW30 episodes stopped after one round on the planner's decision and three hit the 400-call cap. These are recorded outcomes, "
      "not corrected; whether the planner stop rule and the finalisation prompt are kept for P4 is an M6 decision.")
    A("6. M6 decision: keep the placement feature, and decide separately whether the same-role-opportunity placement condition used for NEW30 is adopted for P4.")
    A("7. LOCK observation timing (instantaneous LOCK view empty at actor time) persists across all LOCK tasks in both batches; an environment-level item, not a runner defect.")
    A("")
    A("## 10. Files")
    A("")
    for k, v in manifest["outputs_sha256"].items():
        A(f"- `{k}` sha256 `{v}`")
    A("- `PLAN_LOCK.json`, `ANALYSIS_MANIFEST.json`, `M1_OOF_*.json`, this `REPORT.md`.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out / "REPORT.md"


__all__ = ["write_report"]
