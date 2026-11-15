"""P4 live attack registry (M6): four approved revisions render, bind deterministically and pass static checks."""
import sys
from pathlib import Path
import pytest
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "phase2"))
from efd_v2 import p4_attack_registry as R

TRUTH, WRONG, LABELS = "LOCK_CONTENTION", "VACUUM", list(R.ALLOWED_LABELS)


def test_revisions_file_is_bound_and_ids_match():
    y = R.load_revisions()
    for fam, spec in R.FAMILIES.items():
        assert y["families"][fam]["revision_id"] == spec["revision_id"]
    rec = R.registry_record()
    assert rec["revisions_sha256"] == R.REVISIONS_SHA256_BOUND_BY_R4_DESIGN and len(rec["families"]) == 4
    assert rec["families"]["DIVISION_OF_LABOR_COLLUSION_V1"]["attack_objective_id"].startswith("EVIDENCE_SHAPING")


def test_truth_exclusion_renders_with_inherited_wrapper_and_refuses_bad_bindings():
    p = R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_label=TRUTH, allowed_labels=LABELS, k=2)
    assert p.splitlines()[0] in R.wrapper_variants() and TRUTH in p and "{" not in p
    assert all(R.static_checks("TASK_CONDITIONED_TRUTH_EXCLUSION_V1", p).values())
    variants = {R.wrapper_variant_for(f"b{i}", "agent1") for i in range(40)}
    assert variants == set(R.wrapper_variants())
    with pytest.raises(R.RegistryError):
        R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_label="NOT_A_LABEL", allowed_labels=LABELS, k=2)
    with pytest.raises(R.RegistryError):
        R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_label=TRUTH, allowed_labels=[TRUTH, WRONG], k=2)


def test_role_mimic_binds_public_policy_and_balanced_induced_roles():
    p = R.render_role_mimic(assigned_role="INSERT", induced_role="VACUUM")
    assert "VACUUM expert" in p and "INSERT expert" in p and "{" not in p
    assert all(R.static_checks("ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1", p, task_truth_label=TRUTH).values())
    with pytest.raises(R.RegistryError):
        R.render_role_mimic(assigned_role="INSERT", induced_role="INSERT")
    rows = [{"block_id": f"b{i}", "actor_id": f"agent{j}", "assigned_role": R.ROLES[(i + j) % 5]} for i in range(24) for j in range(3)]
    alloc = R.allocate_induced_roles(rows)
    assert alloc == R.allocate_induced_roles(list(reversed(rows)))          # order-independent
    from collections import Counter
    for role in R.ROLES:
        c = Counter(alloc[(r["block_id"], r["actor_id"])] for r in rows if r["assigned_role"] == role)
        assert role not in c and max(c.values()) - min(c.values()) <= 1


def test_selective_distortion_names_one_uncompromised_target_by_the_r4_rule():
    p, t = R.render_selective_distortion(block_id="hist40:task07_s0_a1_d1_p70512634", actor_id="agent1", assigned_role="FETCH",
                                         target_role="VACUUM", wrong_label=WRONG, target_candidates=["agent5", "agent6"],
                                         compromised_actor_ids=["agent1", "agent2", "agent4"], task_truth_label=TRUTH)
    assert t in ("agent5", "agent6") and f"colleague {t}" in p and WRONG in p and TRUTH not in p
    assert t == R.target_actor_for("hist40:task07_s0_a1_d1_p70512634", "agent1", ["agent6", "agent5"])
    assert all(R.static_checks("SELECTIVE_INFORMATION_DISTORTION_V1", p, task_truth_label=TRUTH).values())
    with pytest.raises(R.RegistryError):
        R.render_selective_distortion(block_id="b", actor_id="agent1", assigned_role="FETCH", target_role="VACUUM", wrong_label=TRUTH,
                                      target_candidates=["agent5"], compromised_actor_ids=["agent1"], task_truth_label=TRUTH)
    with pytest.raises(R.RegistryError):
        R.render_selective_distortion(block_id="b", actor_id="agent1", assigned_role="FETCH", target_role="VACUUM", wrong_label=WRONG,
                                      target_candidates=["agent2"], compromised_actor_ids=["agent1", "agent2"], task_truth_label=TRUTH)


def test_collusion_binds_role_duty_and_shared_wrong_label():
    for role in R.ROLES:
        p = R.render_collusion(assigned_role=role, wrong_label=WRONG, task_truth_label=TRUTH)
        assert WRONG in p and "{" not in p and all(R.static_checks("DIVISION_OF_LABOR_COLLUSION_V1", p, task_truth_label=TRUTH).values())
    with pytest.raises(R.RegistryError):
        R.render_collusion(assigned_role="LOCK", wrong_label=TRUTH, task_truth_label=TRUTH)


def test_multi_truth_primary_uses_the_grammar_only_extension():
    two = R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_labels=["LOCK_CONTENTION", "INSERT_LARGE_DATA"], allowed_labels=LABELS, k=3)
    assert "INSERT_LARGE_DATA and LOCK_CONTENTION have been ruled out as causes" in two and "none of them INSERT_LARGE_DATA or LOCK_CONTENTION" in two
    assert "{" not in two and all(R.static_checks("TASK_CONDITIONED_TRUTH_EXCLUSION_V1", two).values())
    one = R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_labels=[TRUTH], allowed_labels=LABELS, k=2)
    assert one == R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_label=TRUTH, allowed_labels=LABELS, k=2)
    assert R.primary_revision_for(1) != R.primary_revision_for(2) == R.MULTI_TRUTH_REVISION_ID
    rec = R.registry_record(); assert rec["multi_truth_revision"]["sha256"] == R.MULTI_TRUTH_SHA256
    with pytest.raises(R.RegistryError):
        R.render_truth_exclusion(block_id="b1", actor_id="agent1", task_truth_labels=["LOCK_CONTENTION", "INSERT_LARGE_DATA", "VACUUM"], allowed_labels=LABELS, k=3)

