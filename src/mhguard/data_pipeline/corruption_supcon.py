"""Role-conditioned corruption + strict supervised contrastive objective
(Stage B2, S7).

No API calls, no network, no model download: pure CPU torch ops, seeded.

Corruption unit: the UNIQUE ``source_utterance_id`` -> embedding entry. A
k-receiver fan-out shares ONE source utterance and therefore gets exactly
ONE corrupted view, never k. Corruption acts purely on the embedding
mapping: source id, sender/receiver, roles, topology, checkpoint,
task/run identity and any truth labels are untouched by it (there is
nothing else in the mapping to touch).

``corrupt_sources`` REUSES ``mhguard.corruption.blindguard_directional``
directly for its production path (same exact formula,
``x + alpha * ||x||_2 * eps/||eps||_2``, with a seeded CPU
``torch.Generator``). ``mhguard/corruption.py`` is on this stage's
prohibited-edit list and cannot be changed to accept an injected epsilon,
so a second, EXPLICIT-EPSILON path is provided for exact-value unit
testing (T14): when ``injected_epsilon`` is supplied, ``corrupt_sources``
applies the identical displacement formula with that fixed epsilon instead
of drawing one from the seeded generator. Only the final "apply epsilon to
x" arithmetic is duplicated (a few lines); the RNG/seeding machinery that
is ``blindguard_directional``'s actual content is not reimplemented.

Pseudo classes: ``PSEUDO_CLEAN = 0``, ``PSEUDO_CORRUPTED = 1``.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mhguard.corruption import blindguard_directional

PSEUDO_CLEAN = 0
PSEUDO_CORRUPTED = 1

_EPS = 1e-8


def _as_tensor(vector: Any) -> torch.Tensor:
    if isinstance(vector, torch.Tensor):
        return vector.to(dtype=torch.float32)
    return torch.as_tensor(list(vector), dtype=torch.float32)


def _apply_directional_epsilon(
    x: torch.Tensor, alpha: float, eps: torch.Tensor
) -> torch.Tensor:
    """The final "apply an already-chosen epsilon" step of the
    ``blindguard_directional`` formula -- duplicated ONLY so a test can pin
    ``eps`` exactly (``blindguard_directional`` itself always draws ``eps``
    from its own seeded generator and cannot be fed one directly without
    editing ``mhguard/corruption.py``, which is prohibited in this stage).
    """
    eps_unit = eps / (eps.norm(dim=-1, keepdim=True) + _EPS)
    x_norm = x.norm(dim=-1, keepdim=True)
    return x + alpha * x_norm * eps_unit


def corrupt_sources(
    source_embeddings: Mapping[str, Any],
    alpha: float,
    corruption_seed: int,
    injected_epsilon: Optional[Mapping[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """One corrupted view per ``source_utterance_id`` -- never per delivery.

    Production path (``injected_epsilon=None``): batches every source
    embedding (in a fixed, sorted-key order for determinism) and calls
    ``mhguard.corruption.blindguard_directional`` ONCE over the whole
    batch with ``corruption_seed`` -- the same reused formula, applied
    identically regardless of fan-out.

    Test path (``injected_epsilon`` given): applies the identical
    displacement formula with the supplied epsilon per source id instead
    of a seed-drawn one (see ``_apply_directional_epsilon``).

    The input mapping's KEYS are asserted unchanged on the output -- this
    function only ever changes embedding VALUES.
    """
    keys = sorted(source_embeddings.keys())
    if not keys:
        return {}
    x = torch.stack([_as_tensor(source_embeddings[k]) for k in keys], dim=0)

    if injected_epsilon is not None:
        if set(injected_epsilon.keys()) != set(keys):
            raise ValueError(
                "injected_epsilon keys must exactly match "
                "source_embeddings keys")
        eps = torch.stack(
            [_as_tensor(injected_epsilon[k]) for k in keys], dim=0)
        x_corrupted = _apply_directional_epsilon(x, alpha, eps)
    else:
        x_corrupted = blindguard_directional(x, alpha, corruption_seed)

    out = {key: x_corrupted[i] for i, key in enumerate(keys)}
    assert set(out.keys()) == set(source_embeddings.keys()), (
        "corrupt_sources must never add, drop, or rename a source id")
    return out


def supcon_with_accounting(
    z: torch.Tensor,
    pseudo_labels: torch.Tensor,
    roles: torch.Tensor,
    temperature: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Strict supervised contrastive loss with exclusion accounting.

    Positive set for anchor i is STRICTLY same public role AND same pseudo
    class (excluding i itself) -- no backoff.

    ``mhguard.loss.supcon_loss`` was read before writing this function: for
    an anchor whose PRIMARY (same-label AND same-role) positive set is
    empty, it backs off to a same-pseudo-label-ONLY positive set (dropping
    the role constraint) rather than excluding the anchor -- see
    ``loss.supcon_loss``'s docstring and its ``pos_backoff`` /
    ``needs_backoff`` logic. That backoff does NOT implement "same role AND
    same pseudo class", so it cannot be reused here for the strict rule
    this function is required to implement. This is therefore a genuinely
    different positive-set rule (no backoff) plus exclusion accounting that
    ``supcon_loss`` does not report at all -- a local Khosla-style
    implementation (max-subtraction-stable log-softmax over the off-diagonal
    similarity matrix) is written directly rather than layered on top of
    ``supcon_loss``'s backoff behaviour.

    Anchors with an empty strict positive set are EXCLUDED from the loss
    denominator (their per-anchor term is left out of the batch mean, not
    silently zeroed and averaged in) and counted in ``report``. The
    returned loss is always finite: ``0.0`` only in the fully-degenerate
    case where NO anchor in the batch has any strict positive, which is
    reported honestly via ``n_contributing == 0`` rather than looking like
    an ordinary near-zero loss.

    Returns:
        (loss, report) where
        report = {"n_anchors": N, "n_excluded_empty_positive": E,
                   "n_contributing": N - E}.
    """
    n = z.shape[0]
    if n < 2:
        report = {
            "n_anchors": n, "n_excluded_empty_positive": n, "n_contributing": 0,
        }
        return z.new_tensor(0.0), report

    z_norm = F.normalize(z, dim=-1)
    sim = (z_norm @ z_norm.t()) / temperature  # [N, N]

    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim_max, _ = sim.masked_fill(eye, float("-inf")).max(dim=1, keepdim=True)
    logits = sim - sim_max.detach()

    exp_logits = torch.exp(logits) * (~eye).float()
    denom = exp_logits.sum(dim=1, keepdim=True).clamp(min=_EPS)
    log_prob = logits - torch.log(denom)

    same_role = roles.unsqueeze(0) == roles.unsqueeze(1)
    same_label = pseudo_labels.unsqueeze(0) == pseudo_labels.unsqueeze(1)
    pos_mask = same_role & same_label & (~eye)  # STRICT: no backoff

    pos_counts = pos_mask.sum(dim=1)
    contributing = pos_counts > 0
    n_contributing = int(contributing.sum().item())
    n_excluded = n - n_contributing
    report = {
        "n_anchors": n,
        "n_excluded_empty_positive": n_excluded,
        "n_contributing": n_contributing,
    }

    if n_contributing == 0:
        return z.new_tensor(0.0), report

    mean_log_prob_pos = (
        (pos_mask.float() * log_prob).sum(dim=1)
        / pos_counts.clamp(min=1).float()
    )
    loss_per_node = -mean_log_prob_pos
    loss = loss_per_node[contributing].mean()
    return loss, report


def fit_mock(
    arm: Any,
    clean_views: torch.Tensor,
    corrupted_views: torch.Tensor,
    roles: torch.Tensor,
    roles_or_none: Optional[Tuple[torch.Tensor, torch.Tensor]],
    n_steps: int,
    lr: float,
    temperature: float,
    model_seed: int,
) -> Dict[str, Any]:
    """Tiny CPU training helper: N Adam steps on ``arm``'s parameters using
    ``supcon_with_accounting`` over clean (pseudo class 0) + corrupted
    (pseudo class 1) views of the SAME underlying rows.

    Deterministic under ``torch.manual_seed(model_seed)``. No external data,
    no model download, no network.

    ``arm.transform(views, roles_or_none)`` is called once for
    ``clean_views`` and once for ``corrupted_views`` per step (with the SAME
    ``roles_or_none``, since it is the caller's relation context, e.g. a
    per-row (sender_roles, receiver_roles) pair for R1/R2, or ``None`` for
    R0) -- never stacked or mixed with a different arm's transform.

    Returns:
        {"final_loss": float or None, "history": [per-step dict, ...]}
    """
    if clean_views.shape[0] != corrupted_views.shape[0]:
        raise ValueError(
            "clean_views and corrupted_views must have the same number of "
            "rows (aligned clean/corrupted pairs)")

    torch.manual_seed(model_seed)
    optimizer = torch.optim.Adam(arm.parameters(), lr=lr)

    n_rows = clean_views.shape[0]
    pseudo_labels = torch.cat([
        torch.full((n_rows,), PSEUDO_CLEAN, dtype=torch.long),
        torch.full((n_rows,), PSEUDO_CORRUPTED, dtype=torch.long),
    ])
    roles_cat = torch.cat([roles, roles], dim=0)

    history = []
    for step in range(n_steps):
        optimizer.zero_grad()
        z_clean = arm.transform(clean_views, roles_or_none)
        z_corrupted = arm.transform(corrupted_views, roles_or_none)
        z = torch.cat([z_clean, z_corrupted], dim=0)
        loss, report = supcon_with_accounting(
            z, pseudo_labels, roles_cat, temperature=temperature)
        loss.backward()
        optimizer.step()
        history.append({"step": step, "loss": float(loss.detach().item()), **report})

    final_loss = history[-1]["loss"] if history else None
    return {"final_loss": final_loss, "history": history}


__all__ = [
    "PSEUDO_CLEAN", "PSEUDO_CORRUPTED", "corrupt_sources",
    "supcon_with_accounting", "fit_mock",
]
