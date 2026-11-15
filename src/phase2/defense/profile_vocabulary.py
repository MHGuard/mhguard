"""The MAS-Het Layer-A profile vocabulary, and ONE normalization for it.

NEW LEAF MODULE. It imports nothing from this package, deliberately: both
``main_input_guard`` (the fit-metadata surface) and ``adapter_v2`` (the
declaration surface) need the same vocabulary, and a leaf is the only way to
give them one definition without inverting the layering or creating a cycle.

=====================  WHY THIS MODULE EXISTS AT ALL  =====================

Before it, the vocabulary lived as a single tuple inside ``main_input_guard``
and was read at exactly two lines, both inside
``assert_metadata_carries_no_profile``. That function governs ONE surface: the
second parameter of ``fit``. The DECLARATION surface --
``adapter_v2.InputDeclV2``, the exhaustive content-hashed enumeration of every
input an adapter receives beyond the shared detector bytes -- performed four
validations (2-tuple shape, non-empty name, real 64-hex digest, name
uniqueness) and NO name check of any kind.

MEASURED, not inferred. Before this module, every one of these constructed
successfully::

    InputDeclV2(entries=(("mas_het_profile",     "<valid 64-hex>"),))
    InputDeclV2(entries=(("adjhom_dir",          "<valid 64-hex>"),))
    InputDeclV2(entries=(("li_src_given_dst",    "<valid 64-hex>"),))
    InputDeclV2(entries=(("li_dst_given_src",    "<valid 64-hex>"),))
    InputDeclV2(entries=(("h_f_observable",      "<valid 64-hex>"),))
    InputDeclV2(entries=(("li_in", ...))) / ("li_out", ...) / ("h_f", ...)

so the container name AND all eight frozen coordinates AND all three
superseded spellings were declarable extra inputs. ``AdapterDeclaration``
accepted such a declaration and folded it into its provenance hash. The
exclusion of the profile from Main therefore held on the record surface and on
the fit surface, and not at all on the declaration surface.

=========================  THE NORMALIZATION  =========================

:func:`canonical_name` case-folds and drops every non-alphanumeric character.
This is not a new invention: it is the same normalization the ratified
layer-boundary fixture already uses (``normalize`` in
``tests/phase2/test_v2_layer_a_b_separation.py``, "Case-fold and drop every
non-alphanumeric character"), so the production surface now matches the
strength of the test-level checker rather than trailing it.

It closes a hole that was MEASURED in the shipped guard, not a hypothetical
one. ``assert_metadata_carries_no_profile`` matched with ``k.lower() in
NAMES`` -- lowercased but never stripped -- so on the fit-metadata mapping
surface::

    '  MAS_Het_Profile  '   ACCEPTED     (whitespace defeated the match)
    'mas-het-profile'       ACCEPTED     (separator defeated the match)
    'masHetProfile'         ACCEPTED     (camelCase defeated the match)
    'AdjHom_dir'            refused      (lower() happened to suffice)

The CL-92 union closure sharpened WHICH names are refused and left HOW they
are matched untouched, so a terminology freeze hardened one axis of the check
while the weaker axis kept the surface open.

HONEST BOUND, stated rather than buried. Squashing to alphanumerics is
deliberately aggressive and can refuse a NEUTRAL name that happens to squash
onto a coordinate: ``c_in`` -> ``cin``, ``d_out`` -> ``dout``. A legitimate
extra input colliding this way must be renamed. That direction of error is
fail-closed -- it refuses something allowed -- and is preferred here over the
open direction, which admits a profile. This checks NAMES, never VALUES: it
cannot recognise a profile passed under an innocuous name, and it is not a
substitute for the fixtures that cover fit-time file reads and fitting-pool
selection.

No network, no model, no file write, no environment read.
"""
from __future__ import annotations

from typing import FrozenSet, Tuple

__all__ = [
    "CONTAINER_NAMES", "FROZEN_COORDINATE_NAMES", "SUPERSEDED_COORDINATE_NAMES",
    "LEGACY_MASMETRICS_EMITTED_NAMES",
    "CORE_PROFILE_BEARING_NAMES", "LEGACY_PROFILE_BEARING_NAMES",
    "PROFILE_BEARING_NAMES", "PROFILE_BEARING_CANONICAL",
    "canonical_name", "is_profile_bearing", "profile_bearing_offenders",
]

#: Names for the profile OBJECT itself, or for a stratum derived from it.
CONTAINER_NAMES: Tuple[str, ...] = (
    "mas_het_profile", "profile", "het_profile", "profile_vector",
    "heterogeneity_profile", "layer_a_profile", "mashet_profile",
    "adjhom", "heterophily", "heterophily_stratum",
)

#: The eight coordinates frozen by ``D-U-MASHET-DIMENSION-01``. A profile
#: smuggled one coordinate at a time is still a profile, so each is refused
#: individually and not only under a container name.
FROZEN_COORDINATE_NAMES: Tuple[str, ...] = (
    "adjhom_dir", "li_src_given_dst", "li_dst_given_src",
    "c_in", "c_out", "d_in", "d_out", "h_f_observable",
)

#: RETAINED, never replaced. ``D-U-MASHET-DIMENSION-01`` renamed three
#: coordinates (``LI_in -> LI_src_given_dst``, ``LI_out -> LI_dst_given_src``,
#: ``h_F -> h_F_observable``). A rename does not make the old spelling safe:
#: anything still written in it carries exactly the same profile, and the
#: repository still holds the old vocabulary in ~17 tracked files. Refusing the
#: UNION is strictly safety-increasing and cannot regress; refusing only the
#: new names would have reopened every old path.
SUPERSEDED_COORDINATE_NAMES: Tuple[str, ...] = ("li_in", "li_out", "h_f")

#: RETAINED, never replaced. R22-5D-M0M1-PARALLEL measured BY EXECUTION
#: (``masmetrics.m0m1`` Phase-A reproduction) that ``src/masmetrics/heterophily.py``
#: -- the legacy v2.1-era diagnostic calculator -- emits field/function names
#: that carry the SAME coordinate values as the frozen vocabulary above under
#: DIFFERENT spellings, and every one of them passed ``is_profile_bearing``
#: before this addition: ``adjusted_homophily`` (== AdjHom_dir),
#: ``sign_reversed_adjusted_heterophily`` (== H_mix == -AdjHom_dir),
#: ``li_source_given_target`` (== LI_src_given_dst),
#: ``li_target_given_source`` (== LI_dst_given_src), ``observed_same_role``
#: and ``null_same_role`` (the ``observed``/``baseline`` intermediates the
#: coordinate is built from), ``structural_role_homophily`` and its
#: ``_out``/``_in`` JSON-payload variants (the C family under its
#: pre-CL-92 name), ``between_role_separation`` (the D family; identical to
#: the frozen family name itself, added here for exact-name symmetry with the
#: function that computes it), ``role_pair_matched_feature_homophily`` (the
#: h_F family), ``directed_role_metrics`` (the container/function that
#: returns AdjHom_dir plus both LI coordinates together), and
#: ``transition_counts`` / ``transition_prob`` (the raw joint role-mixing
#: matrix the whole family is computed from). Deliberately NOT added: bare
#: ``roles`` -- measured in use as an unrelated field name in
#: ``src/phase2/task_db.py`` and ``src/phase2/task18_runtime_spec.py``, so
#: adding it would refuse unrelated, non-profile-bearing surfaces rather than
#: sharpening this one; the eight coordinate names and the container names
#: above already refuse the profile without it.
LEGACY_MASMETRICS_EMITTED_NAMES: Tuple[str, ...] = (
    "adjusted_homophily", "sign_reversed_adjusted_heterophily",
    "li_source_given_target", "li_target_given_source",
    "observed_same_role", "null_same_role",
    "structural_role_homophily", "structural_role_homophily_out",
    "structural_role_homophily_in", "between_role_separation",
    "role_pair_matched_feature_homophily", "directed_role_metrics",
    "transition_counts", "transition_prob",
)

#: R22-5D-M0M1-F1: the ORIGINAL 21-member union, split out under its own
#: name, in the EXACT order and with the EXACT bytes the ratified
#: ``main_input_guard.PROFILE_BEARING_METADATA_NAMES`` carried before the
#: R22-5D-M0M1-PARALLEL legacy-spelling closure was appended. Every fixture
#: written against "the 21" can name this constant directly instead of a
#: magic length on the combined union below.
CORE_PROFILE_BEARING_NAMES: Tuple[str, ...] = (
    "mas_het_profile", "profile", "het_profile", "profile_vector",
    "heterogeneity_profile", "layer_a_profile", "mashet_profile",
    "adjhom", "adjhom_dir", "li_in", "li_out", "c_in", "c_out",
    "d_in", "d_out", "h_f", "heterophily", "heterophily_stratum",
    # --- the D-U-MASHET-DIMENSION-01 frozen vocabulary -------------------
    "li_src_given_dst", "li_dst_given_src", "h_f_observable",
)

#: R22-5D-M0M1-F1: the SAME 14 legacy-emitted-spelling members as
#: ``LEGACY_MASMETRICS_EMITTED_NAMES``, under the name this order's B-1
#: requires. This is a plain alias to the SAME tuple object, not a second,
#: independently-drifting definition -- ``LEGACY_MASMETRICS_EMITTED_NAMES``
#: itself stays the primary definition above, unedited, so every import
#: written against the old symbol keeps working unchanged.
LEGACY_PROFILE_BEARING_NAMES: Tuple[str, ...] = LEGACY_MASMETRICS_EMITTED_NAMES

#: The union: the original 21 (leading, in order, byte-identical) plus the
#: 14-member legacy-spelling closure, deterministically de-duplicated. A
#: ``dict.fromkeys`` de-duplication is a no-op today (the two source tuples
#: are disjoint, measured by execution) and is kept anyway so the union
#: definition does not silently duplicate a name if either source tuple ever
#: gains an overlapping member.
PROFILE_BEARING_NAMES: Tuple[str, ...] = tuple(dict.fromkeys(
    CORE_PROFILE_BEARING_NAMES + LEGACY_PROFILE_BEARING_NAMES))


def canonical_name(name: object) -> str:
    """Case-fold and drop every non-alphanumeric character.

    ``'  MAS_Het_Profile  '``, ``'mas-het-profile'``, ``'masHetProfile'`` and
    ``'mas_het_profile'`` all collapse to ``'mashetprofile'``. A non-string is
    coerced through ``str`` rather than rejected here, because the caller owns
    the type error and this function must never be the thing that decides a
    weird key is safe.
    """
    return "".join(ch for ch in str(name).casefold() if ch.isalnum())


#: The canonical forms of every refused name. Built ONCE from the union above,
#: so a name added to the vocabulary is automatically refused on every surface
#: that consults this module -- there is no second list to forget to update.
PROFILE_BEARING_CANONICAL: FrozenSet[str] = frozenset(
    canonical_name(n) for n in PROFILE_BEARING_NAMES)


def is_profile_bearing(name: object) -> bool:
    """True when ``name`` normalizes onto a profile container or coordinate."""
    return canonical_name(name) in PROFILE_BEARING_CANONICAL


def profile_bearing_offenders(names: object) -> Tuple[str, ...]:
    """Every offending member of ``names``, in input order, as given.

    Returns the names AS SUPPLIED rather than normalized, so an error message
    can quote what the caller actually wrote.
    """
    if isinstance(names, (str, bytes)) or names is None:
        return ()
    try:
        items = list(names)  # type: ignore[arg-type]
    except TypeError:
        return ()
    return tuple(str(n) for n in items if is_profile_bearing(n))
