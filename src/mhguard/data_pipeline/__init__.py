"""MH-Guard R22-3 mock-first canonical data pipeline (Stage B1).

Mock-first: every trace this package can produce today comes from
``mock_source.generate_mock_trace`` -- a pure, deterministic, seedable
string-template generator. No module under this package calls an external
LLM API, downloads or instantiates a real embedding model, or opens a
network socket. ``encoder_cache.DeterministicFakeEncoder`` is a pure
sha256-derived stand-in for a frozen SentenceBERT encoder, not a real model.

This package is strictly additive: it does not import, modify, or depend on
``src/phase2/defense`` / ``providers`` / ``finalization_v2`` production
contracts beyond read-only reuse of
``phase2.defense.serialize`` (``canonical_json``, ``sha256_hex``,
``text_sha256``, ``derive_event_id``), and it never calls
``mhguard.score.role_normalized_risk``.
"""
from __future__ import annotations

from .encoder_cache import (CacheMismatchError, DeterministicFakeEncoder,
                            EmbeddingCache, FrozenEncoderSpec)
from .io_atomic import (DuplicateKeyError, ManifestIntegrityError,
                        NoOverwriteError, build_artifact_directory,
                        strict_load_json, strict_parse_json,
                        verify_artifact_directory, write_json_atomic,
                        write_jsonl_atomic)
from .mock_source import FanoutItem, MockScenarioSpec, generate_mock_trace
from .normalize import count_self, deliveries_by_arc, normalize
from .role_manifest import (MissingRoleError, RoleBlindModeError, RoleLookup,
                            RoleManifestViolation, build_role_manifest)
from .schema_v3 import (CanonicalDeliveryRecord, DuplicateDeliveryIdError,
                        ForbiddenKeyError, HashMismatchError,
                        LegacyFanoutViolation, MissingFieldError,
                        SchemaViolation, SourceIdentityViolation,
                        TopologyConsistencyError, TypeViolation,
                        UnknownFieldError, assert_source_consistency,
                        assert_unique_delivery_ids, parse_legacy_v2_record,
                        validate_record)
from .splits import SPLIT_NAMES, SplitViolation, build_split_manifest, verify_split_manifest
from .terminology import CANONICAL_ROLES, SCHEMA_VERSION_V3

__all__ = [
    # terminology
    "CANONICAL_ROLES", "SCHEMA_VERSION_V3",
    # schema_v3
    "CanonicalDeliveryRecord", "validate_record", "assert_unique_delivery_ids",
    "assert_source_consistency", "parse_legacy_v2_record",
    "SchemaViolation", "ForbiddenKeyError", "UnknownFieldError",
    "MissingFieldError", "TypeViolation", "HashMismatchError",
    "TopologyConsistencyError", "DuplicateDeliveryIdError",
    "SourceIdentityViolation", "LegacyFanoutViolation",
    # role_manifest
    "build_role_manifest", "RoleLookup", "RoleManifestViolation",
    "MissingRoleError", "RoleBlindModeError",
    # io_atomic
    "write_jsonl_atomic", "write_json_atomic", "strict_load_json",
    "strict_parse_json", "build_artifact_directory",
    "verify_artifact_directory", "DuplicateKeyError", "NoOverwriteError",
    "ManifestIntegrityError",
    # mock_source
    "MockScenarioSpec", "FanoutItem", "generate_mock_trace",
    # normalize
    "normalize", "count_self", "deliveries_by_arc",
    # splits
    "SPLIT_NAMES", "SplitViolation", "build_split_manifest",
    "verify_split_manifest",
    # encoder_cache
    "FrozenEncoderSpec", "DeterministicFakeEncoder", "EmbeddingCache",
    "CacheMismatchError",
]
