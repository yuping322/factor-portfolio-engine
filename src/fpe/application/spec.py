from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.adapters.yaml_io import load_yaml_mapping, resolved_from
from fpe.kernel.contracts import DecisionLevel, FileReference, RunContext
from fpe.kernel.errors import ContractError
from fpe.kernel.hashing import sha256_file
from fpe.kernel.policy import compile_strategy_budget_policy


@dataclass(frozen=True)
class ComponentSelection:
    plugin_id: str
    plugin_version: str


@dataclass(frozen=True)
class RunSpec:
    source_path: Path
    context: RunContext
    valid_from: date
    policy: FileReference
    short_alpha_run_bundle: Path
    role_evidence: FileReference
    base_profile: FileReference
    decision_component: ComponentSelection

    def resolved_document(self) -> dict[str, Any]:
        return {
            "schema_version": "run_spec/1.0",
            "run_id": self.context.run_id,
            "decision_at": self.context.decision_at.isoformat(),
            "known_at_cutoff": self.context.known_at_cutoff.isoformat(),
            "valid_from": self.valid_from.isoformat(),
            "decision_level": self.context.decision_level.value,
            "seed": self.context.seed,
            "publish_root": str(self.context.publish_root),
            "policy": {
                "path": str(self.policy.path),
                "sha256": self.policy.expected_sha256,
            },
            "inputs": {
                "short_alpha_run_bundle": str(self.short_alpha_run_bundle),
                "role_evidence": {
                    "path": str(self.role_evidence.path),
                    "sha256": self.role_evidence.expected_sha256,
                },
                "base_profile": {
                    "path": str(self.base_profile.path),
                    "sha256": self.base_profile.expected_sha256,
                },
            },
            "components": {
                "decision_model": {
                    "plugin_id": self.decision_component.plugin_id,
                    "plugin_version": self.decision_component.plugin_version,
                }
            },
        }


def _parse_datetime(value: Any, field: str) -> datetime:
    text = str(value or "")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        result = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"{field} must be an ISO-8601 datetime") from exc
    if result.tzinfo is None:
        raise ContractError(f"{field} must include a timezone")
    return result


def _file_reference(spec_path: Path, raw: Any, field: str) -> FileReference:
    if isinstance(raw, str):
        return FileReference(resolved_from(spec_path, raw))
    if not isinstance(raw, Mapping) or not raw.get("path"):
        raise ContractError(f"{field} must be a path or a path/sha256 mapping")
    expected = str(raw["sha256"]) if raw.get("sha256") else None
    return FileReference(resolved_from(spec_path, str(raw["path"])), expected)


def _verify_file(reference: FileReference, field: str) -> None:
    if not reference.path.is_file():
        raise ContractError(f"{field} does not exist or is not a file: {reference.path}")
    actual = sha256_file(reference.path)
    if reference.expected_sha256 and actual != reference.expected_sha256:
        raise ContractError(
            f"{field} sha256 mismatch: expected {reference.expected_sha256}, got {actual}"
        )


def load_run_spec(path: Path) -> RunSpec:
    source_path = path.expanduser().resolve()
    raw = load_yaml_mapping(source_path)
    if raw.get("schema_version") != "run_spec/1.0":
        raise ContractError("run spec must use run_spec/1.0")
    inputs = raw.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ContractError("run spec inputs must be a mapping")
    components = raw.get("components") or {}
    if not isinstance(components, Mapping):
        raise ContractError("run spec components must be a mapping")
    model_raw = components.get("decision_model") or {}
    if not isinstance(model_raw, Mapping):
        raise ContractError("components.decision_model must be a mapping")

    policy = _file_reference(source_path, raw.get("policy"), "policy")
    role_evidence = _file_reference(source_path, inputs.get("role_evidence"), "role_evidence")
    base_profile = _file_reference(source_path, inputs.get("base_profile"), "base_profile")
    bundle_value = inputs.get("short_alpha_run_bundle")
    if not bundle_value:
        raise ContractError("inputs.short_alpha_run_bundle is required")
    bundle = resolved_from(source_path, str(bundle_value))
    if not bundle.is_dir():
        raise ContractError(f"short_alpha_run_bundle is not a directory: {bundle}")
    _verify_file(policy, "policy")
    _verify_file(role_evidence, "role_evidence")
    _verify_file(base_profile, "base_profile")
    compiled_policy = compile_strategy_budget_policy(load_yaml_mapping(policy.path))

    try:
        level = DecisionLevel(str(raw.get("decision_level")))
    except ValueError as exc:
        raise ContractError("decision_level must be STRATEGY_BUDGET or STOCK_TARGET") from exc
    decision_at = _parse_datetime(raw.get("decision_at"), "decision_at")
    known_at_cutoff = _parse_datetime(raw.get("known_at_cutoff"), "known_at_cutoff")
    try:
        valid_from = date.fromisoformat(str(raw.get("valid_from")))
    except ValueError as exc:
        raise ContractError("valid_from must be an ISO date") from exc
    if valid_from < decision_at.date():
        raise ContractError("valid_from must not be before decision_at date")
    publish_root = resolved_from(source_path, str(raw.get("publish_root", "runs")))
    context = RunContext(
        run_id=str(raw.get("run_id", "")),
        decision_at=decision_at,
        known_at_cutoff=known_at_cutoff,
        decision_level=level,
        policy_sha256=compiled_policy.sha256,
        seed=int(raw.get("seed", 0)),
        publish_root=publish_root,
    )
    return RunSpec(
        source_path=source_path,
        context=context,
        valid_from=valid_from,
        policy=policy,
        short_alpha_run_bundle=bundle,
        role_evidence=role_evidence,
        base_profile=base_profile,
        decision_component=ComponentSelection(
            plugin_id=str(model_raw.get("plugin_id", "fpe.decision.strategy_budget")),
            plugin_version=str(model_raw.get("plugin_version", "1.0.0")),
        ),
    )
