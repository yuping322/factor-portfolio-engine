from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

from fpe.core.contracts import DecisionLevel, FileReference, RunContext
from fpe.core.errors import ContractError
from fpe.core.hashing import sha256_file
from fpe.core.policy import compile_policy
from fpe.core.provider_base import InputKind, InputRef
from fpe.core.yaml_io import load_yaml_mapping, resolved_from

_LEGACY_PROVIDER_ID = "fpe.providers.strategy.short_alpha_bundle"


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
    inputs: Mapping[str, InputRef]
    decision_component: ComponentSelection

    def resolved_document(self) -> dict[str, Any]:
        return {
            "schema_version": "run_spec/2.0",
            "run_id": self.context.run_id,
            "decision_at": self.context.decision_at.isoformat(),
            "known_at_cutoff": self.context.known_at_cutoff.isoformat(),
            "valid_from": self.valid_from.isoformat(),
            "decision_level": self.context.decision_level.value,
            "seed": self.context.seed,
            "publish_root": str(self.context.publish_root),
            "policy": {"path": str(self.policy.path), "sha256": self.policy.expected_sha256},
            "inputs": [
                {
                    "name": ref.name,
                    "kind": ref.kind.value,
                    "provider": ref.provider_id,
                    "paths": {key: str(value) for key, value in ref.paths.items()},
                    "sha256": dict(ref.sha256),
                }
                for ref in self.inputs.values()
            ],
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
        raise ContractError(f"{field} sha256 mismatch: expected {reference.expected_sha256}, got {actual}")


def _verify_input_ref(ref: InputRef) -> None:
    for key, path in ref.paths.items():
        if path.is_dir():
            # Directory inputs (e.g. a legacy PnL bundle) are verified file-by-file
            # by their provider/loader; a directory itself has no single hash here.
            continue
        if not path.is_file():
            raise ContractError(f"input '{ref.name}.{key}' does not exist or is not a file: {path}")
        expected = ref.sha256.get(key)
        if expected:
            actual = sha256_file(path)
            if actual != expected:
                raise ContractError(
                    f"input '{ref.name}.{key}' sha256 mismatch: expected {expected}, got {actual}"
                )


def _translate_v1_inputs(source_path: Path, raw_inputs: Mapping[str, Any]) -> dict[str, InputRef]:
    """run_spec/1.0 declared three fixed SAA input fields. Translate them
    into the single generic named input the legacy provider expects, so
    every downstream consumer only ever sees the run_spec/2.0 shape."""
    bundle_value = raw_inputs.get("short_alpha_run_bundle")
    if not bundle_value:
        raise ContractError("inputs.short_alpha_run_bundle is required")
    bundle_path = resolved_from(source_path, str(bundle_value))
    if not bundle_path.is_dir():
        raise ContractError(f"short_alpha_run_bundle is not a directory: {bundle_path}")
    role_ref = _file_reference(source_path, raw_inputs.get("role_evidence"), "role_evidence")
    base_ref = _file_reference(source_path, raw_inputs.get("base_profile"), "base_profile")
    sha256_map = {
        key: value
        for key, value in (
            ("role_evidence", role_ref.expected_sha256),
            ("base_profile", base_ref.expected_sha256),
        )
        if value
    }
    ref = InputRef(
        name="strategy_returns",
        kind=InputKind.STRATEGY_RETURNS_BUNDLE,
        provider_id=_LEGACY_PROVIDER_ID,
        paths={"bundle": bundle_path, "role_evidence": role_ref.path, "base_profile": base_ref.path},
        sha256=sha256_map,
    )
    return {"strategy_returns": ref}


def _parse_v2_inputs(source_path: Path, raw_inputs: Any) -> dict[str, InputRef]:
    if not isinstance(raw_inputs, list):
        raise ContractError("run_spec/2.0 inputs must be a list")
    refs: dict[str, InputRef] = {}
    for item in raw_inputs:
        if not isinstance(item, Mapping):
            raise ContractError("each run_spec/2.0 input entry must be a mapping")
        name = str(item.get("name", ""))
        if not name or name in refs:
            raise ContractError(f"run spec inputs must have unique non-empty names: {name!r}")
        try:
            kind = InputKind(str(item.get("kind", "")))
        except ValueError as exc:
            raise ContractError(f"unknown input kind for '{name}': {item.get('kind')}") from exc
        provider_id = str(item.get("provider", ""))
        if not provider_id:
            raise ContractError(f"input '{name}' requires a provider id")
        paths_raw = item.get("paths")
        if paths_raw is None:
            single = item.get("path")
            if not single:
                raise ContractError(f"input '{name}' requires 'path' or 'paths'")
            paths_raw = {"primary": single}
        if not isinstance(paths_raw, Mapping):
            raise ContractError(f"input '{name}' paths must be a mapping")
        paths = {str(k): resolved_from(source_path, str(v)) for k, v in paths_raw.items()}
        sha_raw = item.get("sha256")
        if sha_raw is None:
            sha256_map: dict[str, str] = {}
        elif isinstance(sha_raw, str):
            sha256_map = {"primary": sha_raw}
        elif isinstance(sha_raw, Mapping):
            sha256_map = {str(k): str(v) for k, v in sha_raw.items()}
        else:
            raise ContractError(f"input '{name}' sha256 must be a string or mapping")
        refs[name] = InputRef(name=name, kind=kind, provider_id=provider_id, paths=paths, sha256=sha256_map)
    return refs


def load_run_spec(path: Path) -> RunSpec:
    source_path = path.expanduser().resolve()
    raw = load_yaml_mapping(source_path)
    schema_version = str(raw.get("schema_version"))
    if schema_version not in ("run_spec/1.0", "run_spec/2.0"):
        raise ContractError("run spec must use run_spec/1.0 or run_spec/2.0")

    if schema_version == "run_spec/1.0":
        inputs_raw = raw.get("inputs")
        if not isinstance(inputs_raw, Mapping):
            raise ContractError("run spec inputs must be a mapping")
        inputs = _translate_v1_inputs(source_path, inputs_raw)
    else:
        inputs = _parse_v2_inputs(source_path, raw.get("inputs"))

    components = raw.get("components") or {}
    if not isinstance(components, Mapping):
        raise ContractError("run spec components must be a mapping")
    model_raw = components.get("decision_model") or {}
    if not isinstance(model_raw, Mapping):
        raise ContractError("components.decision_model must be a mapping")

    policy = _file_reference(source_path, raw.get("policy"), "policy")
    _verify_file(policy, "policy")
    for ref in inputs.values():
        _verify_input_ref(ref)
    compiled_policy = compile_policy(load_yaml_mapping(policy.path))

    try:
        level = DecisionLevel(str(raw.get("decision_level")))
    except ValueError as exc:
        raise ContractError("decision_level must be STRATEGY_BUDGET or STOCK_TARGET") from exc
    # Note: whether this RunSpec's declared decision_level is actually implemented, and
    # whether it matches the policy file's own decision_level, are orchestration-layer
    # gates (see application/orchestrator.py), not RunSpec-parsing concerns — a RunSpec
    # can be syntactically well-formed and still name an unsupported or mismatched mode.
    decision_at = _parse_datetime(raw.get("decision_at"), "decision_at")
    known_at_cutoff = _parse_datetime(raw.get("known_at_cutoff"), "known_at_cutoff")
    try:
        valid_from = date.fromisoformat(str(raw.get("valid_from")))
    except ValueError as exc:
        raise ContractError("valid_from must be an ISO date") from exc
    if valid_from < decision_at.date():
        raise ContractError("valid_from must not be before decision_at date")
    run_id = str(raw.get("run_id", "")).strip()
    if not run_id:
        raise ContractError("run_id must be a non-empty string")
    publish_root = resolved_from(source_path, str(raw.get("publish_root", "runs")))
    context = RunContext(
        run_id=run_id,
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
        inputs=inputs,
        decision_component=ComponentSelection(
            plugin_id=str(model_raw.get("plugin_id", "fpe.decision.strategy_budget")),
            plugin_version=str(model_raw.get("plugin_version", "1.0.0")),
        ),
    )
