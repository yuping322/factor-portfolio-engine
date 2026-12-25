from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from fpe.core.contracts import RunContext
from fpe.core.errors import ModelBlocked
from fpe.core.temporal import SnapshotHeader


class InputKind(StrEnum):
    """Input species the kernel/orchestrator understand generically. A Pack
    requests inputs by declared ``name`` (see run_spec inputs list) and
    kind; it never needs to know which concrete Provider or file layout
    backs a name."""

    STRATEGY_RETURNS_BUNDLE = "STRATEGY_RETURNS_BUNDLE"  # legacy short-alpha PnL bundle, superseded by P1
    ROLE_EVIDENCE = "ROLE_EVIDENCE"  # legacy SAA admission evidence, superseded by StrategyRelease in P1
    BASE_PROFILE = "BASE_PROFILE"  # SAA base admission_config, output-side template
    STRATEGY_RELEASE = "STRATEGY_RELEASE"  # P1
    ALPHA_SNAPSHOT = "ALPHA_SNAPSHOT"  # P1
    MARKET_STATE = "MARKET_STATE"  # P2
    PORTFOLIO_STATE = "PORTFOLIO_STATE"  # P3
    RISK_MODEL = "RISK_MODEL"  # P3
    COST_MODEL = "COST_MODEL"  # P3
    TRADING_RESTRICTIONS = "TRADING_RESTRICTIONS"  # P3
    STRATEGY_RUNTIME_CONTEXT = "STRATEGY_RUNTIME_CONTEXT"  # Scheme A runtime applicability & degradation


@dataclass(frozen=True)
class InputRef:
    """A RunSpec-declared named input: which Provider backs it, and the
    concrete file path(s) it resolves to. Most inputs are single-file
    (``paths == {"primary": ...}``); a few legacy composite inputs (the
    short-alpha bundle) span more than one file, each independently
    hash-pinned."""

    name: str
    kind: InputKind
    provider_id: str
    paths: Mapping[str, Path]
    sha256: Mapping[str, str] = field(default_factory=dict)

    @property
    def primary_path(self) -> Path:
        return self.paths["primary"]


@runtime_checkable
class InputProvider(Protocol):
    provider_id: str
    provider_version: str
    kind: InputKind

    def header(self, ref: InputRef, context: RunContext, policy: Any) -> SnapshotHeader:
        """Cheap: read only what is needed to establish provenance and
        temporal admissibility, without loading the full payload."""
        ...

    def load(self, ref: InputRef, context: RunContext, policy: Any) -> Any:
        """Load and validate the full payload. May be expensive. ``policy``
        is the run's CompiledPolicy.extension — most providers ignore it,
        but some (e.g. a return-column or horizon selection) are policy
        parameterized and would otherwise force that logic into the Pack."""
        ...

    def snapshot_plan(self, ref: InputRef) -> Mapping[Path, str]:
        """Maps every source file backing this input to the Run-Bundle-relative
        destination path it must be copied to (e.g. ``"input/role_evidence.yaml"``).
        The orchestrator never needs to know a Provider's internal file layout,
        and legacy providers can reproduce a historical bundle layout exactly for
        replay compatibility across the P0 refactor."""
        ...

    def resolved_input_paths(self, ref: InputRef) -> Mapping[str, str]:
        """For each key in ``ref.paths`` (file or directory), the Run-Bundle-relative
        path resolved_run_spec.yaml should point at instead of the original source
        location, so a replayed run reads only from the frozen, hash-verified copy."""
        ...


_PROVIDERS: dict[str, InputProvider] = {}
_FROZEN = False


def register_provider(provider: InputProvider) -> None:
    if _FROZEN:
        raise RuntimeError("provider registry is frozen")
    if provider.provider_id in _PROVIDERS:
        raise ValueError(f"duplicate provider registration: {provider.provider_id}")
    _PROVIDERS[provider.provider_id] = provider


def freeze_providers() -> None:
    global _FROZEN
    _FROZEN = True


def resolve_provider(provider_id: str) -> InputProvider:
    try:
        return _PROVIDERS[provider_id]
    except KeyError as exc:
        raise ModelBlocked(f"input provider not registered: {provider_id}") from exc


def registered_provider_ids() -> tuple[str, ...]:
    return tuple(sorted(_PROVIDERS))


def load_provider_entry_points() -> int:
    """Discover and register external InputProvider plugins via fpe.providers entry_points."""
    from fpe.spi.discovery import discover_plugins

    loaded = 0
    for _name, provider_obj in sorted(discover_plugins("providers").items()):
        provider = (
            provider_obj()
            if callable(provider_obj) and not isinstance(provider_obj, InputProvider)
            else provider_obj
        )
        if not isinstance(provider, InputProvider):
            raise TypeError(f"Provider plugin {_name!r} does not satisfy InputProvider protocol")
        if provider.provider_id not in _PROVIDERS:
            register_provider(provider)
            loaded += 1
    return loaded
