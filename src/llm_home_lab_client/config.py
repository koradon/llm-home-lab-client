"""Load node.toml into the typed settings the node supervisor runs on.

The bearer token is never stored in node.toml. ``node.token_env`` names the environment
variable that holds it.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from llm_home_lab_client.contract import TimingCeilings, timing_ceilings

LOG = logging.getLogger(__name__)
MANAGED_KIND = "managed"
SPLASH_ENGINE = "splash"
LOOPBACK_NAME = "localhost"
DEFAULT_IDLE_READ_TIMEOUT_S = 300.0
BREW_FORMULA = re.compile(r"[A-Za-z0-9][A-Za-z0-9@+._/-]*")


@dataclass(frozen=True)
class Policy:
    default_engine: str
    default_model: str
    default_holder_ttl_s: int
    drain_timeout_s: int
    warm_switch_timeout_s: int
    cold_warmup_timeout_s: int


@dataclass(frozen=True)
class SplashProfile:
    """A second way to launch a Splash model, offered as a model of its own named ``id``."""

    id: str
    base_model: str
    command: tuple[str, ...]
    required_files: tuple[Path, ...] = ()


@dataclass(frozen=True)
class EngineConfig:
    name: str
    kind: str
    listen: str
    command: tuple[str, ...]
    ready_path: str
    profiles: tuple[SplashProfile, ...] = ()

    @property
    def port(self) -> int:
        port = urlsplit(self.listen).port
        if port is None:
            raise ValueError(f"engine {self.name} listen URL has no port: {self.listen}")
        return port

    def for_model(self, model_id: str, model_path: str) -> EngineConfig:
        """Return the engine as launched for a catalog model: a profile brings its own command.

        The ID alone is not enough: an installed model that shares a skipped profile's ID keeps
        the engine's command. Its ``model_path`` is its own ID, never the profile's base model.
        """
        for profile in self.profiles:
            if profile.id == model_id and profile.base_model == model_path:
                return replace(self, command=profile.command)
        return self


@dataclass(frozen=True)
class Paths:
    models_ini: Path
    gguf_cache: Path
    hf_cache: Path


@dataclass(frozen=True)
class NodeConfig:
    contract_version: str
    node_id: str
    base_url: str
    listen_host: str
    listen_port: int
    gateway_url: str
    token_env: str
    brew_timeout_s: float
    policy: Policy
    engines: dict[str, EngineConfig]
    paths: Paths
    allow_unauthenticated: bool = False
    idle_read_timeout_s: float = DEFAULT_IDLE_READ_TIMEOUT_S
    brew_upgrade: tuple[str, ...] = ()

    @property
    def listens_on_loopback(self) -> bool:
        """Whether ``listen_host`` is ``localhost`` or a loopback IP address.

        Any other host name counts as reachable from outside, since the name is not resolved.
        """
        if self.listen_host.lower() == LOOPBACK_NAME:
            return True
        try:
            return ipaddress.ip_address(self.listen_host).is_loopback
        except ValueError:
            return False

    def managed_engine(self, name: str) -> EngineConfig:
        """Return a managed engine by name; raise KeyError for unknown or observed engines."""
        engine = self.engines.get(name)
        if engine is None or engine.kind != MANAGED_KIND:
            raise KeyError(name)
        return engine


def _strings(where: str, value: Any) -> tuple[str, ...]:
    # A bare string would otherwise be read as one item per character.
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{where} must be a list of non-empty strings, not {value!r}")
    return tuple(value)


def _splash_profile(profile_id: str, spec: Any) -> SplashProfile:
    where = f"engines.{SPLASH_ENGINE}.profiles.{profile_id}"
    if not profile_id.strip():
        raise ValueError(f"engines.{SPLASH_ENGINE}.profiles has a profile with an empty ID")
    if not isinstance(spec, dict):
        raise ValueError(f"{where} must be a table, not {spec!r}")
    # A misspelled required_files would otherwise offer a profile whose files are missing.
    unknown = sorted(spec.keys() - {"base_model", "command", "required_files"})
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")
    base_model = spec.get("base_model")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError(f"{where}.base_model must name a Splash model, not {base_model!r}")
    command = _strings(f"{where}.command", spec.get("command"))
    if not command:
        raise ValueError(f"{where}.command must not be empty")
    required_files = _strings(f"{where}.required_files", spec.get("required_files", []))
    return SplashProfile(
        id=profile_id,
        base_model=base_model,
        command=command,
        required_files=tuple(Path(item).expanduser() for item in required_files),
    )


def _profiles(name: str, spec: dict[str, Any]) -> tuple[SplashProfile, ...]:
    raw = spec.get("profiles")
    if raw is None:
        return ()
    if name != SPLASH_ENGINE or spec["kind"] != MANAGED_KIND:
        raise ValueError(
            f"engines.{name}.profiles is not supported: only a managed {SPLASH_ENGINE} has profiles"
        )
    if not isinstance(raw, dict):
        raise ValueError(f"engines.{name}.profiles must be a table, not {raw!r}")
    profiles = tuple(_splash_profile(profile_id, table) for profile_id, table in raw.items())
    base_models = {profile.base_model for profile in profiles}
    for profile in profiles:
        if profile.id in base_models:
            raise ValueError(
                f"engines.{name}.profiles.{profile.id} has the ID of a base model; "
                "a profile needs an ID of its own"
            )
    return profiles


def _engine(name: str, spec: dict[str, Any]) -> EngineConfig:
    return EngineConfig(
        name=name,
        kind=str(spec["kind"]),
        listen=str(spec["listen"]),
        command=tuple(str(part) for part in spec.get("command", [])),
        ready_path=str(spec.get("ready_path", "/health")),
        profiles=_profiles(name, spec),
    )


def _seconds_within(name: str, value: int, ceiling: int) -> int:
    bounded = max(1, min(value, ceiling))
    if bounded != value:
        LOG.warning("policy.%s = %s is outside 1..%s; using %s", name, value, ceiling, bounded)
    return bounded


def _bound_policy(policy: Policy, ceilings: TimingCeilings) -> Policy:
    """Clamp each policy timing to the contract's range for the request field it fills.

    The gateway sends these values back as switch and vacate fields, so a value above the
    maximum would get every such request refused with 400.
    """
    return replace(
        policy,
        default_holder_ttl_s=_seconds_within(
            "default_holder_ttl_s", policy.default_holder_ttl_s, ceilings.holder_ttl_s
        ),
        drain_timeout_s=_seconds_within(
            "drain_timeout_s", policy.drain_timeout_s, ceilings.drain_timeout_s
        ),
        warm_switch_timeout_s=_seconds_within(
            "warm_switch_timeout_s", policy.warm_switch_timeout_s, ceilings.warmup_timeout_s
        ),
        cold_warmup_timeout_s=_seconds_within(
            "cold_warmup_timeout_s", policy.cold_warmup_timeout_s, ceilings.warmup_timeout_s
        ),
    )


def _allow_unauthenticated(proxy: dict[str, Any]) -> bool:
    value = proxy.get("allow_unauthenticated", False)
    # A quoted "false" would be truthy, so only a TOML boolean is accepted.
    if not isinstance(value, bool):
        raise ValueError(f"proxy.allow_unauthenticated must be true or false, not {value!r}")
    return value


def _idle_read_timeout(proxy: dict[str, Any]) -> float:
    value = proxy.get("idle_read_timeout_s", DEFAULT_IDLE_READ_TIMEOUT_S)
    # bool is an int, so true would otherwise read as one second.
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"proxy.idle_read_timeout_s must be a positive number of seconds, not {value!r}"
        )
    return float(value)


def _brew_upgrade(node: dict[str, Any]) -> tuple[str, ...]:
    value = node.get("brew_upgrade", [])
    # A bare string would otherwise be read as one formula per character.
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError(f"node.brew_upgrade must be a list of formula names, not {value!r}")
    for name in value:
        # brew would read a name starting with "-" as an option.
        if not BREW_FORMULA.fullmatch(name):
            raise ValueError(f"node.brew_upgrade has an invalid formula name: {name!r}")
    return tuple(value)


def load_config(path: Path) -> NodeConfig:
    """Parse node.toml at ``path``, check the policy names a managed engine, bound its timings."""
    with path.open("rb") as handle:
        raw: dict[str, Any] = tomllib.load(handle)

    node = raw["node"]
    proxy = raw["proxy"]
    paths = raw["paths"]
    policy = _bound_policy(Policy(**raw["policy"]), timing_ceilings())
    engines = {name: _engine(name, spec) for name, spec in raw["engines"].items()}

    default = engines.get(policy.default_engine)
    if default is None or default.kind != MANAGED_KIND:
        raise ValueError(f"policy.default_engine {policy.default_engine!r} is not managed")

    return NodeConfig(
        contract_version=str(node["contract_version"]),
        node_id=str(node["node_id"]),
        base_url=str(node["base_url"]),
        listen_host=str(proxy["listen_host"]),
        listen_port=int(proxy["listen_port"]),
        gateway_url=str(raw["gateway"]["url"]),
        token_env=str(node.get("token_env", "")),
        brew_timeout_s=float(node["brew_timeout_s"]),
        policy=policy,
        engines=engines,
        paths=Paths(
            models_ini=Path(str(paths["models_ini"])).expanduser(),
            gguf_cache=Path(str(paths["gguf_cache"])).expanduser(),
            hf_cache=Path(str(paths["hf_cache"])).expanduser(),
        ),
        allow_unauthenticated=_allow_unauthenticated(proxy),
        idle_read_timeout_s=_idle_read_timeout(proxy),
        brew_upgrade=_brew_upgrade(node),
    )
