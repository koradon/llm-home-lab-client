"""Load node.toml into the typed settings the node supervisor runs on.

The bearer token is never stored in node.toml. ``node.token_env`` names the environment
variable that holds it.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MANAGED_KIND = "managed"


@dataclass(frozen=True)
class Policy:
    default_engine: str
    default_model: str
    default_holder_ttl_s: int
    drain_timeout_s: int
    warm_switch_timeout_s: int
    cold_warmup_timeout_s: int


@dataclass(frozen=True)
class EngineConfig:
    name: str
    kind: str
    listen: str
    command: tuple[str, ...]
    ready_path: str

    @property
    def port(self) -> int:
        port = urlsplit(self.listen).port
        if port is None:
            raise ValueError(f"engine {self.name} listen URL has no port: {self.listen}")
        return port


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

    def managed_engine(self, name: str) -> EngineConfig:
        """Return a managed engine by name; raise KeyError for unknown or observed engines."""
        engine = self.engines.get(name)
        if engine is None or engine.kind != MANAGED_KIND:
            raise KeyError(name)
        return engine


def _engine(name: str, spec: dict[str, Any]) -> EngineConfig:
    return EngineConfig(
        name=name,
        kind=str(spec["kind"]),
        listen=str(spec["listen"]),
        command=tuple(str(part) for part in spec.get("command", [])),
        ready_path=str(spec.get("ready_path", "/health")),
    )


def load_config(path: Path) -> NodeConfig:
    """Parse node.toml at ``path`` and check the policy names a managed engine."""
    with path.open("rb") as handle:
        raw: dict[str, Any] = tomllib.load(handle)

    node = raw["node"]
    proxy = raw["proxy"]
    paths = raw["paths"]
    policy = Policy(**raw["policy"])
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
    )
