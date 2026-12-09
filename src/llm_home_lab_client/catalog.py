"""Scan which models each engine can serve.

llama.cpp models come from ``models.ini`` and the GGUF cache. Splash models come from the local
Hugging Face cache, and splash's own ``/ready`` and ``/status`` say which model is loaded.
Scanning never starts an engine.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import aiohttp

from llm_home_lab_client.config import MANAGED_KIND, NodeConfig, Paths
from llm_home_lab_client.process import fetch_json, probe_status

LLAMA_ENGINE = "llama-cpp"
SPLASH_ENGINE = "splash"
DEFAULT_CONTEXT_WINDOW = 4096
GIB = 1024**3
TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Model:
    """One model an engine can serve. Fields other than ``presence`` form the catalog identity."""

    id: str
    presence: str
    weights_present: bool
    aliases: tuple[str, ...]
    context_window: int
    parallel: int
    tool_calling: bool
    estimated_ram_gb: float
    ram_measured: bool
    model_path: str

    def to_contract(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "presence": self.presence,
            "weights_present": self.weights_present,
            "aliases": list(self.aliases),
            "context_window": self.context_window,
            "parallel": self.parallel,
            "tool_calling": self.tool_calling,
            "estimated_ram_gb": self.estimated_ram_gb,
            "ram_measured": self.ram_measured,
        }

    def identity(self) -> dict[str, Any]:
        identity = asdict(self)
        del identity["presence"]
        return identity


@dataclass(frozen=True)
class Catalog:
    engines: Mapping[str, tuple[Model, ...]]

    def find(self, engine: str, model_id: str) -> Model | None:
        for model in self.engines.get(engine, ()):
            if model.id == model_id:
                return model
        return None

    def revision(self) -> str:
        """Short digest of the catalog contents. Load state (presence) is not part of it."""
        payload = {
            name: [model.identity() for model in models]
            for name, models in sorted(self.engines.items())
        }
        encoded = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(encoded).hexdigest()[:12]


@dataclass(frozen=True)
class SplashStatus:
    ready: bool
    model: str | None


def _flag(value: str) -> bool:
    return value.strip().lower() in TRUE_WORDS


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _checked(check: Callable[[Path], bool], path: Path) -> bool:
    try:
        return check(path)
    except OSError as exc:
        LOG.error("catalog cannot read %s; treating it as absent: %s", path, exc)
        return False


def _listing(directory: Path, pattern: str) -> list[Path]:
    try:
        return list(directory.glob(pattern))
    except OSError as exc:
        LOG.error("catalog cannot list %s; treating it as empty: %s", directory, exc)
        return []


def _resolve_weights(model_path: Path, gguf_cache: Path) -> Path | None:
    if _checked(Path.is_file, model_path):
        return model_path
    cached = gguf_cache / model_path.name
    if _checked(Path.is_file, cached):
        return cached
    return None


def scan_llama_cpp(paths: Paths, loaded_model: str | None) -> tuple[Model, ...]:
    """Read ``models.ini`` presets. Each section is one model; ``np`` is its slot count."""
    if not _checked(Path.is_file, paths.models_ini):
        return ()
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(paths.models_ini, encoding="utf-8")
    except (configparser.Error, OSError, ValueError) as exc:
        LOG.error("models.ini is unreadable; no llama.cpp models are offered: %s", exc)
        return ()
    defaults = dict(parser["*"]) if parser.has_section("*") else {}

    models: list[Model] = []
    for section in parser.sections():
        if section == "*":
            continue
        spec = {**defaults, **dict(parser[section])}
        if "model" not in spec:
            continue
        model_path = Path(spec["model"]).expanduser()
        weights = _resolve_weights(model_path, paths.gguf_cache)
        size_gb = round(_file_size(weights) / GIB, 2) if weights is not None else 0.0
        try:
            context_window = int(spec.get("ctx-size", spec.get("c", DEFAULT_CONTEXT_WINDOW)))
            parallel = int(spec.get("np", spec.get("parallel", "1")))
            if context_window < 1 or parallel < 1:
                raise ValueError("context window and slot count must be at least 1")
            models.append(
                Model(
                    id=section,
                    presence="hot" if section == loaded_model else "cold",
                    weights_present=weights is not None,
                    aliases=tuple(a.strip() for a in spec.get("alias", "").split(",") if a.strip()),
                    context_window=context_window,
                    parallel=parallel,
                    tool_calling=_flag(spec.get("tool-calling", "false")),
                    estimated_ram_gb=size_gb,
                    ram_measured=False,
                    model_path=str(weights if weights is not None else model_path),
                )
            )
        except ValueError as exc:
            LOG.error("models.ini section %s is skipped: %s", section, exc)
    return tuple(models)


def scan_splash(hf_cache: Path, loaded_model: str | None) -> tuple[Model, ...]:
    """List models in the Hugging Face cache (``models--org--name`` directories)."""
    if not _checked(Path.is_dir, hf_cache):
        return ()
    models: list[Model] = []
    for entry in sorted(_listing(hf_cache, "models--*")):
        if not _checked(Path.is_dir, entry):
            continue
        model_id = entry.name.removeprefix("models--").replace("--", "/")
        snapshots = entry / "snapshots"
        weights = _checked(Path.is_dir, snapshots) and any(
            _checked(Path.is_file, p) for p in _listing(snapshots, "*/*")
        )
        blobs = entry / "blobs"
        size_bytes = (
            sum(_file_size(p) for p in _listing(blobs, "*") if _checked(Path.is_file, p))
            if _checked(Path.is_dir, blobs)
            else 0
        )
        models.append(
            Model(
                id=model_id,
                presence="hot" if model_id == loaded_model else "cold",
                weights_present=bool(weights),
                aliases=(),
                context_window=DEFAULT_CONTEXT_WINDOW,
                parallel=1,
                tool_calling=False,
                estimated_ram_gb=round(size_bytes / GIB, 2),
                ram_measured=False,
                model_path=model_id,
            )
        )
    return tuple(models)


async def fetch_splash_status(session: aiohttp.ClientSession, base_url: str) -> SplashStatus:
    """Ask splash whether it is ready and which model its ``/status`` reports as loaded."""
    ready = await probe_status(session, f"{base_url}/ready") == 200
    if not ready:
        return SplashStatus(ready=False, model=None)
    status = await fetch_json(session, f"{base_url}/status")
    model = status.get("model") if isinstance(status, dict) else None
    return SplashStatus(ready=True, model=model if isinstance(model, str) else None)


async def build_catalog(
    config: NodeConfig,
    session: aiohttp.ClientSession,
    active: tuple[str | None, str | None],
) -> Catalog:
    """Scan every managed engine. ``active`` is the (engine, model) currently serving, if any."""
    active_engine, active_model = active
    engines: dict[str, tuple[Model, ...]] = {}
    for name, engine in config.engines.items():
        if engine.kind != MANAGED_KIND:
            engines[name] = ()
        elif name == LLAMA_ENGINE:
            loaded = active_model if active_engine == name else None
            engines[name] = scan_llama_cpp(config.paths, loaded)
        elif name == SPLASH_ENGINE:
            status = await fetch_splash_status(session, f"http://127.0.0.1:{engine.port}")
            loaded = active_model if active_engine == name else status.model
            engines[name] = scan_splash(config.paths.hf_cache, loaded)
        else:
            engines[name] = ()
    return Catalog(engines=engines)
