"""Scan which models each engine can serve.

llama.cpp models come from ``models.ini`` and the GGUF cache. Splash models come from the local
Hugging Face cache, and splash's own ``/ready`` and ``/status`` say which model is loaded. Each
splash launch profile is a model of its own beside the base model it runs.
Scanning never starts an engine. ``build_catalog`` reads the files in a worker thread, so a slow
or stalled disk holds only that thread and the node keeps answering requests meanwhile.
"""

from __future__ import annotations

import asyncio
import configparser
import hashlib
import json
import logging
import os
import struct
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import aiohttp

from llm_home_lab_client.config import (
    MANAGED_KIND,
    SPLASH_ENGINE,
    EngineConfig,
    NodeConfig,
    Paths,
    SplashProfile,
)
from llm_home_lab_client.process import fetch_json, probe_status

LLAMA_ENGINE = "llama-cpp"
DEFAULT_CONTEXT_WINDOW = 4096
GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = frozenset({2, 3})
CONTEXT_KEY_SUFFIX = ".context_length"
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_INTEGER_TYPES = frozenset({4, 5, 10, 11})
GGUF_SCALARS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
GGUF_MAX_STRING = 1 << 20
TrainedContextReader = Callable[[Path], int | None]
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
        models = self.engines.get(engine, ())
        for model in models:
            if model.id == model_id:
                return model
        for model in models:
            if model_id in model.aliases:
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
    maximum_context_tokens: int | None = None


def _binary_available(command: tuple[str, ...]) -> bool:
    if not command:
        return False
    executable = command[0]
    if os.sep in executable or "/" in executable:
        path = Path(executable)
        return _checked(Path.is_file, path) and os.access(path, os.X_OK)
    return True


def _parse_context_size(raw: str) -> int | None:
    text = raw.strip().upper()
    if not text:
        return None
    multiplier = 1
    if text.endswith("K"):
        multiplier = 1024
        text = text[:-1]
    elif text.endswith("M"):
        multiplier = 1024 * 1024
        text = text[:-1]
    if not text.isdigit():
        return None
    value = int(text) * multiplier
    return value if value > 0 else None


def _configured_splash_context(command: tuple[str, ...]) -> int:
    for index, arg in enumerate(command):
        if arg == "--max-context" and index + 1 < len(command):
            parsed = _parse_context_size(command[index + 1])
            if parsed is not None:
                return parsed
        elif arg.startswith("--max-context="):
            parsed = _parse_context_size(arg.partition("=")[2])
            if parsed is not None:
                return parsed
    return DEFAULT_CONTEXT_WINDOW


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


def _resolve_hf_repo_gguf(hf_repo: str, hf_cache: Path) -> Path | None:
    repo_id = hf_repo.strip().split(":", 1)[0].strip()
    if "/" not in repo_id:
        return None
    repo_dir = hf_cache / f"models--{repo_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not _checked(Path.is_dir, snapshots):
        return None
    candidates = [
        path
        for path in _listing(snapshots, "*/*.gguf")
        if _checked(Path.is_file, path) and "mmproj" not in path.name.lower()
    ]
    if not candidates:
        candidates = [
            path for path in _listing(snapshots, "*/*.gguf") if _checked(Path.is_file, path)
        ]
    if not candidates:
        return None
    return max(candidates, key=_file_size)


def _strip_models_ini_preamble(raw: str) -> str:
    """Drop llama-server's top-level ``version = 1`` header lines before the first section.

    Non-comment lines without ``=`` stay intact so malformed files still fail to parse.
    """
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if stripped.startswith("["):
            return "".join(lines[index:])
        if "=" in stripped:
            continue
        return raw
    return raw


def _read_gguf_string(handle: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", handle.read(8))
    if length > GGUF_MAX_STRING:
        raise ValueError("GGUF string is implausibly long")
    return handle.read(length).decode("utf-8", errors="replace")


def _skip_gguf_array(handle: BinaryIO) -> None:
    (element_type,) = struct.unpack("<I", handle.read(4))
    (count,) = struct.unpack("<Q", handle.read(8))
    if element_type == GGUF_STRING:
        for _ in range(count):
            _read_gguf_string(handle)
    elif element_type in GGUF_SCALARS:
        handle.seek(count * struct.calcsize(GGUF_SCALARS[element_type]), 1)
    else:
        raise ValueError(f"unsupported GGUF array element type {element_type}")


def read_trained_context(path: Path) -> int | None:
    """Return the trained context window from a GGUF header (``<arch>.context_length``).

    Returns None when the file is missing, is not GGUF v2/v3, or does not declare the key. Only
    the header key/value section is read.
    """
    try:
        with path.open("rb") as handle:
            if handle.read(4) != GGUF_MAGIC:
                return None
            (version,) = struct.unpack("<I", handle.read(4))
            if version not in GGUF_VERSIONS:
                return None
            _, kv_count = struct.unpack("<QQ", handle.read(16))
            for _ in range(kv_count):
                key = _read_gguf_string(handle)
                (value_type,) = struct.unpack("<I", handle.read(4))
                if value_type == GGUF_STRING:
                    _read_gguf_string(handle)
                elif value_type == GGUF_ARRAY:
                    _skip_gguf_array(handle)
                elif value_type in GGUF_SCALARS:
                    fmt = GGUF_SCALARS[value_type]
                    (value,) = struct.unpack(fmt, handle.read(struct.calcsize(fmt)))
                    if (
                        key.endswith(CONTEXT_KEY_SUFFIX)
                        and value_type in GGUF_INTEGER_TYPES
                        and value > 0
                    ):
                        return int(value)
                else:
                    return None
    except (OSError, OverflowError, struct.error, ValueError):
        return None
    return None


def _option(section: Mapping[str, str], defaults: Mapping[str, str], *names: str) -> str | None:
    for source in (section, defaults):
        for name in names:
            if name in source:
                return source[name]
    return None


def _context_window(
    raw: str | None, model_path: Path, parallel: int, trained: TrainedContextReader
) -> int:
    """Explicit positive ``ctx-size`` or ``c`` is used as written. Otherwise the llama-server total
    is the trained per-slot window times the slot count. Raises ValueError when that is unknown."""
    if raw is not None:
        explicit = int(raw)
        if explicit > 0:
            return explicit
    per_slot = trained(model_path)
    if per_slot is None or per_slot < 1:
        raise ValueError("trained context window cannot be read and no positive ctx-size is set")
    return per_slot * parallel


def scan_llama_cpp(
    paths: Paths, loaded_model: str | None, trained: TrainedContextReader = read_trained_context
) -> tuple[Model, ...]:
    """Read ``models.ini`` presets. Each section is one model; ``np`` is its slot count."""
    if not _checked(Path.is_file, paths.models_ini):
        return ()
    parser = configparser.ConfigParser(interpolation=None)
    try:
        raw_text = paths.models_ini.read_text(encoding="utf-8")
        parser.read_string(_strip_models_ini_preamble(raw_text))
    except (configparser.Error, OSError, ValueError) as exc:
        LOG.error("models.ini is unreadable; no llama.cpp models are offered: %s", exc)
        return ()
    defaults: Mapping[str, str] = parser["*"] if parser.has_section("*") else {}

    models: list[Model] = []
    for section in parser.sections():
        if section == "*":
            continue
        section_spec = parser[section]
        raw_model = _option(section_spec, defaults, "model")
        raw_url = _option(section_spec, defaults, "model-url")
        raw_hf = _option(section_spec, defaults, "hf-repo")
        weights: Path | None = None
        if raw_model is not None:
            model_path = Path(raw_model).expanduser()
            weights = _resolve_weights(model_path, paths.gguf_cache)
        elif raw_url is not None:
            filename = Path(urlparse(raw_url.strip()).path).name
            if not filename:
                continue
            model_path = paths.gguf_cache / filename
            weights = _resolve_weights(model_path, paths.gguf_cache)
        elif raw_hf is not None:
            weights = _resolve_hf_repo_gguf(raw_hf, paths.hf_cache)
            model_path = weights if weights is not None else Path(raw_hf.strip())
        else:
            continue
        size_gb = round(_file_size(weights) / GIB, 2) if weights is not None else 0.0
        try:
            raw_parallel = _option(section_spec, defaults, "np", "parallel")
            parallel = int("1" if raw_parallel is None else raw_parallel)
            if parallel < 1:
                raise ValueError("slot count must be at least 1")
            context_window = _context_window(
                _option(section_spec, defaults, "ctx-size", "c"),
                weights if weights is not None else model_path,
                parallel,
                trained,
            )
            aliases_raw = _option(section_spec, defaults, "alias") or ""
            tool_calling_raw = _option(section_spec, defaults, "tool-calling") or "false"
            models.append(
                Model(
                    id=section,
                    presence="hot" if section == loaded_model else "cold",
                    weights_present=weights is not None,
                    aliases=tuple(a.strip() for a in aliases_raw.split(",") if a.strip()),
                    context_window=context_window,
                    parallel=parallel,
                    tool_calling=_flag(tool_calling_raw),
                    estimated_ram_gb=size_gb,
                    ram_measured=False,
                    model_path=str(weights if weights is not None else model_path),
                )
            )
        except ValueError as exc:
            LOG.error("models.ini section %s is skipped: %s", section, exc)
    return tuple(models)


def _resolve_splash_models_dir(hf_cache: Path) -> Path | None:
    env_dir = os.environ.get("SPLASH_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser() / "models"
    if len(hf_cache.parts) >= 4 and hf_cache.parts[-3:] == (".cache", "huggingface", "hub"):
        return hf_cache.parents[2] / "Library" / "Application Support" / "Splash" / "models"
    return None


def _scan_splash_assemblies(
    models_dir: Path,
    loaded_model: str | None,
    *,
    default_context_window: int,
    live_context_window: int | None,
) -> tuple[Model, ...]:
    resolved_dir = models_dir / ".resolved"
    models: list[Model] = []
    seen_ids: set[str] = set()
    for record_path in sorted(_listing(resolved_dir, "*/model.json")):
        if not _checked(Path.is_file, record_path):
            continue
        try:
            raw = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOG.error("splash model record %s is unreadable: %s", record_path, exc)
            continue
        if not isinstance(raw, dict):
            continue
        model_id = raw.get("model")
        if not isinstance(model_id, str) or not model_id.strip() or model_id in seen_ids:
            continue
        seen_ids.add(model_id)

        family = raw.get("family")
        aliases_list: list[str] = []
        if isinstance(family, str) and family.strip():
            for candidate in (family.strip().lower(), family.strip()):
                if candidate != model_id and candidate not in aliases_list:
                    aliases_list.append(candidate)
        aliases = tuple(aliases_list)

        files = raw.get("files")
        target_entries = [
            entry
            for key, entry in (files.items() if isinstance(files, dict) else ())
            if isinstance(key, str) and key.startswith("target/") and isinstance(entry, dict)
        ]
        weights_present = bool(target_entries) and all(
            isinstance(entry.get("path"), str) and _checked(Path.is_file, Path(entry["path"]))
            for entry in target_entries
        )
        size_bytes = sum(
            int(entry["bytes"])
            for entry in target_entries
            if isinstance(entry.get("bytes"), int) and entry["bytes"] > 0
        )

        is_hot = loaded_model is not None and (loaded_model == model_id or loaded_model in aliases)
        context_window = (
            live_context_window
            if is_hot and live_context_window is not None and live_context_window > 0
            else default_context_window
        )
        models.append(
            Model(
                id=model_id,
                presence="hot" if is_hot else "cold",
                weights_present=weights_present,
                aliases=aliases,
                context_window=context_window,
                parallel=1,
                tool_calling=True,
                estimated_ram_gb=round(size_bytes / GIB, 2),
                ram_measured=False,
                model_path=model_id,
            )
        )
    return tuple(models)


def scan_splash(
    hf_cache: Path,
    loaded_model: str | None,
    *,
    default_context_window: int = DEFAULT_CONTEXT_WINDOW,
    live_context_window: int | None = None,
    splash_models_dir: Path | None = None,
) -> tuple[Model, ...]:
    """List Splash models from Splash's installed assemblies, or fall back to the HF cache."""
    models_dir = (
        splash_models_dir if splash_models_dir is not None else _resolve_splash_models_dir(hf_cache)
    )
    if models_dir is not None and _checked(Path.is_dir, models_dir / ".resolved"):
        return _scan_splash_assemblies(
            models_dir,
            loaded_model,
            default_context_window=default_context_window,
            live_context_window=live_context_window,
        )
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
        context_window = (
            live_context_window
            if model_id == loaded_model
            and live_context_window is not None
            and live_context_window > 0
            else default_context_window
        )
        models.append(
            Model(
                id=model_id,
                presence="hot" if model_id == loaded_model else "cold",
                weights_present=bool(weights),
                aliases=(),
                context_window=context_window,
                parallel=1,
                tool_calling=False,
                estimated_ram_gb=round(size_bytes / GIB, 2),
                ram_measured=False,
                model_path=model_id,
            )
        )
    return tuple(models)


def _splash_profile_model(
    profile: SplashProfile,
    base: Model | None,
    launched_model: str | None,
    live_context_window: int | None,
) -> Model:
    is_hot = launched_model == profile.id
    files_present = all(_checked(Path.is_file, path) for path in profile.required_files)
    return Model(
        id=profile.id,
        presence="hot" if is_hot else "cold",
        weights_present=base is not None and base.weights_present and files_present,
        aliases=(),
        context_window=(
            live_context_window
            if is_hot and live_context_window is not None
            else _configured_splash_context(profile.command)
        ),
        parallel=1,
        tool_calling=base is not None and base.tool_calling,
        estimated_ram_gb=base.estimated_ram_gb if base is not None else 0.0,
        ram_measured=False,
        model_path=profile.base_model,
    )


def _scan_splash_engine(
    hf_cache: Path, engine: EngineConfig, launched_model: str | None, status: SplashStatus
) -> tuple[Model, ...]:
    """List the installed Splash models, then the launch profiles the node can offer.

    ``launched_model`` is the Splash model the node itself runs, if any. ``/status`` gives the base
    model's ID for every profile too, so the base of an offered profile counts as loaded only when
    the node launched it.
    """
    configured_window = _configured_splash_context(engine.command)
    installed = scan_splash(
        hf_cache,
        launched_model if launched_model is not None else status.model,
        default_context_window=configured_window,
        live_context_window=status.maximum_context_tokens,
    )
    taken = {name for model in installed for name in (model.id, *model.aliases)}
    offered: list[SplashProfile] = []
    for profile in engine.profiles:
        if profile.id in taken:
            LOG.error("splash profile %s is skipped: an installed model has that name", profile.id)
        elif _binary_available(profile.command):
            offered.append(profile)
    if launched_model is None:
        ambiguous = {profile.base_model for profile in offered}
        installed = tuple(
            replace(model, presence="cold", context_window=configured_window)
            if model.id in ambiguous
            else model
            for model in installed
        )
    by_id = {model.id: model for model in installed}
    profiles = (
        _splash_profile_model(
            profile, by_id.get(profile.base_model), launched_model, status.maximum_context_tokens
        )
        for profile in offered
    )
    return (*installed, *profiles)


async def fetch_splash_status(session: aiohttp.ClientSession, base_url: str) -> SplashStatus:
    """Ask splash whether it is ready and which model its ``/status`` reports as loaded."""
    ready = await probe_status(session, f"{base_url}/ready") == 200
    if not ready:
        return SplashStatus(ready=False, model=None)
    status = await fetch_json(session, f"{base_url}/status")
    model = status.get("model") if isinstance(status, dict) else None
    raw_ctx = status.get("maximum_context_tokens") if isinstance(status, dict) else None
    max_ctx = raw_ctx if type(raw_ctx) is int and raw_ctx > 0 else None
    return SplashStatus(
        ready=True,
        model=model if isinstance(model, str) else None,
        maximum_context_tokens=max_ctx,
    )


async def build_catalog(
    config: NodeConfig,
    session: aiohttp.ClientSession,
    active: tuple[str | None, str | None],
    trained: TrainedContextReader = read_trained_context,
) -> Catalog:
    """Scan every managed engine. ``active`` is the (engine, model) currently serving, if any.

    The file reads run in a worker thread; ``trained`` is called there too.
    """
    active_engine, active_model = active
    engines: dict[str, tuple[Model, ...]] = {}
    for name, engine in config.engines.items():
        if engine.kind != MANAGED_KIND:
            engines[name] = ()
        elif name == LLAMA_ENGINE:
            loaded = active_model if active_engine == name else None
            engines[name] = await asyncio.to_thread(scan_llama_cpp, config.paths, loaded, trained)
        elif name == SPLASH_ENGINE:
            if not _binary_available(engine.command):
                engines[name] = ()
                continue
            status = await fetch_splash_status(session, f"http://127.0.0.1:{engine.port}")
            engines[name] = await asyncio.to_thread(
                _scan_splash_engine,
                config.paths.hf_cache,
                engine,
                active_model if active_engine == name else None,
                status,
            )
        else:
            engines[name] = ()
    return Catalog(engines=engines)
