"""Splash launch profiles in node.toml, as asked for in issue #26.

The model ID, the two context windows and the adapter's file names are those of Qwen4 35B and its
three-pass loop adapter, read from Splash 1.9.3 on a 32 GB Mac mini.
"""

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from llm_home_lab_client.catalog import Catalog, Model, build_catalog
from llm_home_lab_client.config import EngineConfig, NodeConfig, SplashProfile, load_config
from llm_home_lab_client.node import NodeError, NodeService
from tests.support import (
    DEFAULT_MODEL,
    FAKE_ENGINE,
    free_port,
    make_config,
    running_node,
    settle,
)

REPO_NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"
HOLDER = "lab-gateway"
BASE = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
BASE_ALIAS = "qwen4-35b-a3b"
PROFILE = "qwen4-35b-a3b-loop-t3"
BASE_WINDOW = 1048576
PROFILE_WINDOW = 855232
FAKE_SPLASH = (sys.executable, str(FAKE_ENGINE), "--port", "{port}", "--ready-path", "/ready")


def _install(root: Path, model: str = BASE, family: str = "Qwen4-35B-A3B") -> tuple[Path, Path]:
    """Lay out a model as Splash installs it. Return the Hub cache and the weights file."""
    hub = root / "home" / ".cache" / "huggingface" / "hub"
    repo = "models--" + model.partition(":")[0].replace("/", "--")
    weights = hub / repo / "snapshots" / "rev1" / "part1.gguf"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"q" * 64)
    resolved = root / "home/Library/Application Support/Splash/models/.resolved"
    record = resolved / repo / "model.json"
    record.parent.mkdir(parents=True)
    files = {"target/part1.gguf": {"bytes": 21474836480, "path": str(weights)}}
    record.write_text(
        json.dumps({"family": family, "model": model, "files": files}), encoding="utf-8"
    )
    return hub, weights


def _install_adapter(root: Path) -> tuple[Path, ...]:
    folder = root / "adapter"
    folder.mkdir()
    files = (folder / "loop_adapter_mlx.json", folder / "loop_adapter_mlx.safetensors")
    for file in files:
        file.write_bytes(b"a")
    return files


def _splash_config(
    root: Path,
    hub: Path,
    profiles: tuple[SplashProfile, ...],
    *,
    port: int | None = None,
    command: tuple[str, ...] = ("splash", "serve", "--max-context", "1024K"),
) -> NodeConfig:
    config = make_config(root)
    splash = EngineConfig(
        name="splash",
        kind="managed",
        listen=f"http://127.0.0.1:{port or free_port()}",
        command=command,
        ready_path="/ready",
        profiles=profiles,
    )
    return replace(
        config,
        engines={**config.engines, "splash": splash},
        paths=replace(config.paths, hf_cache=hub),
    )


def _profile(required: tuple[Path, ...] = (), profile_id: str = PROFILE) -> SplashProfile:
    return SplashProfile(
        id=profile_id,
        base_model=BASE,
        command=("splash", "serve", "--max-context", str(PROFILE_WINDOW)),
        required_files=required,
    )


async def _scan(
    config: NodeConfig, active: tuple[str | None, str | None] = (None, None)
) -> Catalog:
    async with aiohttp.ClientSession() as session:
        return await build_catalog(config, session, active)


def test_a_profile_is_a_model_of_its_own_and_leaves_the_base_entry_as_it_was(
    tmp_path: Path,
) -> None:
    hub, _ = _install(tmp_path)
    adapter = _install_adapter(tmp_path)
    without = _splash_config(tmp_path, hub, ())
    with_profile = _splash_config(tmp_path, hub, (_profile(adapter),))

    before = asyncio.run(_scan(without)).engines["splash"]
    after = asyncio.run(_scan(with_profile)).engines["splash"]

    assert [model.id for model in before] == [BASE]
    assert after == (
        *before,
        Model(
            id=PROFILE,
            presence="cold",
            weights_present=True,
            aliases=(),
            context_window=PROFILE_WINDOW,
            parallel=1,
            tool_calling=True,
            estimated_ram_gb=20.0,
            ram_measured=False,
            model_path=BASE,
        ),
    )


@pytest.mark.parametrize("missing", ["base weights", "one required file"])
def test_a_profile_missing_any_of_its_files_has_no_weights_and_refuses_a_switch(
    tmp_path: Path, missing: str
) -> None:
    hub, weights = _install(tmp_path)
    adapter = _install_adapter(tmp_path)
    config = _splash_config(tmp_path, hub, (_profile(adapter),))
    (weights if missing == "base weights" else adapter[1]).unlink()

    async def scenario() -> tuple[Model | None, int]:
        async with running_node(config, boot=False) as node:
            with pytest.raises(NodeError) as refusal:
                _switch(node, PROFILE)
            return node._catalog.find("splash", PROFILE), refusal.value.status

    model, status = asyncio.run(scenario())

    assert model is not None
    assert model.weights_present is False
    assert status == 412


def test_a_profile_whose_base_model_is_not_installed_has_no_weights(tmp_path: Path) -> None:
    hub, _ = _install(tmp_path)
    profile = replace(_profile(), base_model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL")
    config = _splash_config(tmp_path, hub, (profile,))

    catalog = asyncio.run(_scan(config))

    model = catalog.find("splash", PROFILE)
    assert model is not None
    assert model.weights_present is False


@pytest.mark.parametrize("name", [BASE, BASE_ALIAS])
def test_a_profile_cannot_take_the_name_of_an_installed_model(tmp_path: Path, name: str) -> None:
    hub, _ = _install(tmp_path)
    config = _splash_config(tmp_path, hub, (_profile(profile_id=name),))

    catalog = asyncio.run(_scan(config))

    assert [model.id for model in catalog.engines["splash"]] == [BASE]


def _scan_beside_a_foreign_splash(root: Path, hub: Path, profile: SplashProfile) -> Catalog:
    """Scan while a Splash the node did not launch answers ``/status`` with the base model's ID."""
    app = web.Application()

    async def ready(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def status(request: web.Request) -> web.Response:
        return web.json_response({"model": BASE, "maximum_context_tokens": PROFILE_WINDOW})

    app.router.add_get("/ready", ready)
    app.router.add_get("/status", status)

    async def scenario() -> Catalog:
        async with TestServer(app) as server:
            return await _scan(_splash_config(root, hub, (profile,), port=server.port))

    return asyncio.run(scenario())


def test_a_splash_the_node_did_not_launch_makes_no_variant_hot(tmp_path: Path) -> None:
    hub, _ = _install(tmp_path)

    catalog = _scan_beside_a_foreign_splash(tmp_path, hub, _profile())

    assert [(m.id, m.presence, m.context_window) for m in catalog.engines["splash"]] == [
        (BASE, "cold", BASE_WINDOW),
        (PROFILE, "cold", PROFILE_WINDOW),
    ]


@pytest.mark.parametrize("skipped_for", ["a taken name", "a missing binary"])
def test_a_skipped_profile_leaves_its_base_model_to_splash_status(
    tmp_path: Path, skipped_for: str
) -> None:
    hub, _ = _install(tmp_path)
    profile = (
        _profile(profile_id=BASE_ALIAS)
        if skipped_for == "a taken name"
        else replace(_profile(), command=(str(tmp_path / "missing-splash"), "serve"))
    )

    catalog = _scan_beside_a_foreign_splash(tmp_path, hub, profile)

    assert [(m.id, m.presence, m.context_window) for m in catalog.engines["splash"]] == [
        (BASE, "hot", PROFILE_WINDOW)
    ]


def _switch(node: NodeService, model: str) -> int:
    code, _ = node.switch(
        engine="splash",
        model=model,
        holder=HOLDER,
        ttl_s=None,
        drain_timeout_s=None,
        warmup_timeout_s=None,
    )
    return code


def test_switching_between_the_base_model_and_a_profile_restarts_splash_with_its_own_command(
    tmp_path: Path,
) -> None:
    # Each command makes the fake report its own live window, so the window shows which one runs.
    # The fake takes no --max-context, so a window of 4096, the node's fallback, means "not loaded".
    hub, _ = _install(tmp_path)
    reports_base = (*FAKE_SPLASH, "--status-model", "{model_path}", "--status-context")
    profile = replace(_profile(), command=(*reports_base, str(PROFILE_WINDOW)))
    config = _splash_config(tmp_path, hub, (profile,), command=(*reports_base, str(BASE_WINDOW)))

    async def scenario() -> list[tuple[Any, ...]]:
        seen: list[tuple[Any, ...]] = []
        async with running_node(config) as node:
            for target in (BASE, PROFILE, BASE):
                assert _switch(node, target) == 202
                await settle(node)
                status = node.status()
                entries = node.capabilities()["engines"][2]["models"]
                seen.append(
                    (
                        status["state"],
                        status["active_model"],
                        {m["id"]: (m["presence"], m["context_window"]) for m in entries},
                    )
                )
        return seen

    seen = asyncio.run(scenario())

    base_runs = {BASE: ("hot", BASE_WINDOW), PROFILE: ("cold", 4096)}
    profile_runs = {BASE: ("cold", 4096), PROFILE: ("hot", PROFILE_WINDOW)}
    assert seen == [
        ("ready", BASE, base_runs),
        ("ready", PROFILE, profile_runs),
        ("ready", BASE, base_runs),
    ]


def test_an_installed_model_sharing_a_skipped_profiles_id_starts_with_the_engine_command(
    tmp_path: Path,
) -> None:
    other = "unsloth/Qwen4-4B-GGUF:UD-Q4_K_M"
    hub, _ = _install(tmp_path)
    _install(tmp_path, other, "Qwen4-4B")
    skipped = replace(
        _profile(profile_id=other), command=(*FAKE_SPLASH, "--status-context", str(PROFILE_WINDOW))
    )
    config = _splash_config(
        tmp_path,
        hub,
        (skipped,),
        command=(*FAKE_SPLASH, "--status-context", str(BASE_WINDOW)),
    )

    async def scenario() -> tuple[dict[str, Any], Model | None]:
        async with running_node(config) as node:
            assert _switch(node, other) == 202
            await settle(node)
            return node.status(), node._catalog.find("splash", other)

    status, model = asyncio.run(scenario())

    assert status["active_model"] == other
    assert model is not None
    assert (model.presence, model.context_window) == ("hot", BASE_WINDOW)


def test_a_profile_that_fails_to_start_returns_the_node_to_the_default_model(
    tmp_path: Path,
) -> None:
    hub, _ = _install(tmp_path)
    failing = replace(
        _profile(), command=(*FAKE_SPLASH, "--ready-after", "60", "--exit-after", "0")
    )
    config = _splash_config(tmp_path, hub, (failing,), command=FAKE_SPLASH)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        async with running_node(config) as node:
            assert _switch(node, BASE) == 202
            await settle(node)
            on_base = node.status()
            assert _switch(node, PROFILE) == 202
            await settle(node)
            return on_base, node.status()

    on_base, after = asyncio.run(scenario())

    assert on_base["active_model"] == BASE
    assert after["state"] == "ready"
    assert after["active_engine"] == "llama-cpp"
    assert after["active_model"] == DEFAULT_MODEL
    assert after["holder"] is None


def _load_with(tmp_path: Path, tables: str) -> NodeConfig:
    path = tmp_path / "node.toml"
    path.write_text(REPO_NODE_TOML.read_text(encoding="utf-8") + tables, encoding="utf-8")
    return load_config(path)


def test_profiles_are_read_from_node_toml(tmp_path: Path) -> None:
    tables = f"""
[engines.splash.profiles.{PROFILE}]
base_model = "{BASE}"
command = ["splash", "serve", "--model", "{{model_path}}"]
required_files = ["~/adapter/loop_adapter_mlx.json"]
"""

    config = _load_with(tmp_path, tables)

    assert config.managed_engine("splash").profiles == (
        SplashProfile(
            id=PROFILE,
            base_model=BASE,
            command=("splash", "serve", "--model", "{model_path}"),
            required_files=(Path.home() / "adapter" / "loop_adapter_mlx.json",),
        ),
    )


@pytest.mark.parametrize(
    ("table", "body"),
    [
        ("splash.profiles.loop", 'command = ["splash"]'),
        ("splash.profiles.loop", 'base_model = "org/base"'),
        ("splash.profiles.loop", 'base_model = "org/base"\ncommand = []'),
        ("splash.profiles.loop", 'base_model = "org/base"\ncommand = "splash"'),
        (
            "splash.profiles.loop",
            'base_model = "org/base"\ncommand = ["splash"]\nrequired_files = "/adapter"',
        ),
        (
            "splash.profiles.loop",
            'base_model = "org/base"\ncommand = ["splash"]\nrequired_file = ["/adapter"]',
        ),
        ('splash.profiles."org/base"', 'base_model = "org/base"\ncommand = ["splash"]'),
        ('splash.profiles.""', 'base_model = "org/base"\ncommand = ["splash"]'),
        ("llama-cpp.profiles.loop", 'base_model = "org/base"\ncommand = ["llama-server"]'),
    ],
)
def test_a_malformed_profile_is_refused_at_load(tmp_path: Path, table: str, body: str) -> None:
    with pytest.raises(ValueError, match="profiles"):
        _load_with(tmp_path, f"\n[engines.{table}]\n{body}\n")
