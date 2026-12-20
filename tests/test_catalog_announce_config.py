import asyncio
import json
import os
import threading
from dataclasses import replace
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from llm_home_lab_client.announce import (
    AnnounceError,
    announce_with_retry,
    build_payload,
    send_announce,
)
from llm_home_lab_client.catalog import (
    Catalog,
    build_catalog,
    fetch_splash_status,
    scan_llama_cpp,
    scan_splash,
)
from llm_home_lab_client.config import EngineConfig, NodeConfig, Paths, load_config
from llm_home_lab_client.contract import load_contract, validate_request_body
from tests.support import (
    DEFAULT_MODEL,
    MISSING_MODEL,
    SECOND_MODEL,
    SLOW_MODEL,
    TRAINED_PER_SLOT,
    make_config,
    running_node,
    supplied_trained_context,
    write_catalog,
)

REPO_NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"


def test_llama_preset_reports_the_full_slot_count_and_weights(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)

    models = {
        m.id: m
        for m in scan_llama_cpp(paths, loaded_model=DEFAULT_MODEL, trained=supplied_trained_context)
    }

    assert models[DEFAULT_MODEL].parallel == 8
    assert models[DEFAULT_MODEL].context_window == 32768
    assert models[DEFAULT_MODEL].aliases == ("gemma-4-e4b-it",)
    assert models[DEFAULT_MODEL].tool_calling is True
    assert models[DEFAULT_MODEL].presence == "hot"
    assert models[DEFAULT_MODEL].weights_present is True
    assert models[MISSING_MODEL].weights_present is False
    assert models[MISSING_MODEL].presence == "cold"
    assert models[SECOND_MODEL].tool_calling is False


def test_missing_models_ini_is_an_empty_catalog(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)
    paths.models_ini.unlink()

    assert scan_llama_cpp(paths, loaded_model=None, trained=supplied_trained_context) == ()


def test_revision_tracks_contents_but_not_load_state(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)
    hot = Catalog(
        {
            "llama-cpp": scan_llama_cpp(
                paths, loaded_model=DEFAULT_MODEL, trained=supplied_trained_context
            )
        }
    )
    cold = Catalog(
        {"llama-cpp": scan_llama_cpp(paths, loaded_model=None, trained=supplied_trained_context)}
    )

    paths.models_ini.write_text(
        paths.models_ini.read_text(encoding="utf-8").replace("np = 8", "np = 4"),
        encoding="utf-8",
    )
    changed = Catalog(
        {
            "llama-cpp": scan_llama_cpp(
                paths, loaded_model=DEFAULT_MODEL, trained=supplied_trained_context
            )
        }
    )

    assert hot.revision() == cold.revision()
    assert changed.revision() != hot.revision()


def test_splash_scan_lists_hugging_face_cache_models(tmp_path: Path) -> None:
    hf = tmp_path / "hf"
    snapshot = hf / "models--org--small" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"w")
    blobs = hf / "models--org--small" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "blob1").write_bytes(b"w" * 8)

    models = scan_splash(hf, loaded_model="org/small")

    assert [m.id for m in models] == ["org/small"]
    assert models[0].weights_present is True
    assert models[0].presence == "hot"


def test_splash_status_reads_ready_and_the_loaded_model() -> None:
    app = web.Application()

    async def ready(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def status(request: web.Request) -> web.Response:
        return web.json_response({"model": "org/small"})

    app.router.add_get("/ready", ready)
    app.router.add_get("/status", status)

    async def scenario() -> tuple[bool, str | None]:
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            base = str(server.make_url("")).rstrip("/")
            result = await fetch_splash_status(session, base)
            return result.ready, result.model

    assert asyncio.run(scenario()) == (True, "org/small")


def test_splash_status_is_not_ready_when_ready_answers_503() -> None:
    app = web.Application()

    async def ready(request: web.Request) -> web.Response:
        return web.json_response({"status": "loading"}, status=503)

    app.router.add_get("/ready", ready)

    async def scenario() -> tuple[bool, str | None]:
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            base = str(server.make_url("")).rstrip("/")
            result = await fetch_splash_status(session, base)
            return result.ready, result.model

    assert asyncio.run(scenario()) == (False, None)


def test_announce_payload_matches_the_contract(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    payload = build_payload(config, "abc123def456", "startup")

    validate_request_body(load_contract(), "/v1/nodes/announce", "post", payload)
    assert payload["reason"] == "startup"


def test_announce_posts_the_bearer_and_accepts_202(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    payload = build_payload(config, "abc123def456", "startup")
    seen: dict[str, object] = {}

    async def announce(request: web.Request) -> web.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = await request.json()
        return web.Response(status=202)

    app = web.Application()
    app.router.add_post("/v1/nodes/announce", announce)

    async def scenario() -> None:
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            gateway = str(server.make_url("")).rstrip("/")
            await send_announce(session, gateway, "shared-token", payload)

    asyncio.run(scenario())

    assert seen == {"auth": "Bearer shared-token", "body": payload}


def test_announce_refusal_raises_and_retry_gives_up(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    payload = build_payload(config, "abc123def456", "catalog-change")
    app = web.Application()

    async def refuse(request: web.Request) -> web.Response:
        return web.json_response({"error": {"code": "invalid_bearer", "message": "no"}}, status=403)

    app.router.add_post("/v1/nodes/announce", refuse)

    async def scenario() -> bool:
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            gateway = str(server.make_url("")).rstrip("/")
            with pytest.raises(AnnounceError, match="403"):
                await send_announce(session, gateway, "bad", payload)
            return await announce_with_retry(
                session, gateway, "bad", payload, attempts=2, delay_s=0
            )

    assert asyncio.run(scenario()) is False


def test_repository_node_toml_loads_with_generic_hosts_and_managed_default() -> None:
    config = load_config(REPO_NODE_TOML)

    assert config.policy.default_engine == "llama-cpp"
    assert config.managed_engine("llama-cpp").port == 18000
    assert config.managed_engine("splash").port == 18081
    assert config.listen_port == 8081
    assert config.gateway_url == "http://gateway.example:8080"
    assert config.token_env == "LLM_HOME_LAB_TOKEN"


def _config_with_brew_line(tmp_path: Path, line: str) -> NodeConfig:
    text = REPO_NODE_TOML.read_text(encoding="utf-8")
    path = tmp_path / "node.toml"
    path.write_text(text.replace("brew_upgrade = []", line), encoding="utf-8")
    return load_config(path)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('brew_upgrade = ["llama.cpp", "homebrew/core/ggml"]', ("llama.cpp", "homebrew/core/ggml")),
        ("", ()),
    ],
)
def test_brew_upgrade_is_read_from_the_node_section(
    tmp_path: Path, line: str, expected: tuple[str, ...]
) -> None:
    config = _config_with_brew_line(tmp_path, line)

    assert config.brew_upgrade == expected


@pytest.mark.parametrize("value", ['"ggml"', '["--greedy"]', '[""]', "[42]", '["llama.cpp ggml"]'])
def test_a_brew_upgrade_that_is_not_a_list_of_formula_names_is_refused(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(ValueError, match="brew_upgrade"):
        _config_with_brew_line(tmp_path, f"brew_upgrade = {value}")


def test_observed_engine_cannot_be_the_default(tmp_path: Path) -> None:
    text = REPO_NODE_TOML.read_text(encoding="utf-8").replace(
        'default_engine = "llama-cpp"', 'default_engine = "external"'
    )
    path = tmp_path / "node.toml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="not managed"):
        load_config(path)


def test_observed_engine_is_not_launchable() -> None:
    config = load_config(REPO_NODE_TOML)

    with pytest.raises(KeyError):
        config.managed_engine("external")


def test_models_ini_sections_below_one_are_skipped(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)
    model = str(tmp_path / "missing.gguf")
    paths.models_ini.write_text(
        f"[zero-ctx]\nmodel = {model}\nc = 0\n\n"
        f"[zero-slots]\nmodel = {model}\nnp = 0\n\n"
        f"[negative-slots]\nmodel = {model}\nnp = -2\n\n"
        f"[plain]\nmodel = {model}\n",
        encoding="utf-8",
    )

    models = scan_llama_cpp(paths, loaded_model=None, trained=supplied_trained_context)

    # A zero or missing window uses the trained per-slot window times the slot count; a slot count
    # below one skips the section.
    assert [m.id for m in models] == ["zero-ctx", "plain"]
    assert [m.context_window for m in models] == [131072, 131072]
    assert [m.parallel for m in models] == [1, 1]


def test_splash_is_probed_on_loopback_when_its_listen_names_another_host(tmp_path: Path) -> None:
    hf = tmp_path / "hf"
    snapshot = hf / "models--org--small" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"w")
    app = web.Application()

    async def ready(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def status(request: web.Request) -> web.Response:
        return web.json_response({"model": "org/small"})

    app.router.add_get("/ready", ready)
    app.router.add_get("/status", status)

    async def scenario() -> Catalog:
        async with TestServer(app) as server:
            config = make_config(tmp_path)
            splash = EngineConfig(
                name="splash",
                kind="managed",
                listen=f"http://node-a.example:{server.port}",
                command=("splash-server",),
                ready_path="/ready",
            )
            config = replace(
                config,
                engines={**config.engines, "splash": splash},
                paths=replace(config.paths, hf_cache=hf),
            )
            async with aiohttp.ClientSession() as session:
                return await build_catalog(config, session, (None, None))

    catalog = asyncio.run(scenario())

    assert [(m.id, m.presence) for m in catalog.engines["splash"]] == [("org/small", "hot")]


def test_an_unreadable_model_path_counts_as_absent_and_other_models_still_scan(
    tmp_path: Path,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("permission bits do not block root")
    paths = write_catalog(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "blocked.gguf").write_bytes(b"b")
    locked.chmod(0)
    try:
        paths.models_ini.write_text(
            paths.models_ini.read_text(encoding="utf-8")
            + f"\n[blocked]\nmodel = {locked / 'blocked.gguf'}\n",
            encoding="utf-8",
        )
        models = scan_llama_cpp(paths, loaded_model=None, trained=supplied_trained_context)
    finally:
        locked.chmod(0o755)

    by_id = {m.id: m for m in models}
    assert DEFAULT_MODEL in by_id
    assert SECOND_MODEL in by_id
    assert by_id["blocked"].weights_present is False


def test_the_node_starts_when_a_model_path_is_unreadable(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("permission bits do not block root")
    config = make_config(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "blocked.gguf").write_bytes(b"b")
    locked.chmod(0)
    try:
        config.paths.models_ini.write_text(
            config.paths.models_ini.read_text(encoding="utf-8")
            + f"\n[blocked]\nmodel = {locked / 'blocked.gguf'}\n",
            encoding="utf-8",
        )

        async def scenario() -> tuple[str, str | None]:
            async with running_node(config) as node:
                return node.state, node.status()["active_model"]

        state, active = asyncio.run(scenario())
    finally:
        locked.chmod(0o755)

    assert state == "ready"
    assert active == DEFAULT_MODEL


def test_models_ini_with_version_header_hf_repo_and_model_url_scans_real_presets(
    tmp_path: Path,
) -> None:
    gguf_cache = tmp_path / "llama-cache"
    gguf_cache.mkdir()
    url_file = gguf_cache / "Hy-MT2-30B-A3B-Q4_K_M.gguf"
    url_file.write_bytes(b"u" * 1024)
    explicit_file = gguf_cache / "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
    explicit_file.write_bytes(b"g" * 2048)

    hf_cache = tmp_path / "hf-cache"
    snap = hf_cache / "models--google--gemma-4-E4B-it-qat-q4_0-gguf" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    hf_weights = snap / "gemma-4-e4b-qat-q4_0.gguf"
    hf_weights.write_bytes(b"h" * 4096)
    (snap / "mmproj-gemma-4-e4b.gguf").write_bytes(b"m" * 512)

    ini = tmp_path / "models.ini"
    ini.write_text(
        "\n".join(
            [
                "# Real llama-server preset header",
                "version = 1",
                "",
                "[gemma-4-e4b]",
                "hf-repo = google/gemma-4-E4B-it-qat-q4_0-gguf",
                "ctx-size = 1048576",
                "parallel = 8",
                "",
                "[gemma-4-26B-A4B-it]",
                f"model = {explicit_file}",
                "parallel = 2",
                "ctx-size = 524288",
                "",
                "[Hy-MT2-30B-A3B]",
                "model-url = https://huggingface.co/org/repo/resolve/rev/Hy-MT2-30B-A3B-Q4_K_M.gguf",
                "ctx-size = 8192",
                "parallel = 4",
                "",
                "[missing-hf]",
                "hf-repo = org/not-downloaded",
                "ctx-size = 16384",
                "parallel = 2",
                "",
                "[missing-url]",
                "model-url = https://huggingface.co/org/repo/resolve/rev/absent.gguf",
                "ctx-size = 16384",
                "parallel = 2",
            ]
        ),
        encoding="utf-8",
    )
    paths = Paths(models_ini=ini, gguf_cache=gguf_cache, hf_cache=hf_cache)

    models = scan_llama_cpp(paths, loaded_model="gemma-4-e4b", trained=supplied_trained_context)

    by_id = {m.id: m for m in models}
    assert set(by_id) == {
        "gemma-4-e4b",
        "gemma-4-26B-A4B-it",
        "Hy-MT2-30B-A3B",
        "missing-hf",
        "missing-url",
    }
    assert by_id["gemma-4-e4b"].weights_present is True
    assert by_id["gemma-4-e4b"].parallel == 8
    assert by_id["gemma-4-e4b"].context_window == 1048576
    assert by_id["gemma-4-e4b"].presence == "hot"
    assert by_id["gemma-4-e4b"].model_path == str(hf_weights)
    assert by_id["Hy-MT2-30B-A3B"].weights_present is True
    assert by_id["Hy-MT2-30B-A3B"].model_path == str(url_file)
    assert by_id["gemma-4-26B-A4B-it"].weights_present is True
    assert by_id["missing-hf"].weights_present is False
    assert by_id["missing-url"].weights_present is False


def test_build_catalog_hides_splash_models_when_splash_binary_path_is_absent(
    tmp_path: Path,
) -> None:
    hf = tmp_path / "hf"
    snap = hf / "models--google--gemma-4-E4B-it-qat-q4_0-gguf" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "gemma.gguf").write_bytes(b"g" * 16)
    config = make_config(tmp_path)
    splash = EngineConfig(
        name="splash",
        kind="managed",
        listen="http://127.0.0.1:18000",
        command=(str(tmp_path / "missing-splash-bin"), "serve", "--max-context", "128K"),
        ready_path="/ready",
    )
    config = replace(
        config,
        engines={**config.engines, "splash": splash},
        paths=replace(config.paths, hf_cache=hf),
    )

    async def scenario() -> Catalog:
        async with aiohttp.ClientSession() as session:
            return await build_catalog(config, session, (None, None))

    catalog = asyncio.run(scenario())

    assert catalog.engines["splash"] == ()


def test_build_catalog_uses_splash_max_context_flag_and_live_maximum_context_tokens(
    tmp_path: Path,
) -> None:
    hf = tmp_path / "hf"
    for repo in ("models--unsloth--Qwen4-35B-A3B-GGUF", "models--org--other"):
        snap = hf / repo / "snapshots" / "rev1"
        snap.mkdir(parents=True)
        (snap / "weights.gguf").write_bytes(b"w" * 16)

    app = web.Application()

    async def ready(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def status(request: web.Request) -> web.Response:
        return web.json_response(
            {"model": "unsloth/Qwen4-35B-A3B-GGUF", "maximum_context_tokens": 131072}
        )

    app.router.add_get("/ready", ready)
    app.router.add_get("/status", status)

    async def scenario() -> Catalog:
        async with TestServer(app) as server:
            config = make_config(tmp_path)
            splash = EngineConfig(
                name="splash",
                kind="managed",
                listen=f"http://127.0.0.1:{server.port}",
                command=("splash", "serve", "--max-context", "64K"),
                ready_path="/ready",
            )
            config = replace(
                config,
                engines={**config.engines, "splash": splash},
                paths=replace(config.paths, hf_cache=hf),
            )
            async with aiohttp.ClientSession() as session:
                return await build_catalog(config, session, (None, None))

    catalog = asyncio.run(scenario())
    by_id = {m.id: m for m in catalog.engines["splash"]}

    assert by_id["unsloth/Qwen4-35B-A3B-GGUF"].context_window == 131072
    assert by_id["unsloth/Qwen4-35B-A3B-GGUF"].presence == "hot"
    assert by_id["org/other"].context_window == 65536


def test_catalog_find_resolves_aliases(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)
    models = scan_llama_cpp(paths, loaded_model=None, trained=supplied_trained_context)
    catalog = Catalog(engines={"llama-cpp": models})

    found = catalog.find("llama-cpp", "gemma-4-e4b-it")

    assert found is not None
    assert found.id == DEFAULT_MODEL


def test_scan_splash_prefers_splash_resolved_assemblies_and_ignores_hf_drafts(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    hf = home / ".cache" / "huggingface" / "hub"
    for repo in ("models--google--gemma-4-E4B-it-qat-q4_0-gguf", "models--incoai--DFlash2"):
        snap = hf / repo / "snapshots" / "rev1"
        snap.mkdir(parents=True)
        (snap / "weights.gguf").write_bytes(b"w" * 16)

    shard1 = (
        hf
        / "models--unsloth--Qwen4-35B-A3B-GGUF"
        / "snapshots"
        / "rev1"
        / "UD-Q4_K_M"
        / "part1.gguf"
    )
    shard1.parent.mkdir(parents=True)
    shard1.write_bytes(b"q" * 64)

    resolved = (
        home / "Library" / "Application Support" / "Splash" / "models" / ".resolved" / "abc123"
    )
    resolved.mkdir(parents=True)
    (resolved / "model.json").write_text(
        json.dumps(
            {
                "version": 1,
                "family": "Qwen4-35B-A3B",
                "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                "files": {
                    "target/part1.gguf": {"bytes": 1073741824, "path": str(shard1)},
                    "draft/model.safetensors": {"bytes": 500, "path": str(shard1)},
                },
            }
        ),
        encoding="utf-8",
    )

    models = scan_splash(hf, loaded_model="qwen4-35b-a3b", default_context_window=131072)

    assert len(models) == 1
    assert models[0].id == "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    assert models[0].aliases == ("qwen4-35b-a3b", "Qwen4-35B-A3B")
    assert models[0].weights_present is True
    assert models[0].presence == "hot"
    assert models[0].context_window == 131072
    assert models[0].estimated_ram_gb == 1.0
    assert models[0].tool_calling is True


def test_proxy_rewrites_active_model_alias_to_canonical_id(tmp_path: Path) -> None:
    from llm_home_lab_client.proxy import create_app

    config = make_config(tmp_path)

    async def scenario() -> dict[str, object]:
        async with (
            running_node(config) as node,
            TestServer(create_app(node, load_contract(), None)) as server,
            aiohttp.ClientSession() as session,
            session.post(
                f"http://127.0.0.1:{server.port}/v1/chat/completions",
                json={
                    "model": "gemma-4-e4b-it",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ) as resp,
        ):
            assert resp.status == 200
            data: dict[str, object] = await resp.json()
            return data

    data = asyncio.run(scenario())
    forwarded = json.loads(str(data["body"]))

    assert forwarded["model"] == DEFAULT_MODEL


def test_the_catalog_scan_reads_files_while_the_event_loop_keeps_running(tmp_path: Path) -> None:
    # The reader returns only once the event loop has run, or after 2 s, so a scan that held
    # the loop would see the loop stand still.
    config = make_config(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    released_by_the_loop: list[bool] = []

    def stalled_reader(path: Path) -> int | None:
        entered.set()
        released_by_the_loop.append(release.wait(timeout=2.0))
        return TRAINED_PER_SLOT

    async def scenario() -> None:
        async with aiohttp.ClientSession() as session:
            scan = asyncio.create_task(build_catalog(config, session, (None, None), stalled_reader))
            await asyncio.to_thread(entered.wait, 5.0)
            release.set()
            await scan

    asyncio.run(scenario())

    # Two presets, slow-model and missing-model, set no ctx-size, so the scan reads two headers.
    assert released_by_the_loop == [True, True]


def test_a_catalog_refresh_that_starts_during_a_slower_one_still_wins(tmp_path: Path) -> None:
    # The scan runs in a worker thread, so a refresh can start while an older one is still
    # reading files. The newer scan must be the catalog the node keeps.
    config = make_config(tmp_path)
    older_entered = threading.Event()
    release_older = threading.Event()

    def older_reader(path: Path) -> int | None:
        older_entered.set()
        release_older.wait(timeout=5.0)
        return 1000

    def newer_reader(path: Path) -> int | None:
        return 2000

    async def scenario() -> int | None:
        async with running_node(config, boot=False) as node:
            node._trained_reader = older_reader
            older = asyncio.create_task(node.refresh_catalog(announce_change=False))
            await asyncio.to_thread(older_entered.wait, 5.0)
            node._trained_reader = newer_reader
            newer = asyncio.create_task(node.refresh_catalog(announce_change=False))
            await asyncio.wait({newer}, timeout=1.0)
            release_older.set()
            await asyncio.gather(older, newer)
            model = node._catalog.find("llama-cpp", SLOW_MODEL)
            return None if model is None else model.context_window

    context_window = asyncio.run(scenario())

    # slow-model has one slot, so its window is the newer reader's per-slot figure.
    assert context_window == 2000
