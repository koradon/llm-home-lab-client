import asyncio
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
    fetch_splash_status,
    scan_llama_cpp,
    scan_splash,
)
from llm_home_lab_client.config import load_config
from llm_home_lab_client.contract import load_contract, validate_request_body
from tests.support import DEFAULT_MODEL, MISSING_MODEL, SECOND_MODEL, make_config, write_catalog

REPO_NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"


def test_llama_preset_reports_the_full_slot_count_and_weights(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)

    models = {m.id: m for m in scan_llama_cpp(paths, loaded_model=DEFAULT_MODEL)}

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

    assert scan_llama_cpp(paths, loaded_model=None) == ()


def test_revision_tracks_contents_but_not_load_state(tmp_path: Path) -> None:
    paths = write_catalog(tmp_path)
    hot = Catalog({"llama-cpp": scan_llama_cpp(paths, loaded_model=DEFAULT_MODEL)})
    cold = Catalog({"llama-cpp": scan_llama_cpp(paths, loaded_model=None)})

    paths.models_ini.write_text(
        paths.models_ini.read_text(encoding="utf-8").replace("np = 8", "np = 4"),
        encoding="utf-8",
    )
    changed = Catalog({"llama-cpp": scan_llama_cpp(paths, loaded_model=DEFAULT_MODEL)})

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
