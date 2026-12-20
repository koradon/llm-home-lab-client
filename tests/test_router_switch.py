"""D7 router-mode switch tests: intra-engine swap without restart and post-engine-switch load.

A vacate stops the router process as a whole, so a borrowed node keeps no model in memory.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client.config import EngineConfig, NodeConfig, Policy
from llm_home_lab_client.contract import load_contract
from llm_home_lab_client.proxy import create_app
from tests.support import (
    DEFAULT_MODEL,
    FAKE_ENGINE,
    SECOND_MODEL,
    free_port,
    running_node,
    settle,
    write_catalog,
)

HOLDER = "lab-gateway"
SPLASH_MODEL = "qwen4-35b-a3b"
DEFAULT_ALIAS = "gemma-4-e4b-it"
TOKEN = "router-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _make_router_config(
    root: Path,
    load_log: Path,
    *,
    fail_load_model: str | None = None,
    load_delay: float = 0.0,
) -> NodeConfig:
    paths = write_catalog(root)
    llama_port = free_port()
    splash_port = free_port()

    # Create a fake HF snapshot for splash model discovery in catalog.
    snap = paths.hf_cache / "models--mlx-community--qwen4-35b-a3b" / "snapshots" / "rev1"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text('{"max_position_embeddings": 131072}', encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"w" * 16)

    llama_cmd: list[str] = [
        sys.executable,
        str(FAKE_ENGINE),
        "--port",
        "{port}",
        "--models-preset",
        str(paths.models_ini),
        "--slots",
        "8",
        "--load-log",
        str(load_log),
        "--load-delay",
        str(load_delay),
    ]
    if fail_load_model is not None:
        llama_cmd.extend(["--fail-load-model", fail_load_model])

    splash_cmd = (
        sys.executable,
        str(FAKE_ENGINE),
        "--port",
        "{port}",
        "--model",
        "{model}",
        "--ready-path",
        "/ready",
        "--slots",
        "1",
    )

    return NodeConfig(
        contract_version="1",
        node_id="node-router",
        base_url="http://node-router.example:8081",
        listen_host="127.0.0.1",
        listen_port=free_port(),
        gateway_url="http://gateway.example:8080",
        token_env="LLM_HOME_LAB_TOKEN",
        brew_timeout_s=5.0,
        policy=Policy(
            default_engine="llama-cpp",
            default_model=DEFAULT_MODEL,
            default_holder_ttl_s=180,
            drain_timeout_s=180,
            warm_switch_timeout_s=300,
            cold_warmup_timeout_s=1200,
        ),
        engines={
            "llama-cpp": EngineConfig(
                name="llama-cpp",
                kind="managed",
                listen=f"http://127.0.0.1:{llama_port}",
                command=tuple(llama_cmd),
                ready_path="/health",
            ),
            "splash": EngineConfig(
                name="splash",
                kind="managed",
                listen=f"http://127.0.0.1:{splash_port}",
                command=splash_cmd,
                ready_path="/ready",
            ),
        },
        paths=paths,
    )


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _read_loads(load_log: Path) -> list[tuple[str, str]]:
    lines = load_log.read_text(encoding="utf-8").strip().splitlines()
    entries: list[tuple[str, str]] = []
    for line in lines:
        pid, _event, model = line.split(":", 2)
        entries.append((pid, model))
    return entries


def test_router_boot_loads_default_model_and_reads_router_slots(tmp_path: Path) -> None:
    load_log = tmp_path / "loads.log"
    config = _make_router_config(tmp_path, load_log, load_delay=0.05)

    async def scenario() -> dict[str, object]:
        async with running_node(config) as node:
            await node.sample_telemetry()
            return node.status()

    status = asyncio.run(scenario())

    assert status["state"] == "ready"
    assert status["active_engine"] == "llama-cpp"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["engine_total_slots"] == 8
    loads = _read_loads(load_log)
    assert len(loads) == 1
    assert loads[0][1] == DEFAULT_MODEL


def test_intra_engine_router_switch_and_release_keep_same_llama_server_pid(
    tmp_path: Path,
) -> None:
    load_log = tmp_path / "loads.log"
    config = _make_router_config(tmp_path, load_log, load_delay=0.05)

    async def scenario() -> tuple[dict[str, object], dict[str, object]]:
        async with running_node(config) as node:
            code, _ = node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            assert code == 202
            await settle(node)
            switched = node.status()

            release_code = node.release(holder=HOLDER, force=False)
            assert release_code == 202
            await settle(node)
            released = node.status()
            return switched, released

    switched, released = asyncio.run(scenario())

    assert switched["state"] == "ready"
    assert switched["active_engine"] == "llama-cpp"
    assert switched["active_model"] == SECOND_MODEL
    assert released["state"] == "ready"
    assert released["active_engine"] == "llama-cpp"
    assert released["active_model"] == DEFAULT_MODEL
    loads = _read_loads(load_log)
    assert [model for _, model in loads] == [DEFAULT_MODEL, SECOND_MODEL, DEFAULT_MODEL]
    assert len({pid for pid, _ in loads}) == 1


def test_cross_engine_switch_to_splash_and_back_loads_target_model_on_llama_router(
    tmp_path: Path,
) -> None:
    load_log = tmp_path / "loads.log"
    config = _make_router_config(tmp_path, load_log, load_delay=0.05)

    async def scenario() -> tuple[dict[str, object], dict[str, object]]:
        async with running_node(config) as node:
            splash_models = node.capabilities()["engines"][1]["models"]
            splash_id = splash_models[0]["id"]
            code, _ = node.switch(
                engine="splash",
                model=splash_id,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            assert code == 202
            await settle(node)
            on_splash = node.status()

            back_code, _ = node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            assert back_code == 202
            await settle(node)
            back_on_llama = node.status()
            return on_splash, back_on_llama

    on_splash, back_on_llama = asyncio.run(scenario())

    assert on_splash["state"] == "ready"
    assert on_splash["active_engine"] == "splash"
    assert back_on_llama["state"] == "ready"
    assert back_on_llama["active_engine"] == "llama-cpp"
    assert back_on_llama["active_model"] == SECOND_MODEL
    loads = _read_loads(load_log)
    assert [model for _, model in loads] == [DEFAULT_MODEL, SECOND_MODEL]
    assert loads[0][0] != loads[1][0]


def test_intra_engine_router_load_failure_recovers_default_without_killing_router(
    tmp_path: Path,
) -> None:
    load_log = tmp_path / "loads.log"
    config = _make_router_config(tmp_path, load_log, fail_load_model=SECOND_MODEL, load_delay=0.02)

    async def scenario() -> dict[str, object]:
        async with running_node(config) as node:
            node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            await settle(node)
            return node.status()

    status = asyncio.run(scenario())

    assert status["state"] == "ready"
    assert status["active_engine"] == "llama-cpp"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None
    loads = _read_loads(load_log)
    assert [model for _, model in loads] == [DEFAULT_MODEL, SECOND_MODEL, DEFAULT_MODEL]
    assert len({pid for pid, _ in loads}) == 1


def test_vacate_stops_the_whole_router_and_release_loads_the_default_in_a_new_one(
    tmp_path: Path,
) -> None:
    load_log = tmp_path / "loads.log"
    config = _make_router_config(tmp_path, load_log, load_delay=0.05)

    async def scenario() -> tuple[int, bool, dict[str, object], dict[str, object]]:
        async with running_node(config) as node:
            child = node._child
            assert child is not None and child._proc is not None
            router_pid = child._proc.pid

            node.vacate(holder=HOLDER, ttl_s=None, drain_timeout_s=None)

            await settle(node)
            vacant = node.status()
            router_running = _process_exists(router_pid)
            node.release(holder=HOLDER, force=False)
            await settle(node)
            return router_pid, router_running, vacant, node.status()

    router_pid, router_running, vacant, released = asyncio.run(scenario())

    assert vacant["state"] == "vacant"
    assert not router_running
    assert released["state"] == "ready"
    assert released["active_model"] == DEFAULT_MODEL
    loads = _read_loads(load_log)
    assert [model for _, model in loads] == [DEFAULT_MODEL, DEFAULT_MODEL]
    assert loads[0][0] == str(router_pid)
    assert loads[1][0] != str(router_pid)


async def _engine_paths(
    config: NodeConfig, requests: dict[str, tuple[str, str, dict[str, Any] | None]]
) -> dict[str, str]:
    """Send each named request through the node and return the path the engine was asked for."""
    seen: dict[str, str] = {}
    async with running_node(config) as node:
        app = create_app(node, load_contract(), TOKEN)
        client: TestClient[web.Request, web.Application]
        async with TestClient(TestServer(app)) as client:
            for name, (method, path, body) in requests.items():
                resp = await client.request(method, path, json=body, headers=AUTH)
                seen[name] = (await resp.json())["path"]
    return seen


def test_a_router_gets_autoload_false_on_requests_that_do_not_name_the_active_model(
    tmp_path: Path,
) -> None:
    # A llama-server router loads the model a request names unless the query says
    # autoload=false, so these requests could otherwise load a model the node does not serve.
    config = _make_router_config(tmp_path, tmp_path / "loads.log")
    requests: dict[str, tuple[str, str, dict[str, Any] | None]] = {
        "props of another model": ("GET", f"/props?model={SECOND_MODEL}&autoload=true", None),
        "router props": ("GET", "/props", None),
        "tokenize": ("POST", "/tokenize", {"model": SECOND_MODEL, "content": "hi"}),
        "template": ("POST", "/apply-template?autoload=1", {"model": SECOND_MODEL}),
        "chat": ("POST", "/v1/chat/completions", {"model": SECOND_MODEL, "messages": []}),
    }

    seen = asyncio.run(_engine_paths(config, requests))

    assert seen == {
        "props of another model": f"/props?model={SECOND_MODEL}&autoload=false",
        "router props": "/props?autoload=false",
        "tokenize": "/tokenize?autoload=false",
        "template": "/apply-template?autoload=false",
        "chat": "/v1/chat/completions?autoload=false",
    }


def test_a_router_gets_requests_naming_the_active_model_or_its_alias_as_sent(
    tmp_path: Path,
) -> None:
    config = _make_router_config(tmp_path, tmp_path / "loads.log")
    requests: dict[str, tuple[str, str, dict[str, Any] | None]] = {
        "props by ID": ("GET", f"/props?model={DEFAULT_MODEL}&autoload=true", None),
        "props by alias": ("GET", f"/props?model={DEFAULT_ALIAS}", None),
        "tokenize by alias": ("POST", "/tokenize", {"model": DEFAULT_ALIAS, "content": "hi"}),
        "chat by ID": ("POST", "/v1/chat/completions", {"model": DEFAULT_MODEL, "messages": []}),
    }

    seen = asyncio.run(_engine_paths(config, requests))

    assert seen == {
        "props by ID": f"/props?model={DEFAULT_MODEL}&autoload=true",
        "props by alias": f"/props?model={DEFAULT_ALIAS}",
        "tokenize by alias": "/tokenize",
        "chat by ID": "/v1/chat/completions",
    }
