"""Tests for optional bearer token support (trusted LAN mode vs bearer-protected mode)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from llm_home_lab_client.__main__ import read_token
from llm_home_lab_client.announce import build_payload, send_announce
from llm_home_lab_client.contract import load_contract
from llm_home_lab_client.proxy import create_app
from tests.support import free_port, make_config, running_node

DOCUMENT = load_contract()


def test_read_token_returns_none_when_unset_or_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_HOME_LAB_TOKEN", raising=False)

    unset = read_token("LLM_HOME_LAB_TOKEN")
    blank = read_token("")

    assert unset is None
    assert blank is None


def test_read_token_returns_value_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_HOME_LAB_TOKEN", "lan-secret")

    token = read_token("LLM_HOME_LAB_TOKEN")

    assert token == "lan-secret"


def test_proxy_allows_unauthenticated_requests_when_token_is_none(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[int, int]:
        async with running_node(config) as node:
            runner = web.AppRunner(create_app(node, DOCUMENT, None))
            await runner.setup()
            port = free_port()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(f"http://127.0.0.1:{port}/v1/node/status") as r1:
                        status_code = r1.status
                    async with session.get(f"http://127.0.0.1:{port}/v1/node/capabilities") as r2:
                        caps_code = r2.status
                    return status_code, caps_code
            finally:
                await runner.cleanup()

    status_code, caps_code = asyncio.run(scenario())

    assert status_code == 200
    assert caps_code == 200


def test_announce_omits_authorization_header_when_token_is_none(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    seen_headers: list[str | None] = []

    async def handler(request: web.Request) -> web.Response:
        seen_headers.append(request.headers.get("Authorization"))
        return web.json_response({"status": "accepted"}, status=202)

    async def scenario() -> None:
        app = web.Application()
        app.router.add_post("/v1/nodes/announce", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        port = free_port()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            payload: dict[str, Any] = build_payload(config, "rev-1", "startup")
            async with aiohttp.ClientSession() as session:
                await send_announce(session, f"http://127.0.0.1:{port}", None, payload)
                await send_announce(session, f"http://127.0.0.1:{port}", "secret-1", payload)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())

    assert seen_headers == [None, "Bearer secret-1"]
