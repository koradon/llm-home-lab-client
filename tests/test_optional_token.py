"""Tests for running a node without a bearer token.

The rule, as README.md's "When the node needs a token" states it: a node with no token starts
only when ``proxy.listen_host`` is a loopback address or ``proxy.allow_unauthenticated`` is true,
and it then logs a WARNING. Anywhere else it refuses to start.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from llm_home_lab_client import __main__ as supervisor
from llm_home_lab_client.__main__ import check_auth, read_token
from llm_home_lab_client.announce import build_payload, send_announce
from llm_home_lab_client.config import load_config
from llm_home_lab_client.contract import load_contract
from llm_home_lab_client.process import CommandRunner
from llm_home_lab_client.proxy import create_app
from tests.support import free_port, make_config, running_node

DOCUMENT = load_contract()
REPO_NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"
REPO_ALLOW_LINE = "allow_unauthenticated = false\n"
TOKEN = "lan-secret"
# A node that starts instead of refusing runs until cancelled; this bounds that failure.
REFUSAL_TIMEOUT_S = 5.0


def _tokenless_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "llm_home_lab_client"
        and record.levelno == logging.WARNING
        and "without bearer auth" in record.getMessage()
    ]


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


async def _health_once_listening(port: int, timeout_s: float = 10.0) -> int:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f"http://127.0.0.1:{port}/health") as resp:
                    return resp.status
            except aiohttp.ClientConnectorError:
                if loop.time() > deadline:
                    raise
                await asyncio.sleep(0.05)


def _repo_node_toml(tmp_path: Path, allow_line: str) -> Path:
    text = REPO_NODE_TOML.read_text(encoding="utf-8")
    assert REPO_ALLOW_LINE in text
    path = tmp_path / "node.toml"
    path.write_text(text.replace(REPO_ALLOW_LINE, allow_line), encoding="utf-8")
    return path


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


@pytest.mark.parametrize("listen_host", ["0.0.0.0", "::", "192.168.1.20", "node-a.example"])
def test_a_tokenless_node_on_a_non_loopback_address_refuses_to_start(
    tmp_path: Path, listen_host: str
) -> None:
    config = replace(make_config(tmp_path), listen_host=listen_host)

    with pytest.raises(SystemExit) as refused:
        asyncio.run(asyncio.wait_for(supervisor.run(config, None), timeout=REFUSAL_TIMEOUT_S))

    message = str(refused.value)
    assert "LLM_HOME_LAB_TOKEN" in message
    assert "allow_unauthenticated" in message
    assert not _listening(config.listen_port)


@pytest.mark.parametrize(
    ("listen_host", "allow_unauthenticated", "token", "warns"),
    [
        ("127.0.0.1", False, None, True),
        ("0.0.0.0", True, None, True),
        ("0.0.0.0", False, TOKEN, False),
    ],
    ids=["loopback-without-token", "allowed-without-token", "non-loopback-with-token"],
)
def test_the_node_starts_when_the_token_rule_lets_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    listen_host: str,
    allow_unauthenticated: bool,
    token: str | None,
    warns: bool,
) -> None:
    config = replace(
        make_config(tmp_path),
        listen_host=listen_host,
        allow_unauthenticated=allow_unauthenticated,
    )

    async def instant_brew(
        formulae: Sequence[str], timeout_s: float, *, runner: CommandRunner
    ) -> str:
        return "ok"

    monkeypatch.setattr(supervisor, "run_brew_upgrade", instant_brew)

    async def scenario() -> int:
        task = asyncio.create_task(supervisor.run(config, token))
        try:
            return await _health_once_listening(config.listen_port)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    health = asyncio.run(scenario())

    assert health == 200
    assert bool(_tokenless_warnings(caplog)) is warns


@pytest.mark.parametrize("listen_host", ["::1", "localhost", "LOCALHOST", "127.0.0.2"])
def test_every_loopback_listen_host_runs_without_a_token_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, listen_host: str
) -> None:
    config = replace(make_config(tmp_path), listen_host=listen_host)

    check_auth(config, None)

    assert _tokenless_warnings(caplog) == [
        f"running without bearer auth: anyone who reaches {listen_host}:{config.listen_port} "
        "can use every node operation"
    ]


@pytest.mark.parametrize(
    ("allow_line", "expected"),
    [
        ("", False),
        ("allow_unauthenticated = false\n", False),
        ("allow_unauthenticated = true\n", True),
    ],
    ids=["absent", "false", "true"],
)
def test_allow_unauthenticated_is_read_from_the_proxy_section(
    tmp_path: Path, allow_line: str, expected: bool
) -> None:
    path = _repo_node_toml(tmp_path, allow_line)

    config = load_config(path)

    assert config.allow_unauthenticated is expected


def test_a_quoted_allow_unauthenticated_is_refused(tmp_path: Path) -> None:
    path = _repo_node_toml(tmp_path, 'allow_unauthenticated = "false"\n')

    with pytest.raises(ValueError, match="allow_unauthenticated must be true or false"):
        load_config(path)
