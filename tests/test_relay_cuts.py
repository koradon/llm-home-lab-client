"""Drains end on time, forced releases do not wait, and a caller who hangs up frees the engine.

Intent: one lab chat that never finishes must not hold the node's transitions. A forced release
during a drain returns the node to the default at once, cutting the chats in flight; the drain
deadline cuts the chats still in flight; a caller that disconnects closes its engine request
before the first token; and a configurable idle read timeout ends a reply whose engine went
silent, without cutting a long prompt evaluation.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client import __main__ as supervisor
from llm_home_lab_client.config import DEFAULT_IDLE_READ_TIMEOUT_S, NodeConfig, load_config
from llm_home_lab_client.contract import load_contract, validate_response_body
from llm_home_lab_client.node import NodeService
from llm_home_lab_client.process import CommandRunner
from llm_home_lab_client.proxy import create_app
from tests.support import (
    DEFAULT_MODEL,
    SECOND_MODEL,
    make_config,
    running_node,
    settle,
    wait_until,
)

DOCUMENT = load_contract()
TOKEN = "relay-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
HOLDER = "lab-gateway"
CHAT = {"model": DEFAULT_MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": False}
NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"
PROMPT_EVALUATION_S = 60


def _events(log: Path) -> list[str]:
    if not log.exists():
        return []
    return log.read_text(encoding="utf-8").split()


def _held_chat_config(tmp_path: Path, log: Path) -> NodeConfig:
    """Every chat waits in prompt evaluation far longer than a test runs."""
    extra = ("--chat-queue", str(PROMPT_EVALUATION_S), "--chat-log", str(log))
    return make_config(tmp_path, llama_extra=extra)


async def _with_client(config: NodeConfig, scenario: Any) -> Any:
    async with (
        running_node(config) as node,
        TestClient(TestServer(create_app(node, DOCUMENT, TOKEN))) as client,
    ):
        return await scenario(node, client)


def test_a_forced_release_during_a_long_drain_cuts_the_chat_and_returns_to_the_default(
    tmp_path: Path,
) -> None:
    log = tmp_path / "chat.log"

    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> dict[str, Any]:
        chat = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT, headers=AUTH))
        await wait_until(lambda: _events(log) == ["received"])
        switched = await client.post(
            "/v1/node/switch",
            json={
                "engine": "llama-cpp",
                "model": SECOND_MODEL,
                "holder": HOLDER,
                "drain_timeout_s": 3600,
            },
            headers=AUTH,
        )
        await wait_until(lambda: node.state == "draining")

        released = await client.post(
            "/v1/node/release", json={"holder": "operator", "force": True}, headers=AUTH
        )

        await asyncio.wait_for(settle(node), timeout=10)
        cut = await asyncio.wait_for(chat, timeout=10)
        await wait_until(lambda: len(_events(log)) == 2, timeout_s=5)
        return {
            "switched": switched.status,
            "released": released.status,
            "cut": (cut.status, await cut.json()),
            "status": node.status(),
        }

    seen = asyncio.run(_with_client(_held_chat_config(tmp_path, log), scenario))

    assert seen["switched"] == 202
    assert seen["released"] == 202
    assert seen["cut"][0] == 503
    assert seen["cut"][1]["error"]["code"] == "engine_unavailable"
    validate_response_body(DOCUMENT, "/v1/chat/completions", "post", "503", seen["cut"][1])
    assert seen["status"]["state"] == "ready"
    assert seen["status"]["active_model"] == DEFAULT_MODEL
    assert seen["status"]["holder"] is None
    assert seen["status"]["lab_in_flight"] == 0
    assert _events(log) == ["received", "closed-before-first-token"]


def test_the_drain_deadline_cuts_the_chat_still_in_flight_and_abandons_the_switch(
    tmp_path: Path,
) -> None:
    log = tmp_path / "chat.log"

    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> dict[str, Any]:
        chat = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT, headers=AUTH))
        await wait_until(lambda: _events(log) == ["received"])

        switched = await client.post(
            "/v1/node/switch",
            json={
                "engine": "llama-cpp",
                "model": SECOND_MODEL,
                "holder": HOLDER,
                "drain_timeout_s": 1,
            },
            headers=AUTH,
        )

        await asyncio.wait_for(settle(node), timeout=10)
        cut = await asyncio.wait_for(chat, timeout=10)
        await wait_until(lambda: len(_events(log)) == 2, timeout_s=5)
        return {
            "switched": switched.status,
            "cut": (cut.status, await cut.json()),
            "status": node.status(),
        }

    seen = asyncio.run(_with_client(_held_chat_config(tmp_path, log), scenario))

    assert seen["switched"] == 202
    assert seen["cut"][0] == 503
    assert seen["cut"][1]["error"]["code"] == "engine_unavailable"
    assert seen["status"]["state"] == "ready"
    assert seen["status"]["active_model"] == DEFAULT_MODEL
    assert seen["status"]["holder"] is None
    assert seen["status"]["lab_in_flight"] == 0
    assert _events(log) == ["received", "closed-before-first-token"]


def test_a_chat_cut_after_its_reply_started_ends_incomplete_for_the_caller(
    tmp_path: Path,
) -> None:
    log = tmp_path / "chat.log"
    extra = ("--chat-stall", str(PROMPT_EVALUATION_S), "--chat-log", str(log))

    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> dict[str, Any]:
        reply = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
        first = await reply.content.readany()

        await client.post(
            "/v1/node/switch",
            json={
                "engine": "llama-cpp",
                "model": SECOND_MODEL,
                "holder": HOLDER,
                "drain_timeout_s": 1,
            },
            headers=AUTH,
        )

        await asyncio.wait_for(settle(node), timeout=10)
        try:
            rest = await asyncio.wait_for(reply.content.read(), timeout=10)
            error: aiohttp.ClientPayloadError | None = None
        except aiohttp.ClientPayloadError as exc:
            rest, error = b"", exc
        await wait_until(lambda: len(_events(log)) == 2, timeout_s=5)
        return {
            "status": reply.status,
            "first": first,
            "rest": rest,
            "error": error,
            "node": node.status(),
        }

    seen = asyncio.run(_with_client(make_config(tmp_path, llama_extra=extra), scenario))

    assert seen["status"] == 200
    assert seen["first"].startswith(b"{")
    assert seen["error"] is not None
    assert seen["rest"] == b""
    assert seen["node"]["active_model"] == DEFAULT_MODEL
    assert seen["node"]["lab_in_flight"] == 0
    assert _events(log) == ["received", "closed-mid-body"]


@contextlib.asynccontextmanager
async def _service(
    config: NodeConfig, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[str, aiohttp.ClientSession]]:
    """Run the node service as its command does, with the brew step skipped, until ready."""

    async def no_brew(formulae: Sequence[str], timeout_s: float, *, runner: CommandRunner) -> str:
        return "ok"

    monkeypatch.setattr(supervisor, "run_brew_upgrade", no_brew)
    base = f"http://127.0.0.1:{config.listen_port}"
    task = asyncio.create_task(supervisor.run(config, TOKEN))
    try:
        async with aiohttp.ClientSession() as session:
            state: str | None = None
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 10
            while state != "ready":
                if loop.time() > deadline:
                    raise AssertionError(f"node never became ready; last state {state!r}")
                await asyncio.sleep(0.05)
                with contextlib.suppress(aiohttp.ClientConnectorError):
                    state = (await _status(session, base))["state"]
            yield base, session
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _status(session: aiohttp.ClientSession, base: str) -> dict[str, Any]:
    async with session.get(f"{base}/v1/node/status", headers=AUTH) as resp:
        body: dict[str, Any] = await resp.json()
        return body


async def _status_once_no_chat_counts(session: aiohttp.ClientSession, base: str) -> dict[str, Any]:
    """The node's status once it counts no lab chat, or its last status after five seconds."""
    for _ in range(100):
        status = await _status(session, base)
        if status["lab_in_flight"] == 0:
            break
        await asyncio.sleep(0.05)
    return status


def test_a_caller_that_hangs_up_during_prompt_evaluation_closes_the_engine_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "chat.log"
    config = _held_chat_config(tmp_path, log)

    async def scenario() -> tuple[list[str], dict[str, Any]]:
        async with _service(config, monkeypatch) as (base, session):
            call = asyncio.create_task(
                session.post(f"{base}/v1/chat/completions", json=CHAT, headers=AUTH)
            )
            await wait_until(lambda: _events(log) == ["received"])

            call.cancel()

            with contextlib.suppress(asyncio.CancelledError):
                await call
            await wait_until(lambda: len(_events(log)) == 2, timeout_s=5)
            return _events(log), await _status_once_no_chat_counts(session, base)

    events, status = asyncio.run(scenario())

    assert events == ["received", "closed-before-first-token"]
    assert status["lab_in_flight"] == 0


async def _read_chat(
    session: aiohttp.ClientSession, base: str
) -> tuple[int, bytes, aiohttp.ClientPayloadError | None]:
    async with session.post(f"{base}/v1/chat/completions", json=CHAT, headers=AUTH) as resp:
        received = b""
        try:
            async for chunk in resp.content.iter_any():
                received += chunk
        except aiohttp.ClientPayloadError as exc:
            return resp.status, received, exc
        return resp.status, received, None


def test_an_engine_silent_mid_reply_past_the_idle_read_timeout_is_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "chat.log"
    extra = ("--chat-stall", str(PROMPT_EVALUATION_S), "--chat-log", str(log))
    config = replace(make_config(tmp_path, llama_extra=extra), idle_read_timeout_s=0.5)

    async def scenario() -> tuple[int, bytes, aiohttp.ClientPayloadError | None, list[str]]:
        async with _service(config, monkeypatch) as (base, session):
            status, received, error = await asyncio.wait_for(_read_chat(session, base), 10)

            await wait_until(lambda: len(_events(log)) == 2, timeout_s=5)
            return status, received, error, _events(log)

    status, received, error, events = asyncio.run(scenario())

    assert status == 200
    assert received.startswith(b"{")
    assert error is not None
    with pytest.raises(ValueError):
        json.loads(received)
    assert events == ["received", "closed-mid-body"]


def test_a_long_prompt_evaluation_is_not_cut_by_the_idle_read_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "chat.log"
    silent_before_first_byte = ("--chat-queue", "1.5", "--chat-body-delay", "1.5")
    extra = (*silent_before_first_byte, "--chat-log", str(log))
    config = replace(make_config(tmp_path, llama_extra=extra), idle_read_timeout_s=0.5)

    async def scenario() -> tuple[int, bytes, aiohttp.ClientPayloadError | None, list[str]]:
        async with _service(config, monkeypatch) as (base, session):
            status, received, error = await _read_chat(session, base)

            return status, received, error, _events(log)

    status, received, error, events = asyncio.run(scenario())

    assert status == 200
    assert error is None
    assert json.loads(received)["slot"] == 0
    assert events == ["received", "answered"]


def _config_with_idle_line(tmp_path: Path, line: str) -> NodeConfig:
    text = NODE_TOML.read_text(encoding="utf-8")
    path = tmp_path / "node.toml"
    path.write_text(text.replace("idle_read_timeout_s = 300", line), encoding="utf-8")
    return load_config(path)


def test_the_idle_read_timeout_comes_from_the_proxy_section(tmp_path: Path) -> None:
    configured = _config_with_idle_line(tmp_path, "idle_read_timeout_s = 45")

    unset = _config_with_idle_line(tmp_path, "")

    assert configured.idle_read_timeout_s == 45.0
    assert unset.idle_read_timeout_s == DEFAULT_IDLE_READ_TIMEOUT_S


@pytest.mark.parametrize("value", ["true", "0", "-5", '"300"', "inf", "nan"])
def test_an_idle_read_timeout_that_is_not_a_positive_number_is_refused(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(ValueError, match="idle_read_timeout_s"):
        _config_with_idle_line(tmp_path, f"idle_read_timeout_s = {value}")
