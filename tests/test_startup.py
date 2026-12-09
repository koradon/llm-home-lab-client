import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from llm_home_lab_client import __main__ as supervisor
from llm_home_lab_client.config import NodeConfig
from tests.support import DEFAULT_MODEL, make_config

TOKEN = "startup-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def _health_when_listening(url: str, timeout_s: float = 10.0) -> tuple[int, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(url) as resp:
                    return resp.status, await resp.json()
            except aiohttp.ClientConnectorError:
                if loop.time() > deadline:
                    raise
                await asyncio.sleep(0.05)


def test_health_answers_while_the_brew_update_is_still_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[int, Any, bool, bool]:
        brew_started = asyncio.Event()
        brew_release = asyncio.Event()

        async def slow_brew(timeout_s: float) -> str:
            brew_started.set()
            await brew_release.wait()
            return "ok"

        monkeypatch.setattr(supervisor, "run_brew_update", slow_brew)

        task = asyncio.create_task(supervisor.run(config, TOKEN))
        try:
            status, body = await _health_when_listening(
                f"http://127.0.0.1:{config.listen_port}/health"
            )
            return status, body, brew_started.is_set(), brew_release.is_set()
        finally:
            brew_release.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    status, body, started, released = asyncio.run(scenario())

    assert status == 200
    assert body == {"status": "ok"}
    assert started is True
    assert released is False


@contextlib.asynccontextmanager
async def _supervisor(config: NodeConfig) -> AsyncIterator[str]:
    task = asyncio.create_task(supervisor.run(config, TOKEN))
    try:
        yield f"http://127.0.0.1:{config.listen_port}"
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _node_status_until(base: str, state: str, timeout_s: float = 10.0) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f"{base}/v1/node/status", headers=AUTH) as resp:
                    status: dict[str, Any] = await resp.json()
            except aiohttp.ClientConnectorError:
                status = {"state": None}
            if status["state"] == state:
                return status
            if loop.time() > deadline:
                raise AssertionError(f"node never reached {state!r}; last status {status}")
            await asyncio.sleep(0.05)


async def _node_status(base: str) -> dict[str, Any]:
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{base}/v1/node/status", headers=AUTH) as resp:
            body: dict[str, Any] = await resp.json()
            return body


def test_the_default_engine_waits_for_the_brew_update_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        brew_release = asyncio.Event()

        async def slow_brew(timeout_s: float) -> str:
            await brew_release.wait()
            return "ok"

        monkeypatch.setattr(supervisor, "run_brew_update", slow_brew)

        async with _supervisor(config) as base:
            await _health_when_listening(f"{base}/health")
            waiting = await _node_status(base)
            brew_release.set()
            ready = await _node_status_until(base, "ready")
        return waiting, ready

    waiting, ready = asyncio.run(scenario())

    assert waiting["state"] == "idle"
    assert ready["active_model"] == DEFAULT_MODEL


@pytest.mark.parametrize("outcome", ["ok", "failed", "timeout"])
def test_the_default_engine_boots_whatever_the_brew_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> dict[str, Any]:
        async def instant_brew(timeout_s: float) -> str:
            return outcome

        monkeypatch.setattr(supervisor, "run_brew_update", instant_brew)

        async with _supervisor(config) as base:
            return await _node_status_until(base, "ready")

    status = asyncio.run(scenario())

    assert status["active_model"] == DEFAULT_MODEL


def test_the_default_engine_boots_even_when_the_brew_command_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> dict[str, Any]:
        async def broken_brew(timeout_s: float) -> str:
            raise OSError("sh: no such file")

        monkeypatch.setattr(supervisor, "run_brew_update", broken_brew)

        async with _supervisor(config) as base:
            return await _node_status_until(base, "ready")

    status = asyncio.run(scenario())

    assert status["active_model"] == DEFAULT_MODEL


def test_an_unreadable_models_ini_keeps_the_supervisor_up_without_an_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    latin_section = "\n[latin]\nalias = ł\n".encode("cp1250")
    config.paths.models_ini.write_bytes(config.paths.models_ini.read_bytes() + latin_section)

    async def scenario() -> tuple[dict[str, Any], int]:
        async def instant_brew(timeout_s: float) -> str:
            return "ok"

        monkeypatch.setattr(supervisor, "run_brew_update", instant_brew)

        async with _supervisor(config) as base:
            status = await _node_status_until(base, "error")
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{base}/health") as resp:
                    return status, resp.status

    status, health = asyncio.run(scenario())

    assert health == 200
    assert status["active_engine"] is None


def test_a_malformed_default_section_leaves_the_node_in_error_without_an_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    text = config.paths.models_ini.read_text(encoding="utf-8")
    config.paths.models_ini.write_text(text.replace("np = 8", "np = four"), encoding="utf-8")

    async def scenario() -> dict[str, Any]:
        async def instant_brew(timeout_s: float) -> str:
            return "ok"

        monkeypatch.setattr(supervisor, "run_brew_update", instant_brew)

        async with _supervisor(config) as base:
            return await _node_status_until(base, "error")

    status = asyncio.run(scenario())

    assert status["active_engine"] is None
    assert status["active_model"] is None


def test_a_malformed_models_ini_does_not_stop_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    with config.paths.models_ini.open("a", encoding="utf-8") as handle:
        handle.write("\n[broken]\nmodel = broken.gguf\nnp = four\n")

    async def scenario() -> dict[str, Any]:
        async def instant_brew(timeout_s: float) -> str:
            return "ok"

        monkeypatch.setattr(supervisor, "run_brew_update", instant_brew)

        async with _supervisor(config) as base:
            return await _node_status_until(base, "ready")

    status = asyncio.run(scenario())

    assert status["active_model"] == DEFAULT_MODEL
