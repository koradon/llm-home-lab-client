import asyncio
import contextlib
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from llm_home_lab_client import __main__ as supervisor
from tests.support import make_config

TOKEN = "startup-test-token"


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
