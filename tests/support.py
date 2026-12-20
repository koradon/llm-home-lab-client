"""Builders shared by the node tests: config over fake engines, fake brew, catalog, clock, node."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from llm_home_lab_client.config import EngineConfig, NodeConfig, Paths, Policy
from llm_home_lab_client.node import ChangeCallback, NodeService
from llm_home_lab_client.process import Backoff, CommandResult
from llm_home_lab_client.telemetry import HostTelemetry

FAKE_ENGINE = Path(__file__).resolve().parent / "fakes" / "fake_engine.py"
FAKE_BREW = Path(__file__).resolve().parent / "fakes" / "fake_brew.py"
DEFAULT_MODEL = "gemma-4-e4b"
SECOND_MODEL = "second-model"
SLOW_MODEL = "slow-model"
MISSING_MODEL = "missing-model"
LLAMA_TEMPLATE: tuple[str, ...] = (
    sys.executable,
    str(FAKE_ENGINE),
    "--port",
    "{port}",
    "--model",
    "{model}",
    "--slots",
    "{parallel}",
)
HARDWARE: dict[str, object] = {
    "os_version": "15.0",
    "chip": "Apple M4",
    "memory_bytes": 17179869184,
    "wired_limit_mb": 12288,
}
MODELS_INI = """\
[*]
tool-calling = false

[{default}]
model = {gguf}/gemma.gguf
np = 8
c = 32768
alias = gemma-4-e4b-it
tool-calling = true

[{second}]
model = {gguf}/second.gguf
np = 2
c = 8192

[{slow}]
model = {gguf}/second.gguf
np = 1

[{missing}]
model = {gguf}/absent.gguf
np = 1
"""


TRAINED_PER_SLOT = 131072


def supplied_trained_context(path: Path) -> int | None:
    """Tests supply the trained per-slot window; no GGUF file is read."""
    return TRAINED_PER_SLOT


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def install_fake_brew(root: Path, monkeypatch: pytest.MonkeyPatch, *, sleep_s: float = 0.0) -> Path:
    """Put a fake ``brew`` first on PATH and return the log it appends each call to."""
    bin_dir = root / "fake-bin"
    bin_dir.mkdir()
    log = root / "brew-calls.jsonl"
    brew = bin_dir / "brew"
    brew.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_BREW}" "{log}" {sleep_s} "$@"\n',
        encoding="utf-8",
    )
    brew.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def brew_calls(log: Path) -> list[dict[str, Any]]:
    """The calls the fake brew logged, in order: ``args`` and environment names ``env``."""
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def write_catalog(root: Path) -> Paths:
    gguf = root / "gguf"
    gguf.mkdir(parents=True, exist_ok=True)
    (gguf / "gemma.gguf").write_bytes(b"g" * 16)
    (gguf / "second.gguf").write_bytes(b"s" * 16)
    models_ini = root / "models.ini"
    models_ini.write_text(
        MODELS_INI.format(
            default=DEFAULT_MODEL,
            second=SECOND_MODEL,
            slow=SLOW_MODEL,
            missing=MISSING_MODEL,
            gguf=gguf,
        ),
        encoding="utf-8",
    )
    return Paths(models_ini=models_ini, gguf_cache=gguf, hf_cache=root / "hf")


def make_config(root: Path, *, llama_extra: Sequence[str] = ()) -> NodeConfig:
    port = free_port()
    engines = {
        "llama-cpp": EngineConfig(
            name="llama-cpp",
            kind="managed",
            listen=f"http://node-a.example:{port}",
            command=(*LLAMA_TEMPLATE, *llama_extra),
            ready_path="/health",
        ),
        "external": EngineConfig(
            name="external",
            kind="observed",
            listen=f"http://node-a.example:{port}",
            command=(),
            ready_path="/health",
        ),
    }
    return NodeConfig(
        contract_version="1",
        node_id="node-a",
        base_url="http://node-a.example:8081",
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
        engines=engines,
        paths=write_catalog(root),
    )


class FakeClock:
    """Wall clock the tests move by hand, for holder TTL expiry."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


async def quiet_runner(argv: Sequence[str], timeout_s: float) -> CommandResult:
    """Stands in for sysctl: every read fails, so telemetry keeps its defaults."""
    return CommandResult(returncode=1, stdout="", timed_out=False)


@contextlib.asynccontextmanager
async def running_node(
    config: NodeConfig,
    *,
    clock: FakeClock | None = None,
    on_change: ChangeCallback | None = None,
    boot: bool = True,
    backoff: Backoff | None = None,
) -> AsyncIterator[NodeService]:
    """Yield a node with its catalog scanned and, by default, booted. Always shuts it down."""
    async with aiohttp.ClientSession(auto_decompress=False) as session:
        node = NodeService(
            config,
            session=session,
            telemetry=HostTelemetry(quiet_runner),
            hardware=HARDWARE,
            on_catalog_change=on_change,
            clock=clock or FakeClock(),
            trained_reader=supplied_trained_context,
            backoff=backoff,
        )
        await node.refresh_catalog(announce_change=False)
        try:
            if boot:
                await node.boot()
            yield node
        finally:
            await node.shutdown()


async def settle(node: NodeService) -> None:
    while node._tasks:
        await asyncio.gather(*list(node._tasks), return_exceptions=True)


async def wait_until(predicate: Callable[[], bool], timeout_s: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition was not reached in time")
        await asyncio.sleep(0.02)
