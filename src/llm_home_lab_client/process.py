"""Child processes: own session, whole-group shutdown, port wait, readiness, crash backoff."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import aiohttp

POLL_S = 0.05
PROBE_TIMEOUT_S = 2.0
LOCAL_HOST = "127.0.0.1"


class ProcessError(RuntimeError):
    """A child process could not be started, stopped, or become ready in time."""


@dataclass(frozen=True)
class CommandResult:
    """Outcome of a bounded command. ``returncode`` is None when the command timed out."""

    returncode: int | None
    stdout: str
    timed_out: bool


CommandRunner = Callable[[Sequence[str], float], Awaitable[CommandResult]]


def _signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, sig)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_group_gone(pgid: int, timeout_s: float) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while _group_alive(pgid):
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(POLL_S)
    return True


async def kill_group(proc: asyncio.subprocess.Process, grace_s: float) -> None:
    """Terminate the process group led by ``proc`` and wait until no member is left.

    The child must have been started with ``start_new_session=True`` so its pid is its pgid.
    """
    pgid = proc.pid
    if proc.returncode is None or _group_alive(pgid):
        _signal_group(pgid, signal.SIGTERM)
    else:
        return
    try:
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), grace_s)
            except TimeoutError:
                if _group_alive(pgid):
                    _signal_group(pgid, signal.SIGKILL)
                try:
                    await asyncio.wait_for(proc.wait(), grace_s)
                except TimeoutError as exc:
                    raise ProcessError(f"process {pgid} did not exit after SIGKILL") from exc
        if await _wait_group_gone(pgid, grace_s):
            return
        if _group_alive(pgid):
            _signal_group(pgid, signal.SIGKILL)
        if not await _wait_group_gone(pgid, grace_s):
            raise ProcessError(f"process group {pgid} survived SIGKILL")
    except asyncio.CancelledError:
        if _group_alive(pgid):
            _signal_group(pgid, signal.SIGKILL)
        raise


def child_environment(*hidden: str) -> dict[str, str]:
    """Return this process's environment without the ``hidden`` variables, for a child.

    The node reads its bearer token from its own environment; children started with this
    environment, such as the engine or brew, never see it.
    """
    return {name: value for name, value in os.environ.items() if name not in hidden}


async def run_command(
    argv: Sequence[str], timeout_s: float, *, env: Mapping[str, str] | None = None
) -> CommandResult:
    """Run a bounded command in its own process group; a timeout kills the whole group.

    ``env`` replaces the inherited environment when given.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessError):
            await kill_group(proc, grace_s=5.0)
        return CommandResult(returncode=None, stdout="", timed_out=True)
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessError):
            await kill_group(proc, grace_s=5.0)
        raise
    return CommandResult(
        returncode=proc.returncode, stdout=output.decode(errors="replace"), timed_out=False
    )


async def _port_open(port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(LOCAL_HOST, port), 0.5)
    except (OSError, TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True


async def wait_port_free(port: int, timeout_s: float) -> None:
    """Return once nothing accepts connections on ``port`` on this host."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while await _port_open(port):
        if loop.time() >= deadline:
            raise ProcessError(f"port {port} still in use after {timeout_s}s")
        await asyncio.sleep(POLL_S)


async def probe_status(session: aiohttp.ClientSession, url: str) -> int | None:
    """Return the HTTP status of a GET, or None when the server cannot be reached."""
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S)) as resp:
            return resp.status
    except (aiohttp.ClientError, TimeoutError, OSError):
        return None


async def fetch_json(
    session: aiohttp.ClientSession, url: str, *, timeout_s: float = PROBE_TIMEOUT_S
) -> Any | None:
    """Return the decoded JSON body of a 200 GET answered within ``timeout_s``, else None."""
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                return None
            return json.loads(await resp.text())
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
        return None


class ManagedProcess:
    """One engine child started in its own session and stopped as a whole process group.

    ``env`` replaces the inherited environment when given.
    """

    def __init__(
        self,
        argv: Sequence[str],
        *,
        port: int,
        env: Mapping[str, str] | None = None,
        stop_grace_s: float = 10.0,
        port_wait_s: float = 30.0,
    ) -> None:
        self._argv = tuple(argv)
        self._port = port
        self._env = dict(env) if env is not None else None
        self._stop_grace_s = stop_grace_s
        self._port_wait_s = port_wait_s
        self._proc: asyncio.subprocess.Process | None = None
        self._port_dirty = False
        self._exit: asyncio.Task[int] | None = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        if self._proc is not None or self._port_dirty:
            raise ProcessError("process already started")
        await wait_port_free(self._port, 0.0)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._argv, stdin=subprocess.DEVNULL, start_new_session=True, env=self._env
            )
        except OSError as exc:
            raise ProcessError(f"cannot start {self._argv[0]}: {exc}") from exc
        self._port_dirty = True
        self._exit = asyncio.create_task(self._proc.wait())

    async def wait_exit(self) -> int:
        """Return the exit code once the process has exited, for crash detection."""
        if self._exit is None:
            raise ProcessError("process was never started")
        return await self._exit

    async def cleanup_group(self) -> None:
        """After the leader exited on its own, kill members it left in the group, free the port."""
        proc = self._proc
        if proc is not None:
            if _group_alive(proc.pid):
                _signal_group(proc.pid, signal.SIGKILL)
            if not await _wait_group_gone(proc.pid, self._stop_grace_s):
                raise ProcessError(f"process group {proc.pid} survived SIGKILL")
            self._proc = None
        if self._port_dirty:
            await wait_port_free(self._port, self._port_wait_s)
            self._port_dirty = False

    async def wait_ready(self, url: str, timeout_s: float) -> None:
        """Poll ``url`` until it answers 200; fail if the process exits or time runs out."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        async with aiohttp.ClientSession() as session:
            while True:
                if not self.is_running():
                    raise ProcessError(f"process exited before ready: {self._argv[0]}")
                if await probe_status(session, url) == 200:
                    return
                if loop.time() >= deadline:
                    raise ProcessError(f"not ready after {timeout_s}s: {url}")
                await asyncio.sleep(POLL_S)

    async def stop(self) -> None:
        """Kill the process group, reap the leader, then wait until the port is free."""
        proc = self._proc
        if proc is not None:
            await kill_group(proc, self._stop_grace_s)
            self._proc = None
        if self._port_dirty:
            await wait_port_free(self._port, self._port_wait_s)
            self._port_dirty = False


@dataclass
class Backoff:
    """Exponential delay between restarts after a crash; reset once an engine is ready."""

    base_s: float = 1.0
    cap_s: float = 60.0
    failures: int = 0

    def next_delay(self) -> float:
        delay = min(self.cap_s, self.base_s * (2.0**self.failures))
        self.failures += 1
        return delay

    def reset(self) -> None:
        self.failures = 0
