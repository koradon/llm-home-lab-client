import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import pytest

from llm_home_lab_client import process
from llm_home_lab_client.process import (
    Backoff,
    ManagedProcess,
    ProcessError,
    kill_group,
    run_command,
    wait_port_free,
)
from tests.support import FAKE_ENGINE, free_port


def _fake(port: int, *extra: str) -> list[str]:
    return [sys.executable, str(FAKE_ENGINE), "--port", str(port), *extra]


def test_a_retry_after_a_port_timeout_waits_for_the_port_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port = free_port()
    child = ManagedProcess(
        [sys.executable, "-c", "import time; time.sleep(60)"], port=port, port_wait_s=1.5
    )
    survivor_code = (
        "import socket, time\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1', {port}))\n"
        "s.listen()\n"
        "time.sleep(60)\n"
    )
    original_killpg = os.killpg
    retry_signals: list[tuple[int, int]] = []

    def recording_killpg(pgid: int, sig: int) -> None:
        retry_signals.append((pgid, sig))
        original_killpg(pgid, sig)

    async def scenario() -> tuple[bool, bool]:
        await child.start()
        survivor = subprocess.Popen([sys.executable, "-c", survivor_code], start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    await asyncio.sleep(0.05)
            with pytest.raises(ProcessError):
                await child.stop()
            monkeypatch.setattr(os, "killpg", recording_killpg)
            retry = asyncio.ensure_future(child.stop())
            await asyncio.sleep(0.3)
            waited = not retry.done()
            survivor.kill()
            survivor.wait()
            await retry
            return waited, True
        finally:
            if survivor.poll() is None:
                survivor.kill()
                survivor.wait()

    waited, returned = asyncio.run(scenario())

    assert waited is True
    assert returned is True
    assert retry_signals == []


def test_a_retry_after_the_group_is_gone_sends_no_signal_to_its_reaped_pgid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_killpg = os.killpg
    calls: list[tuple[int, int]] = []

    def recording_killpg(pgid: int, sig: int) -> None:
        calls.append((pgid, sig))
        original_killpg(pgid, sig)

    async def scenario() -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        await kill_group(proc, 1.0)
        monkeypatch.setattr(os, "killpg", recording_killpg)

        await kill_group(proc, 1.0)

    asyncio.run(scenario())

    assert [sig for _, sig in calls if sig != 0] == []


def test_cleanup_group_port_timeout_retry_waits_for_port_without_signaling_reaped_pgid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = free_port()
    child = ManagedProcess([sys.executable, "-c", "pass"], port=port, port_wait_s=0.3)
    survivor_code = (
        "import socket, time\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1', {port}))\n"
        "s.listen()\n"
        "time.sleep(60)\n"
    )
    original_killpg = os.killpg
    retry_signals: list[tuple[int, int]] = []

    def recording_killpg(pgid: int, sig: int) -> None:
        retry_signals.append((pgid, sig))
        original_killpg(pgid, sig)

    async def scenario() -> bool:
        await child.start()
        await child.wait_exit()
        survivor = subprocess.Popen([sys.executable, "-c", survivor_code], start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    await asyncio.sleep(0.05)
            with pytest.raises(ProcessError):
                await child.cleanup_group()
            monkeypatch.setattr(os, "killpg", recording_killpg)

            retry = asyncio.ensure_future(child.stop())
            await asyncio.sleep(0.15)
            waited = not retry.done()
            survivor.kill()
            survivor.wait()
            await retry
            return waited
        finally:
            if survivor.poll() is None:
                survivor.kill()
                survivor.wait()

    waited = asyncio.run(scenario())

    assert waited is True
    assert retry_signals == []


def test_stop_kills_a_grandchild_and_frees_the_port(tmp_path: Path) -> None:
    port = free_port()
    pid_file = tmp_path / "grandchild.pid"
    child = ManagedProcess(_fake(port, "--grandchild-pid-file", str(pid_file)), port=port)

    async def scenario() -> None:
        await child.start()
        await child.wait_ready(f"http://127.0.0.1:{port}/health", timeout_s=10)

        await child.stop()

    asyncio.run(scenario())
    grandchild = int(pid_file.read_text(encoding="utf-8"))

    with pytest.raises(ProcessLookupError):
        os.kill(grandchild, 0)
    assert child.is_running() is False


def test_stop_escalates_to_sigkill_when_sigterm_is_ignored() -> None:
    port = free_port()
    child = ManagedProcess(_fake(port, "--ignore-term"), port=port, stop_grace_s=0.3)

    async def scenario() -> float:
        await child.start()
        await child.wait_ready(f"http://127.0.0.1:{port}/health", timeout_s=10)

        started = time.monotonic()
        await child.stop()
        return time.monotonic() - started

    elapsed = asyncio.run(scenario())

    assert elapsed >= 0.3
    assert child.is_running() is False


def test_wait_ready_times_out_and_the_caller_stops_the_child() -> None:
    port = free_port()
    child = ManagedProcess(_fake(port, "--ready-after", "60"), port=port)

    async def scenario() -> None:
        await child.start()
        try:
            with pytest.raises(ProcessError, match="not ready after"):
                await child.wait_ready(f"http://127.0.0.1:{port}/health", timeout_s=0.3)
        finally:
            await child.stop()

    asyncio.run(scenario())

    assert child.is_running() is False


def test_wait_ready_reports_a_child_that_exits_before_ready() -> None:
    port = free_port()
    child = ManagedProcess(_fake(port, "--ready-after", "60", "--exit-after", "0.1"), port=port)

    async def scenario() -> int:
        await child.start()
        with pytest.raises(ProcessError, match="exited before ready"):
            await child.wait_ready(f"http://127.0.0.1:{port}/health", timeout_s=10)
        await child.stop()
        return await child.wait_exit()

    exit_code = asyncio.run(scenario())

    assert exit_code == 3


def test_start_refuses_a_port_that_is_already_listening() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port: int = listener.getsockname()[1]
        child = ManagedProcess([sys.executable, "-c", "pass"], port=port)

        async def scenario() -> None:
            with pytest.raises(ProcessError, match="still in use"):
                await child.start()

        asyncio.run(scenario())


def test_run_command_returns_output_and_exit_code() -> None:
    result = asyncio.run(run_command([sys.executable, "-c", "print('hello')"], 10))

    assert result.returncode == 0
    assert result.stdout.strip() == "hello"
    assert result.timed_out is False


def test_run_command_timeout_kills_the_group_and_reports_it() -> None:
    script = "import subprocess, sys, time; subprocess.Popen(['sleep', '60']); time.sleep(60)"

    result = asyncio.run(run_command([sys.executable, "-c", script], 0.5))

    assert result.timed_out is True
    assert result.returncode is None


def test_cancelling_run_command_kills_the_command(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    script = (
        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )

    async def scenario() -> int:
        task = asyncio.create_task(run_command([sys.executable, "-c", script], 30))
        while not pid_file.exists() or not pid_file.read_text():
            await asyncio.sleep(0.02)
        pid = int(pid_file.read_text())

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    pid = asyncio.run(scenario())

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_cleanup_after_a_crash_kills_the_grandchild_that_held_the_port(tmp_path: Path) -> None:
    port = free_port()
    pid_file = tmp_path / "grandchild.pid"
    argv = _fake(
        port,
        "--grandchild-pid-file",
        str(pid_file),
        "--grandchild-serves",
        "--exit-after",
        "0.5",
    )
    child = ManagedProcess(argv, port=port)

    async def scenario() -> int:
        await child.start()
        exit_code = await child.wait_exit()
        await child.cleanup_group()
        return exit_code

    exit_code = asyncio.run(scenario())
    grandchild = int(pid_file.read_text(encoding="utf-8"))

    assert exit_code == 3
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild, 0)
    asyncio.run(wait_port_free(port, 0.5))


def test_backoff_doubles_up_to_the_cap_and_resets() -> None:
    backoff = Backoff(base_s=1.0, cap_s=5.0)

    delays = [backoff.next_delay() for _ in range(5)]
    backoff.reset()

    assert delays == [1.0, 2.0, 4.0, 5.0, 5.0]
    assert backoff.next_delay() == 1.0


def test_a_cancelled_stop_still_kills_a_group_that_ignores_sigterm(tmp_path: Path) -> None:
    port = free_port()

    async def wait_listening() -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while True:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                if loop.time() >= deadline:
                    raise
                await asyncio.sleep(0.05)
                continue
            writer.close()
            return

    async def scenario() -> int:
        proc = await asyncio.create_subprocess_exec(
            *_fake(port, "--ignore-term"), stdin=subprocess.DEVNULL, start_new_session=True
        )
        await wait_listening()
        stopping = asyncio.create_task(kill_group(proc, 10.0))
        await asyncio.sleep(0.5)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        return await asyncio.wait_for(proc.wait(), 3.0)

    assert asyncio.run(scenario()) == -signal.SIGKILL


def test_kill_group_raises_when_a_leader_survives_sigkill_instead_of_waiting_forever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StuckLeader:
        pid = 4242
        returncode = None

        async def wait(self) -> int:
            await asyncio.Event().wait()
            return 0

    monkeypatch.setattr(process, "_group_alive", lambda pgid: True)
    monkeypatch.setattr(process, "_signal_group", lambda pgid, sig: None)

    leader = cast(asyncio.subprocess.Process, StuckLeader())

    with pytest.raises(ProcessError):
        asyncio.run(asyncio.wait_for(kill_group(leader, 0.2), 5.0))


def test_run_command_timeout_still_reports_a_timeout_when_the_group_survives_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stuck_kill_group(proc: asyncio.subprocess.Process, grace_s: float) -> None:
        proc.kill()
        await proc.wait()
        raise ProcessError("process survived SIGKILL")

    monkeypatch.setattr(process, "kill_group", stuck_kill_group)

    result = asyncio.run(run_command([sys.executable, "-c", "import time; time.sleep(5)"], 0.3))

    assert result.timed_out is True
    assert result.returncode is None


def test_cancelling_run_command_still_raises_cancelled_when_the_group_survives_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stuck_kill_group(proc: asyncio.subprocess.Process, grace_s: float) -> None:
        proc.kill()
        await proc.wait()
        raise ProcessError("process survived SIGKILL")

    monkeypatch.setattr(process, "kill_group", stuck_kill_group)

    async def scenario() -> None:
        task = asyncio.create_task(
            run_command([sys.executable, "-c", "import time; time.sleep(5)"], 30)
        )
        await asyncio.sleep(0.2)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
