import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from llm_home_lab_client.brew import run_brew_upgrade
from llm_home_lab_client.process import CommandResult, CommandRunner, run_command
from llm_home_lab_client.telemetry import (
    HostTelemetry,
    parse_memory_pressure,
    parse_swap_used_mb,
    read_hardware,
)
from tests.support import install_fake_brew

UPDATE_TAKES_S = 0.2


def _recording_brew(
    result: CommandResult,
) -> tuple[list[tuple[tuple[str, ...], float]], CommandRunner]:
    calls: list[tuple[tuple[str, ...], float]] = []

    async def runner(argv: Sequence[str], timeout_s: float) -> CommandResult:
        calls.append((tuple(argv), timeout_s))
        if argv[1] == "update":
            await asyncio.sleep(UPDATE_TAKES_S)
        return result

    return calls, runner


def test_brew_upgrade_runs_within_one_timeout_and_reports_ok() -> None:
    calls, runner = _recording_brew(CommandResult(returncode=0, stdout="", timed_out=False))

    outcome = asyncio.run(run_brew_upgrade(["llama.cpp"], 120.0, runner=runner))

    (_, update_timeout), (_, upgrade_timeout) = calls
    assert outcome == "ok"
    assert 119.0 < update_timeout <= 120.0
    assert 119.0 - UPDATE_TAKES_S < upgrade_timeout <= 120.0 - UPDATE_TAKES_S


def test_brew_upgrade_reports_failure_without_raising() -> None:
    calls, runner = _recording_brew(CommandResult(returncode=1, stdout="boom", timed_out=False))

    outcome = asyncio.run(run_brew_upgrade(["llama.cpp"], 120.0, runner=runner))

    assert outcome == "failed"
    assert [argv for argv, _ in calls] == [("brew", "update")]


def test_brew_upgrade_real_timeout_is_reported_as_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_brew(tmp_path, monkeypatch, sleep_s=60)

    outcome = asyncio.run(run_brew_upgrade(["llama.cpp"], 0.3, runner=run_command))

    assert outcome == "timeout"


def test_parse_memory_pressure_maps_kernel_levels() -> None:
    assert parse_memory_pressure("1\n") == "normal"
    assert parse_memory_pressure("2") == "warning"
    assert parse_memory_pressure("4") == "critical"
    assert parse_memory_pressure("9") is None
    assert parse_memory_pressure("not a number") is None


def test_parse_swap_used_mb_reads_the_used_figure() -> None:
    text = "total = 2048.00M  used = 12.50M  free = 2035.50M  (encrypted)"

    assert parse_swap_used_mb(text) == 12
    assert parse_swap_used_mb("garbage") is None


def _sysctl(values: dict[str, str]) -> CommandRunner:
    async def runner(argv: Sequence[str], timeout_s: float) -> CommandResult:
        key = argv[-1]
        if key not in values:
            return CommandResult(returncode=1, stdout="", timed_out=False)
        return CommandResult(returncode=0, stdout=values[key], timed_out=False)

    return runner


def test_host_telemetry_samples_pressure_and_swap() -> None:
    runner = _sysctl(
        {
            "kern.memorystatus_vm_pressure_level": "4",
            "vm.swapusage": "total = 2048.00M  used = 512.00M  free = 1536.00M",
        }
    )
    telemetry = HostTelemetry(runner)

    sample = asyncio.run(telemetry.sample())

    assert sample.memory_pressure == "critical"
    assert sample.swap_used_mb == 512


def test_host_telemetry_keeps_the_last_known_value_when_reads_fail() -> None:
    values = {
        "kern.memorystatus_vm_pressure_level": "2",
        "vm.swapusage": "total = 2048.00M  used = 64.00M  free = 1984.00M",
    }
    telemetry = HostTelemetry(_sysctl(values))
    asyncio.run(telemetry.sample())
    values.clear()

    sample = asyncio.run(telemetry.sample())

    assert sample.memory_pressure == "warning"
    assert sample.swap_used_mb == 64


def test_read_hardware_uses_sysctl_and_falls_back_when_missing() -> None:
    runner = _sysctl({"machdep.cpu.brand_string": "Apple M4", "iogpu.wired_limit_mb": "12288"})

    hardware = asyncio.run(read_hardware(runner))

    assert hardware["chip"] == "Apple M4"
    assert hardware["wired_limit_mb"] == 12288
    assert isinstance(hardware["memory_bytes"], int)
    assert hardware["memory_bytes"] > 0
