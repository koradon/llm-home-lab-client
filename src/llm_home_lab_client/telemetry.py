"""Passive host telemetry: memory pressure, swap, and hardware facts.

Every read is a bounded command. A failed or unparseable read keeps the last known value, and
nothing here blocks a request or changes a slot count.
"""

from __future__ import annotations

import os
import platform
import re
from dataclasses import dataclass

from llm_home_lab_client.process import CommandRunner

SAMPLE_TIMEOUT_S = 5.0
PRESSURE_LEVELS = {1: "normal", 2: "warning", 4: "critical"}
SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9.]+)M")


@dataclass(frozen=True)
class HostSample:
    memory_pressure: str
    swap_used_mb: int


def parse_memory_pressure(text: str) -> str | None:
    """Map the kernel's ``kern.memorystatus_vm_pressure_level`` value to a contract label."""
    try:
        return PRESSURE_LEVELS.get(int(text.strip()))
    except ValueError:
        return None


def parse_swap_used_mb(text: str) -> int | None:
    """Read the ``used`` figure from ``vm.swapusage`` (for example ``used = 12.50M``)."""
    match = SWAP_USED_RE.search(text)
    return int(float(match.group(1))) if match else None


class HostTelemetry:
    """Samples memory pressure and swap with bounded reads."""

    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner
        self._last = HostSample(memory_pressure="normal", swap_used_mb=0)

    async def sample(self) -> HostSample:
        pressure = await _sysctl(self._runner, "kern.memorystatus_vm_pressure_level")
        swap = await _sysctl(self._runner, "vm.swapusage")
        memory_pressure = parse_memory_pressure(pressure) if pressure else None
        swap_used = parse_swap_used_mb(swap) if swap else None
        self._last = HostSample(
            memory_pressure=memory_pressure or self._last.memory_pressure,
            swap_used_mb=self._last.swap_used_mb if swap_used is None else swap_used,
        )
        return self._last


async def _sysctl(runner: CommandRunner, key: str) -> str | None:
    result = await runner(("sysctl", "-n", key), SAMPLE_TIMEOUT_S)
    if result.timed_out or result.returncode != 0:
        return None
    return result.stdout.strip() or None


async def read_hardware(runner: CommandRunner) -> dict[str, object]:
    """Return the contract's Hardware object. Missing sysctl values fall back to safe defaults."""
    chip = await _sysctl(runner, "machdep.cpu.brand_string") or platform.machine()
    wired_text = await _sysctl(runner, "iogpu.wired_limit_mb")
    wired_limit_mb = int(wired_text) if wired_text and wired_text.isdigit() else 0
    memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "os_version": platform.mac_ver()[0] or platform.release(),
        "chip": chip,
        "memory_bytes": memory_bytes,
        "wired_limit_mb": wired_limit_mb,
    }
