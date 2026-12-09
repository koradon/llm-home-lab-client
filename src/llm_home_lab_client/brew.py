"""Bounded ``brew update && brew upgrade`` run once when the node service starts."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from llm_home_lab_client.process import CommandRunner, run_command

LOG = logging.getLogger(__name__)
BREW_UPDATE_ARGV: tuple[str, ...] = ("sh", "-c", "brew update && brew upgrade")


async def run_brew_update(
    timeout_s: float,
    *,
    argv: Sequence[str] = BREW_UPDATE_ARGV,
    runner: CommandRunner = run_command,
) -> str:
    """Run the update within ``timeout_s``. Returns ``ok``, ``failed`` or ``timeout``.

    A non-zero exit or timeout is logged and returned rather than raised, so a brew problem does
    not keep the node from starting.
    """
    result = await runner(argv, timeout_s)
    if result.timed_out:
        LOG.warning("brew update timed out after %ss; continuing startup", timeout_s)
        return "timeout"
    if result.returncode != 0:
        LOG.warning("brew update exited %s; continuing startup", result.returncode)
        return "failed"
    return "ok"
