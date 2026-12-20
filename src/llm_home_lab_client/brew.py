"""Bounded Homebrew upgrade of the formulae node.toml names, run once when the node service starts.

It is off unless ``node.brew_upgrade`` names at least one formula, so a start upgrades nothing,
the engine binary included, that the node's owner did not name.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from llm_home_lab_client.process import CommandRunner

LOG = logging.getLogger(__name__)
BREW = "brew"


def _timed_out(timeout_s: float) -> str:
    LOG.warning("brew upgrade timed out after %ss; continuing startup", timeout_s)
    return "timeout"


async def run_brew_upgrade(
    formulae: Sequence[str],
    timeout_s: float,
    *,
    runner: CommandRunner,
) -> str:
    """Run ``brew update``, then ``brew upgrade --formula`` on ``formulae``, within ``timeout_s``.

    Returns ``off`` without starting brew when ``formulae`` is empty, else ``ok``, ``failed`` or
    ``timeout``. A non-zero exit or timeout is logged and returned rather than raised, so a brew
    problem does not keep the node from starting. ``runner`` has no default so that every caller
    chooses the environment brew gets.
    """
    if not formulae:
        return "off"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    for argv in ((BREW, "update"), (BREW, "upgrade", "--formula", *formulae)):
        remaining = deadline - loop.time()
        if remaining <= 0:
            return _timed_out(timeout_s)
        result = await runner(argv, remaining)
        if result.timed_out:
            return _timed_out(timeout_s)
        if result.returncode != 0:
            LOG.warning("%s %s exited %s; continuing startup", *argv[:2], result.returncode)
            return "failed"
    return "ok"
