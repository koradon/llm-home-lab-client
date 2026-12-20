"""Run the node service: brew upgrade, proxy on 0.0.0.0:8081, boot, announce, watchdog, telemetry.

The proxy starts before the default engine finishes warming, so ``/health`` and
``/v1/node/status`` answer during a boot. The brew upgrade runs only for the formulae
``node.brew_upgrade`` names and is bounded; the default engine starts only after it finishes,
fails, or times out. Every child process gets the node's environment without the token variable.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import aiohttp
from aiohttp import web

from llm_home_lab_client.announce import announce_with_retry, build_payload
from llm_home_lab_client.brew import run_brew_upgrade
from llm_home_lab_client.config import NodeConfig, load_config
from llm_home_lab_client.contract import load_contract
from llm_home_lab_client.node import NodeService
from llm_home_lab_client.process import (
    CommandResult,
    CommandRunner,
    child_environment,
    run_command,
)
from llm_home_lab_client.proxy import create_app, create_runner
from llm_home_lab_client.telemetry import HostTelemetry, read_hardware

LOG = logging.getLogger("llm_home_lab_client")
TELEMETRY_INTERVAL_S = 5.0
WATCHDOG_INTERVAL_S = 1.0


def read_token(env_name: str) -> str | None:
    if not env_name:
        return None
    return os.environ.get(env_name) or None


def check_auth(config: NodeConfig, token: str | None) -> None:
    """Refuse to run without a token unless the proxy listens on loopback or the config allows it.

    The refusal is a SystemExit, so the command prints its message and exits with status 1.
    """
    if token:
        return
    if not config.listens_on_loopback and not config.allow_unauthenticated:
        missing = (
            f"environment variable {config.token_env} is unset or empty"
            if config.token_env
            else "node.token_env is not set"
        )
        raise SystemExit(
            f"refusing to start without a bearer token: {missing} and proxy.listen_host "
            f"{config.listen_host!r} is not a loopback address; set the token, listen on "
            "127.0.0.1, or set proxy.allow_unauthenticated = true"
        )
    LOG.warning(
        "running without bearer auth: anyone who reaches %s:%s can use every node operation",
        config.listen_host,
        config.listen_port,
    )


async def _every(interval_s: float, step: Callable[[], Awaitable[None]]) -> None:
    while True:
        try:
            await step()
        except Exception:
            LOG.exception("periodic step failed; retrying in %ss", interval_s)
        await asyncio.sleep(interval_s)


async def _announce(
    session: aiohttp.ClientSession,
    config: NodeConfig,
    token: str | None,
    revision: str,
    reason: str,
) -> None:
    payload = build_payload(config, revision, reason)
    if not await announce_with_retry(session, config.gateway_url, token, payload):
        LOG.error("announce %s never reached the gateway", reason)


async def _brew_then_boot(node: NodeService, config: NodeConfig, runner: CommandRunner) -> None:
    try:
        outcome = await run_brew_upgrade(config.brew_upgrade, config.brew_timeout_s, runner=runner)
        LOG.info("brew upgrade: %s", outcome)
    except Exception:
        LOG.exception("brew upgrade failed; booting the default engine anyway")
    await node.boot()


async def run(config: NodeConfig, token: str | None) -> None:
    check_auth(config, token)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    async def run_without_token(argv: Sequence[str], timeout_s: float) -> CommandResult:
        return await run_command(argv, timeout_s, env=child_environment(config.token_env))

    async with aiohttp.ClientSession() as session:

        async def announce_change(revision: str) -> None:
            await _announce(session, config, token, revision, "catalog-change")

        async def expire() -> None:
            node.expire_holder()

        node = NodeService(
            config,
            session=session,
            telemetry=HostTelemetry(run_without_token),
            hardware=await read_hardware(run_without_token),
            on_catalog_change=announce_change,
        )
        app = create_app(
            node, load_contract(), token, idle_read_timeout_s=config.idle_read_timeout_s
        )
        runner = create_runner(app)
        await runner.setup()
        background: list[asyncio.Task[None]] = []
        try:
            await web.TCPSite(runner, config.listen_host, config.listen_port).start()
            LOG.info("node proxy listening on %s:%s", config.listen_host, config.listen_port)
            await node.refresh_catalog(announce_change=False)
            background.append(asyncio.create_task(_brew_then_boot(node, config, run_without_token)))
            background.append(
                asyncio.create_task(
                    _announce(session, config, token, node.catalog_revision, "startup")
                )
            )
            background.append(asyncio.create_task(_every(WATCHDOG_INTERVAL_S, expire)))
            background.append(
                asyncio.create_task(_every(TELEMETRY_INTERVAL_S, node.sample_telemetry))
            )
            await stop.wait()
        finally:
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await node.shutdown()
            await runner.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-home-lab-node", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("node.toml"))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_config(args.config)
    token = read_token(config.token_env)
    asyncio.run(run(config, token))
    return 0


if __name__ == "__main__":
    sys.exit(main())
