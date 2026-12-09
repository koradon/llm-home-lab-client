"""Announce this node to the gateway. The node is the client; the gateway serves the route."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp

from llm_home_lab_client.config import NodeConfig

LOG = logging.getLogger(__name__)
ANNOUNCE_PATH = "/v1/nodes/announce"
ACCEPTED = 202


class AnnounceError(RuntimeError):
    """The gateway refused or could not receive an announcement."""


def build_payload(config: NodeConfig, catalog_revision: str, reason: str) -> dict[str, Any]:
    return {
        "contract_version": config.contract_version,
        "node_id": config.node_id,
        "base_url": config.base_url,
        "catalog_revision": catalog_revision,
        "reason": reason,
    }


async def send_announce(
    session: aiohttp.ClientSession,
    gateway_url: str,
    token: str | None,
    payload: dict[str, Any],
) -> None:
    """POST one announcement; anything but 202 raises AnnounceError."""
    url = f"{gateway_url.rstrip('/')}{ANNOUNCE_PATH}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with session.post(url, json=payload, headers=headers) as resp:
        if resp.status != ACCEPTED:
            body = (await resp.text())[:200]
            raise AnnounceError(f"gateway answered {resp.status}: {body}")


async def announce_with_retry(
    session: aiohttp.ClientSession,
    gateway_url: str,
    token: str | None,
    payload: dict[str, Any],
    *,
    attempts: int = 5,
    delay_s: float = 5.0,
) -> bool:
    """Send an announcement, retrying a bounded number of times. Returns whether it landed."""
    for attempt in range(1, attempts + 1):
        try:
            await send_announce(session, gateway_url, token, payload)
        except (AnnounceError, aiohttp.ClientError, TimeoutError, OSError) as exc:
            LOG.warning("announce %s attempt %d failed: %s", payload["reason"], attempt, exc)
            if attempt < attempts:
                await asyncio.sleep(delay_s)
            continue
        return True
    return False
