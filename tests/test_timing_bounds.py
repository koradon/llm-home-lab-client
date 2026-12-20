"""Holder TTLs and move timeouts stay inside the contract's range.

Intent: ``ttl_s``, ``drain_timeout_s`` and ``warmup_timeout_s`` have a maximum in the contract.
Switch and vacate check and compute every value before their first state change, so a value out
of range is refused with 400 and the node stays as it was. The maximum is no lower than the
longest holder TTL the gateway sends, and the node's policy timings, which the gateway sends
back as these fields, are clamped into the same range when node.toml loads.
"""

import asyncio
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client.config import load_config
from llm_home_lab_client.contract import load_contract, timing_ceilings, validate_response_body
from llm_home_lab_client.node import NodeError, NodeService
from llm_home_lab_client.proxy import create_app
from tests.support import SECOND_MODEL, FakeClock, make_config, running_node, settle

DOCUMENT = load_contract()
CEILINGS = timing_ceilings()
HOLDER = "lab-gateway"
TOKEN = "shared-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
REPO_NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"
# float() of this 401-digit integer raises OverflowError.
OVERFLOWING = 10**400
# The gateway's default ORCHESTRATOR_LEASE_MAX_CEILING_S: no lease, so no vacate TTL, is longer.
GATEWAY_LONGEST_LEASE_S = 10800

SWITCH = ("/v1/node/switch", {"engine": "llama-cpp", "model": SECOND_MODEL, "holder": HOLDER})
VACATE = ("/v1/node/vacate", {"holder": HOLDER})
FIRST_MOVES = [
    (SWITCH, "ttl_s", CEILINGS.holder_ttl_s + 1),
    (SWITCH, "drain_timeout_s", CEILINGS.drain_timeout_s + 1),
    (SWITCH, "warmup_timeout_s", CEILINGS.warmup_timeout_s + 1),
    (SWITCH, "drain_timeout_s", OVERFLOWING),
    (SWITCH, "ttl_s", OVERFLOWING),
    (VACATE, "ttl_s", CEILINGS.holder_ttl_s + 1),
    (VACATE, "drain_timeout_s", CEILINGS.drain_timeout_s + 1),
    (VACATE, "ttl_s", OVERFLOWING),
]

Operation = tuple[str, dict[str, Any]]


def _case_id(case: tuple[Operation, str, int]) -> str:
    (path, _), field, value = case
    size = "overflowing" if value == OVERFLOWING else "above-maximum"
    return f"{path.rsplit('/', 1)[-1]}-{field}-{size}"


def _hold_by_switch(node: NodeService) -> None:
    node.switch(
        engine="llama-cpp",
        model=SECOND_MODEL,
        holder=HOLDER,
        ttl_s=None,
        drain_timeout_s=None,
        warmup_timeout_s=None,
    )


def _hold_by_vacate(node: NodeService) -> None:
    node.vacate(holder=HOLDER, ttl_s=None, drain_timeout_s=None)


async def _post_to_node(
    tmp_path: Path,
    operation: Operation,
    fields: dict[str, int],
    hold: Callable[[NodeService], None] | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Post to a booted node, held first by ``hold`` when given.

    Returns the answer's status and body, and the node's status before and after the call.
    """
    path, body = operation
    async with running_node(make_config(tmp_path)) as node:
        if hold is not None:
            hold(node)
            await settle(node)
        async with TestClient(TestServer(create_app(node, DOCUMENT, TOKEN))) as client:
            before = node.status()

            resp = await client.post(path, json={**body, **fields}, headers=AUTH)

            payload = await resp.json()
            await settle(node)
            return resp.status, payload, before, node.status()


@pytest.mark.parametrize(
    ("operation", "field", "value"), FIRST_MOVES, ids=[_case_id(c) for c in FIRST_MOVES]
)
def test_a_timing_out_of_range_is_refused_with_400_and_the_node_stays_as_it_was(
    tmp_path: Path, operation: Operation, field: str, value: int
) -> None:
    status, payload, before, after = asyncio.run(_post_to_node(tmp_path, operation, {field: value}))

    assert status == 400
    assert payload["error"]["code"] == "invalid_request"
    validate_response_body(DOCUMENT, operation[0], "post", "400", payload)
    assert after == before


@pytest.mark.parametrize(
    ("operation", "hold"),
    [(SWITCH, _hold_by_switch), (VACATE, _hold_by_vacate)],
    ids=["switch", "vacate"],
)
def test_a_holder_renewing_with_a_ttl_out_of_range_is_refused_and_keeps_its_expiry(
    tmp_path: Path, operation: Operation, hold: Callable[[NodeService], None]
) -> None:
    status, payload, before, after = asyncio.run(
        _post_to_node(tmp_path, operation, {"ttl_s": CEILINGS.holder_ttl_s + 1}, hold)
    )

    assert status == 400
    assert payload["error"]["code"] == "invalid_request"
    assert before["holder"] == HOLDER
    assert after == before


def _switch_with(node: NodeService, timings: dict[str, int]) -> None:
    node.switch(
        engine="llama-cpp",
        model=SECOND_MODEL,
        holder=HOLDER,
        ttl_s=timings.get("ttl_s"),
        drain_timeout_s=timings.get("drain_timeout_s"),
        warmup_timeout_s=timings.get("warmup_timeout_s"),
    )


def _vacate_with(node: NodeService, timings: dict[str, int]) -> None:
    node.vacate(
        holder=HOLDER, ttl_s=timings.get("ttl_s"), drain_timeout_s=timings.get("drain_timeout_s")
    )


@pytest.mark.parametrize(
    ("move", "field", "ceiling"),
    [
        (_switch_with, "ttl_s", CEILINGS.holder_ttl_s),
        (_switch_with, "drain_timeout_s", CEILINGS.drain_timeout_s),
        (_switch_with, "warmup_timeout_s", CEILINGS.warmup_timeout_s),
        (_vacate_with, "ttl_s", CEILINGS.holder_ttl_s),
        (_vacate_with, "drain_timeout_s", CEILINGS.drain_timeout_s),
    ],
    ids=[
        "switch-ttl_s",
        "switch-drain_timeout_s",
        "switch-warmup_timeout_s",
        "vacate-ttl_s",
        "vacate-drain_timeout_s",
    ],
)
def test_the_node_itself_refuses_a_timing_above_the_maximum_before_changing_state(
    tmp_path: Path,
    move: Callable[[NodeService, dict[str, int]], None],
    field: str,
    ceiling: int,
) -> None:
    async def scenario() -> tuple[NodeError, dict[str, Any], dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            before = node.status()

            with pytest.raises(NodeError) as refused:
                move(node, {field: ceiling + 1})

            await settle(node)
            return refused.value, before, node.status()

    refused, before, after = asyncio.run(scenario())

    assert (refused.status, refused.code) == (400, "invalid_request")
    assert after == before


def test_vacate_accepts_the_longest_lease_the_gateway_sends(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                resp = await client.post(
                    "/v1/node/vacate",
                    json={"holder": HOLDER, "ttl_s": GATEWAY_LONGEST_LEASE_S},
                    headers=AUTH,
                )

                await settle(node)
                return resp.status, node.status(), clock

    status, node_status, clock = asyncio.run(scenario())

    assert status == 202
    assert node_status["state"] == "vacant"
    expected = clock.now + timedelta(seconds=GATEWAY_LONGEST_LEASE_S)
    assert node_status["holder_expires_at"] == expected.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_policy_timings_outside_the_range_are_clamped_when_node_toml_loads(
    tmp_path: Path,
) -> None:
    text = (
        REPO_NODE_TOML.read_text(encoding="utf-8")
        .replace("default_holder_ttl_s = 180", "default_holder_ttl_s = 1000000000")
        .replace("drain_timeout_s = 180", "drain_timeout_s = 0")
        .replace("cold_warmup_timeout_s = 1200", "cold_warmup_timeout_s = 100000")
    )
    path = tmp_path / "node.toml"
    path.write_text(text, encoding="utf-8")

    policy = load_config(path).policy

    assert policy.default_holder_ttl_s == CEILINGS.holder_ttl_s
    assert policy.drain_timeout_s == 1
    assert policy.warm_switch_timeout_s == 300
    assert policy.cold_warmup_timeout_s == CEILINGS.warmup_timeout_s
