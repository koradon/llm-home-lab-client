"""POST /v1/node/vacate: lend a shared node to a measurement with no engine running.

Intent: a shared Mini is borrowed for the length of a measurement. The node drains, stops its
engine, reports ``vacant`` and keeps the holder with a TTL. A release, a forced release or the
TTL's expiry starts the default engine and model again.
"""

import asyncio
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client.contract import load_contract, validate_response_body
from llm_home_lab_client.node import NodeError, NodeService
from llm_home_lab_client.proxy import create_app
from tests.support import (
    DEFAULT_MODEL,
    SECOND_MODEL,
    FakeClock,
    make_config,
    running_node,
    settle,
)

DOCUMENT = load_contract()
HOLDER = "lab-gateway"
TOKEN = "shared-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _expires(clock: FakeClock, ttl_s: int) -> str:
    return (clock.now + timedelta(seconds=ttl_s)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _vacate(
    node: NodeService,
    *,
    holder: str = HOLDER,
    ttl_s: int | None = None,
    drain_timeout_s: int | None = None,
) -> tuple[int, dict[str, Any]]:
    return node.vacate(holder=holder, ttl_s=ttl_s, drain_timeout_s=drain_timeout_s)


def _engine_pid(node: NodeService) -> int:
    child = node._child
    assert child is not None and child._proc is not None
    return child._proc.pid


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_vacate_stops_the_engine_and_holds_the_node_vacant(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, bool, dict[str, Any], dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            engine_pid = _engine_pid(node)

            code, accepted = _vacate(node)

            await settle(node)
            return code, _process_exists(engine_pid), accepted, node.status(), clock

    code, engine_running, accepted, status, clock = asyncio.run(scenario())

    assert code == 202
    assert accepted["state"] == "draining"
    validate_response_body(DOCUMENT, "/v1/node/vacate", "post", "202", accepted)
    assert not engine_running
    assert status["state"] == "vacant"
    assert status["ready"] is False
    assert status["active_engine"] is None
    assert status["active_model"] is None
    assert status["engine_total_slots"] is None
    assert status["holder"] == HOLDER
    assert status["holder_expires_at"] == _expires(clock, 180)
    validate_response_body(DOCUMENT, "/v1/node/status", "get", "200", status)


def test_the_same_holder_renews_a_vacant_node_with_200(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _vacate(node)
            await settle(node)
            clock.advance(60)

            code, renewed = _vacate(node, ttl_s=600)

            return code, renewed, clock

    code, renewed, clock = asyncio.run(scenario())

    assert code == 200
    assert renewed["state"] == "vacant"
    assert renewed["holder_expires_at"] == _expires(clock, 600)
    validate_response_body(DOCUMENT, "/v1/node/vacate", "post", "200", renewed)


def test_another_holder_can_neither_vacate_nor_switch_a_vacant_node(tmp_path: Path) -> None:
    async def scenario() -> tuple[list[tuple[int, str]], str]:
        async with running_node(make_config(tmp_path)) as node:
            _vacate(node)
            await settle(node)

            with pytest.raises(NodeError) as vacate_refused:
                _vacate(node, holder="someone-else")
            with pytest.raises(NodeError) as switch_refused:
                node.switch(
                    engine="llama-cpp",
                    model=DEFAULT_MODEL,
                    holder="someone-else",
                    ttl_s=None,
                    drain_timeout_s=None,
                    warmup_timeout_s=None,
                )

            refusals = [(r.value.status, r.value.code) for r in (vacate_refused, switch_refused)]
            return refusals, node.state

    refusals, state = asyncio.run(scenario())

    assert refusals == [(409, "held_by_other"), (409, "held_by_other")]
    assert state == "vacant"


def test_releasing_a_vacant_node_starts_the_default_engine_again(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any], bool]:
        async with running_node(make_config(tmp_path)) as node:
            _vacate(node)
            await settle(node)

            code = node.release(holder=HOLDER, force=False)

            await settle(node)
            return code, node.status(), _process_exists(_engine_pid(node))

    code, status, engine_running = asyncio.run(scenario())

    assert code == 202
    assert status["state"] == "ready"
    assert status["active_engine"] == "llama-cpp"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None
    assert status["holder_expires_at"] is None
    assert engine_running


def test_another_holder_releases_a_vacant_node_only_with_force(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, str, int, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            _vacate(node)
            await settle(node)
            with pytest.raises(NodeError) as refused:
                node.release(holder="someone-else", force=False)

            code = node.release(holder="someone-else", force=True)

            await settle(node)
            return refused.value.status, refused.value.code, code, node.status()

    refused_status, refused_code, code, status = asyncio.run(scenario())

    assert (refused_status, refused_code) == (403, "holder_mismatch")
    assert code == 202
    assert status["state"] == "ready"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None


def test_ttl_expiry_of_a_vacant_node_starts_the_default_without_a_release(
    tmp_path: Path,
) -> None:
    async def scenario() -> tuple[str, dict[str, Any]]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _vacate(node, ttl_s=30)
            await settle(node)
            clock.advance(29)
            before_expiry = node.status()["state"]
            clock.advance(2)

            node.expire_holder()

            await settle(node)
            return before_expiry, node.status()

    before_expiry, status = asyncio.run(scenario())

    assert before_expiry == "vacant"
    assert status["state"] == "ready"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None
    assert status["holder_expires_at"] is None


def test_the_ttl_starts_only_once_the_engine_has_stopped(tmp_path: Path) -> None:
    async def scenario() -> tuple[dict[str, Any], dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            node.begin_request(occupies_slot=True)
            _vacate(node)
            clock.advance(600)

            while_draining = node.status()

            node.end_request(occupies_slot=True)
            await settle(node)
            return while_draining, node.status(), clock

    while_draining, vacant, clock = asyncio.run(scenario())

    assert while_draining["state"] == "draining"
    assert while_draining["holder"] == HOLDER
    assert while_draining["holder_expires_at"] is None
    assert vacant["state"] == "vacant"
    assert vacant["holder_expires_at"] == _expires(clock, 180)


def test_a_drain_timeout_abandons_the_vacate_and_the_default_keeps_serving(
    tmp_path: Path,
) -> None:
    async def scenario() -> tuple[dict[str, Any], int, int]:
        async with running_node(make_config(tmp_path)) as node:
            engine_pid = _engine_pid(node)
            node.begin_request(occupies_slot=True)

            _vacate(node, drain_timeout_s=1)

            await settle(node)
            node.end_request(occupies_slot=True)
            return node.status(), engine_pid, _engine_pid(node)

    status, pid_before, pid_after = asyncio.run(scenario())

    assert status["state"] == "ready"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None
    assert pid_after == pid_before


def test_the_holder_of_a_vacant_node_may_switch_it_to_a_model(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            _vacate(node)
            await settle(node)

            code, _ = node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )

            await settle(node)
            return code, node.status()

    code, status = asyncio.run(scenario())

    assert code == 202
    assert status["state"] == "ready"
    assert status["active_model"] == SECOND_MODEL
    assert status["holder"] == HOLDER


def test_the_holder_of_a_switched_model_may_vacate_without_releasing(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, bool, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            await settle(node)
            second_model_pid = _engine_pid(node)

            code, _ = _vacate(node)

            await settle(node)
            return code, _process_exists(second_model_pid), node.status()

    code, second_model_running, status = asyncio.run(scenario())

    assert code == 202
    assert not second_model_running
    assert status["state"] == "vacant"
    assert status["active_model"] is None
    assert status["holder"] == HOLDER


async def _with_client(tmp_path: Path, scenario: Any) -> Any:
    async with running_node(make_config(tmp_path)) as node:
        app = create_app(node, DOCUMENT, TOKEN)
        async with TestClient(TestServer(app)) as client:
            return await scenario(node, client)


def test_vacate_over_http_needs_the_bearer_and_a_valid_body(tmp_path: Path) -> None:
    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> list[tuple[int, str]]:
        results: list[tuple[int, str]] = []
        attempts: list[tuple[dict[str, str], Any]] = [
            ({}, {"holder": HOLDER}),
            ({"Authorization": "Bearer wrong"}, {"holder": HOLDER}),
            (AUTH, {}),
            (AUTH, {"holder": ""}),
            (AUTH, {"holder": HOLDER, "ttl_s": 0}),
            (AUTH, {"holder": HOLDER, "model": DEFAULT_MODEL}),
        ]
        for headers, body in attempts:
            resp = await client.post("/v1/node/vacate", json=body, headers=headers)
            results.append((resp.status, (await resp.json())["error"]["code"]))
        assert node.state == "ready"
        return results

    results = asyncio.run(_with_client(tmp_path, scenario))

    assert results == [
        (403, "invalid_bearer"),
        (403, "invalid_bearer"),
        (400, "invalid_request"),
        (400, "invalid_request"),
        (400, "invalid_request"),
        (400, "invalid_request"),
    ]


def test_a_vacant_node_refuses_passthrough_with_503_until_released(tmp_path: Path) -> None:
    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        vacated = await client.post(
            "/v1/node/vacate", json={"holder": HOLDER, "ttl_s": 600}, headers=AUTH
        )
        seen["vacated"] = (vacated.status, await vacated.json())
        await settle(node)
        status = await client.get("/v1/node/status", headers=AUTH)
        seen["status"] = await status.json()
        refused = await client.get("/props", headers=AUTH)
        seen["refused"] = (refused.status, await refused.json())

        released = await client.post("/v1/node/release", json={"holder": HOLDER}, headers=AUTH)

        seen["released"] = (released.status, await released.json())
        await settle(node)
        seen["served"] = (await client.get("/props", headers=AUTH)).status
        return seen

    seen = asyncio.run(_with_client(tmp_path, scenario))

    assert seen["vacated"][0] == 202
    validate_response_body(DOCUMENT, "/v1/node/vacate", "post", "202", seen["vacated"][1])
    assert seen["status"]["state"] == "vacant"
    validate_response_body(DOCUMENT, "/v1/node/status", "get", "200", seen["status"])
    assert seen["refused"][0] == 503
    assert seen["refused"][1]["error"]["code"] == "engine_unavailable"
    validate_response_body(DOCUMENT, "/props", "get", "503", seen["refused"][1])
    assert seen["released"][0] == 202
    validate_response_body(DOCUMENT, "/v1/node/release", "post", "202", seen["released"][1])
    assert seen["served"] == 200
