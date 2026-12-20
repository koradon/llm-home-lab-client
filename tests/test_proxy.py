import asyncio
import gzip
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client.contract import load_contract, validate_response_body
from llm_home_lab_client.node import NodeService
from llm_home_lab_client.proxy import NODE_MAX_BODY_BYTES, create_app
from tests.support import (
    SECOND_MODEL,
    SLOW_MODEL,
    free_port,
    make_config,
    running_node,
    settle,
)

DOCUMENT = load_contract()
TOKEN = "shared-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
JSON_AUTH = {**AUTH, "Content-Type": "application/json"}
SLOW_EXTRA = ("--slow-model", SLOW_MODEL)
HOLDER_MAX = DOCUMENT["components"]["schemas"]["SwitchRequest"]["properties"]["holder"]["maxLength"]
NODE_MOVES: dict[str, dict[str, Any]] = {
    "/v1/node/switch": {"engine": "llama-cpp", "model": SECOND_MODEL, "holder": "gw"},
    "/v1/node/vacate": {"holder": "gw"},
    "/v1/node/release": {"holder": "gw", "force": True},
}


async def _with_client(tmp_path: Path, scenario: Any) -> Any:
    config = make_config(tmp_path, llama_extra=SLOW_EXTRA)
    async with running_node(config) as node:
        app = create_app(node, DOCUMENT, TOKEN)
        async with TestClient(TestServer(app)) as client:
            return await scenario(node, client)


def test_health_is_public_and_reports_liveness(tmp_path: Path) -> None:
    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> tuple[int, Any]:
        resp = await client.get("/health")
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    assert body == {"status": "ok"}


def test_node_operations_and_passthrough_refuse_a_missing_or_wrong_bearer(tmp_path: Path) -> None:
    async def scenario(
        node: NodeService, client: TestClient[web.Request, web.Application]
    ) -> list[tuple[int, str]]:
        results: list[tuple[int, str]] = []
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"}):
            for method, path in (("get", "/v1/node/status"), ("get", "/props")):
                resp = await client.request(method, path, headers=headers)
                body = await resp.json()
                results.append((resp.status, body["error"]["code"]))
        return results

    results = asyncio.run(_with_client(tmp_path, scenario))

    assert results == [(403, "invalid_bearer")] * 6


def test_status_with_the_bearer_matches_the_contract(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.get("/v1/node/status", headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    validate_response_body(DOCUMENT, "/v1/node/status", "get", "200", body)


def test_an_engine_that_is_not_a_router_gets_the_query_as_sent(tmp_path: Path) -> None:
    path = f"/props?model={SECOND_MODEL}&autoload=true"

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.get(path, headers=AUTH)
        return (await resp.json())["path"]

    forwarded = asyncio.run(_with_client(tmp_path, scenario))

    assert forwarded == path


def test_passthrough_rewrites_host_and_does_not_forward_the_bearer(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.get("/props", headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    assert body["host"] == "127.0.0.1"
    assert body["path"] == "/props"
    assert body["authorization"] is None
    assert body["total_slots"] == 8


def test_chat_completions_are_forwarded_unchanged(tmp_path: Path) -> None:
    payload = {"messages": [{"role": "user", "content": "hi"}], "stream": False}

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post("/v1/chat/completions", json=payload, headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    assert json.loads(body["body"]) == {**payload, "id_slot": 0}


def test_forwarded_request_drops_the_client_content_encoding_after_decoding(tmp_path: Path) -> None:
    payload = {"content": "hi"}
    compressed = gzip.compress(json.dumps(payload).encode())

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post(
            "/tokenize",
            data=compressed,
            headers={**AUTH, "Content-Encoding": "gzip", "Content-Type": "application/json"},
        )
        return await resp.json()

    body = asyncio.run(_with_client(tmp_path, scenario))

    assert body["content_encoding"] is None
    assert json.loads(body["body"]) == payload


def test_switch_with_an_invalid_body_is_refused_with_400(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post(
            "/v1/node/switch", json={"engine": "llama-cpp", "model": SECOND_MODEL}, headers=AUTH
        )
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 400
    assert body["error"]["code"] == "invalid_request"
    validate_response_body(DOCUMENT, "/v1/node/switch", "post", "400", body)


def test_release_with_an_invalid_body_is_refused_with_400(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post("/v1/node/release", json={"force": True}, headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 400
    validate_response_body(DOCUMENT, "/v1/node/release", "post", "400", body)


def test_switch_to_an_unknown_model_is_404_with_an_error_body(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post(
            "/v1/node/switch",
            json={"engine": "llama-cpp", "model": "no-such-model", "holder": "gw"},
            headers=AUTH,
        )
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 404
    assert body["error"]["code"] == "unknown_model"


def test_switch_then_release_by_a_wrong_holder_is_403(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        switched = await client.post(
            "/v1/node/switch",
            json={"engine": "llama-cpp", "model": SECOND_MODEL, "holder": "gw"},
            headers=AUTH,
        )
        released = await client.post("/v1/node/release", json={"holder": "intruder"}, headers=AUTH)
        await settle(node)
        return switched.status, released.status, await released.json()

    switched, released, body = asyncio.run(_with_client(tmp_path, scenario))

    assert switched == 202
    assert released == 403
    assert body["error"]["code"] == "holder_mismatch"


def test_passthrough_is_refused_with_503_while_the_node_switches(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        await client.post(
            "/v1/node/switch",
            json={
                "engine": "llama-cpp",
                "model": SLOW_MODEL,
                "holder": "gw",
                "warmup_timeout_s": 2,
            },
            headers=AUTH,
        )
        during = await client.get("/props", headers=AUTH)
        during_status = during.status
        during_body = await during.json()
        await settle(node)
        after = await client.get("/props", headers=AUTH)
        return during_status, during_body, after.status, node.state

    during, body, after, state = asyncio.run(_with_client(tmp_path, scenario))

    assert during == 503
    validate_response_body(DOCUMENT, "/props", "get", "503", body)
    assert after == 200
    assert state == "ready"


def test_engine_that_cannot_be_reached_is_502_with_an_error_body(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        with patch.object(node, "begin_request", return_value=free_port()):
            resp = await client.get("/props", headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 502
    assert body["error"]["code"] == "engine_unreachable"
    validate_response_body(DOCUMENT, "/props", "get", "502", body)


def test_a_request_whose_engine_changes_before_it_is_forwarded_is_refused_with_503(
    tmp_path: Path,
) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        real_read = web.Request.read

        async def read_while_engine_restarts(request: web.Request) -> bytes:
            body = await real_read(request)
            node._generation += 1
            return body

        with patch.object(web.Request, "read", read_while_engine_restarts):
            resp = await client.post(
                "/tokenize",
                data=b'{"content": "hi"}',
                headers={**AUTH, "Content-Type": "application/json"},
            )
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 503
    assert body["error"]["code"] == "engine_unavailable"
    validate_response_body(DOCUMENT, "/tokenize", "post", "503", body)


def test_an_engine_that_drops_mid_stream_gets_no_second_status(tmp_path: Path) -> None:
    async def truncating_engine(request: web.Request) -> web.StreamResponse:
        reply = web.StreamResponse(status=200, headers={"Content-Length": "100"})
        await reply.prepare(request)
        await reply.write(b"x" * 10)
        assert request.transport is not None
        request.transport.close()
        return reply

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        upstream_app = web.Application()
        upstream_app.router.add_get("/props", truncating_engine)
        async with TestServer(upstream_app) as upstream:
            with patch.object(node, "begin_request", return_value=upstream.port):
                resp = await client.get("/props", headers=AUTH)
                try:
                    body = await resp.read()
                except aiohttp.ClientPayloadError:
                    body = b""
        return resp.status, body

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    assert b"engine_unreachable" not in body


def test_status_and_count_tokens_passthrough_forward_without_slot_pinning(tmp_path: Path) -> None:
    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        status_resp = await client.get("/status", headers=AUTH)
        status_body = await status_resp.json()

        count_resp = await client.post(
            "/v1/chat/completions/count_tokens",
            json={"model": "gemma-4-e4b-it", "messages": [{"role": "user", "content": "hi"}]},
            headers=AUTH,
        )
        count_body = await count_resp.json()
        return status_resp.status, status_body, count_resp.status, count_body, node.status()

    s_code, s_body, c_code, c_body, node_status = asyncio.run(_with_client(tmp_path, scenario))
    forwarded = json.loads(c_body["body"])

    assert s_code == 200
    assert "model" in s_body
    assert c_code == 200
    assert forwarded["model"] == "gemma-4-e4b"
    assert "id_slot" not in forwarded
    assert node_status["lab_in_flight"] == 0


def _padded_to(body: dict[str, Any], size: int) -> bytes:
    """JSON for ``body`` with trailing whitespace, which JSON allows, up to ``size`` bytes."""
    raw = json.dumps(body).encode()
    return raw + b" " * (size - len(raw))


def test_a_switch_body_at_the_cap_is_read_and_one_byte_more_is_refused_with_413(
    tmp_path: Path,
) -> None:
    body = NODE_MOVES["/v1/node/switch"]

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        over = await client.post(
            "/v1/node/switch", data=_padded_to(body, NODE_MAX_BODY_BYTES + 1), headers=JSON_AUTH
        )
        over_body = await over.json()
        state_after_refusal = node.status()
        at_cap = await client.post(
            "/v1/node/switch", data=_padded_to(body, NODE_MAX_BODY_BYTES), headers=JSON_AUTH
        )
        await settle(node)
        return over.status, over_body, state_after_refusal, at_cap.status

    over, over_body, refused_state, at_cap = asyncio.run(_with_client(tmp_path, scenario))

    assert over == 413
    assert over_body["error"]["code"] == "body_too_large"
    validate_response_body(DOCUMENT, "/v1/node/switch", "post", "413", over_body)
    assert (refused_state["state"], refused_state["holder"]) == ("ready", None)
    assert at_cap == 202


@pytest.mark.parametrize("path", sorted(NODE_MOVES))
def test_a_node_move_streamed_past_the_cap_is_refused_with_413(tmp_path: Path, path: str) -> None:
    # A chunked upload declares no length, so the cap has to hold while the body is read.
    async def chunks() -> Any:
        yield json.dumps(NODE_MOVES[path]).encode()
        for _ in range(NODE_MAX_BODY_BYTES // 1024 + 1):
            yield b" " * 1024

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post(path, data=chunks(), headers=JSON_AUTH)
        return resp.status, await resp.json(), node.status()

    status, body, node_status = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 413
    validate_response_body(DOCUMENT, path, "post", "413", body)
    assert (node_status["state"], node_status["holder"]) == ("ready", None)


def test_a_chat_body_far_past_the_node_operation_cap_is_still_forwarded(tmp_path: Path) -> None:
    payload = {"messages": [{"role": "user", "content": "x" * (1024 * 1024)}]}

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post("/v1/chat/completions", json=payload, headers=AUTH)
        return resp.status, await resp.json()

    status, body = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 200
    assert json.loads(body["body"])["messages"] == payload["messages"]


@pytest.mark.parametrize("path", sorted(NODE_MOVES))
def test_a_holder_one_character_past_the_maximum_is_refused_and_changes_nothing(
    tmp_path: Path, path: str
) -> None:
    body = {**NODE_MOVES[path], "holder": "h" * (HOLDER_MAX + 1)}

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        resp = await client.post(path, json=body, headers=AUTH)
        return resp.status, await resp.json(), node.status()

    status, error, node_status = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 400
    assert error["error"]["code"] == "invalid_request"
    assert (node_status["state"], node_status["holder"]) == ("ready", None)


def test_a_holder_at_the_maximum_length_holds_the_node(tmp_path: Path) -> None:
    holder = "h" * HOLDER_MAX

    async def scenario(node: NodeService, client: TestClient[web.Request, web.Application]) -> Any:
        body = {**NODE_MOVES["/v1/node/switch"], "holder": holder}
        resp = await client.post("/v1/node/switch", json=body, headers=AUTH)
        await settle(node)
        return resp.status, node.status()

    status, node_status = asyncio.run(_with_client(tmp_path, scenario))

    assert status == 202
    assert node_status["holder"] == holder
