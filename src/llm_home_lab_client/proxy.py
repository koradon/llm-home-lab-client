"""The node's HTTP surface: liveness, node operations, and the engine passthrough.

Every operation except ``/health`` needs the shared bearer token. A node started without a
token serves every operation openly; startup allows that only on a loopback listen address or
with ``proxy.allow_unauthenticated``. Request bodies for node operations are checked against
the contract before they reach the node. Passthrough requests are forwarded to the active
engine on 127.0.0.1 with ``Host`` rewritten to ``127.0.0.1``.
"""

from __future__ import annotations

import hmac
import json
from typing import Any

import aiohttp
from aiohttp import web
from jsonschema import ValidationError

from llm_home_lab_client.contract import validate_request_body
from llm_home_lab_client.node import NodeError, NodeService, SlotLink, error_body

CHAT_PATH = "/v1/chat/completions"
COUNT_TOKENS_PATH = "/v1/chat/completions/count_tokens"
PASSTHROUGH_ROUTES: tuple[tuple[str, str], ...] = (
    ("POST", CHAT_PATH),
    ("POST", COUNT_TOKENS_PATH),
    ("GET", "/props"),
    ("GET", "/models"),
    ("GET", "/slots"),
    ("GET", "/status"),
    ("POST", "/tokenize"),
    ("POST", "/apply-template"),
)
UPSTREAM_HOST = "127.0.0.1"
MAX_BODY_BYTES = 64 * 1024 * 1024
HOP_BY_HOP = frozenset(
    {
        "authorization",
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

NODE_KEY = web.AppKey("node", NodeService)
TOKEN_KEY = web.AppKey("token", str)
DOCUMENT_KEY = web.AppKey("document", dict)
UPSTREAM_KEY = web.AppKey("upstream", aiohttp.ClientSession)


def create_app(node: NodeService, document: dict[str, Any], token: str | None) -> web.Application:
    """Build the aiohttp application. ``document`` is the loaded contract used for validation."""
    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app[NODE_KEY] = node
    app[TOKEN_KEY] = token or ""
    app[DOCUMENT_KEY] = document
    app.on_startup.append(_open_upstream)
    app.on_cleanup.append(_close_upstream)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/node/capabilities", capabilities)
    app.router.add_get("/v1/node/status", status)
    app.router.add_post("/v1/node/switch", switch)
    app.router.add_post("/v1/node/vacate", vacate)
    app.router.add_post("/v1/node/release", release)
    for method, path in PASSTHROUGH_ROUTES:
        app.router.add_route(method, path, passthrough)
    return app


async def _open_upstream(app: web.Application) -> None:
    # auto_decompress=False keeps engine bodies and their Content-Encoding header in agreement.
    app[UPSTREAM_KEY] = aiohttp.ClientSession(
        auto_decompress=False,
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
    )


async def _close_upstream(app: web.Application) -> None:
    await app[UPSTREAM_KEY].close()


def _node(request: web.Request) -> NodeService:
    return request.app[NODE_KEY]


def _denied(request: web.Request) -> web.Response | None:
    expected = request.app[TOKEN_KEY]
    # Open only because startup's check_auth already refused a tokenless non-loopback node.
    if not expected:
        return None
    scheme, _, presented = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer" and hmac.compare_digest(presented.encode(), expected.encode()):
        return None
    return web.json_response(
        error_body("invalid_bearer", "missing or invalid bearer token"), status=403
    )


def _node_error(exc: NodeError) -> web.Response:
    return web.json_response(error_body(exc.code, exc.message), status=exc.status)


async def _valid_body(request: web.Request, path: str) -> dict[str, Any] | web.Response:
    try:
        body: dict[str, Any] = await request.json()
    except ValueError:
        return web.json_response(error_body("invalid_json", "body is not JSON"), status=400)
    try:
        validate_request_body(request.app[DOCUMENT_KEY], path, "post", body)
    except ValidationError as exc:
        return web.json_response(error_body("invalid_request", exc.message), status=400)
    return body


async def health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


async def capabilities(request: web.Request) -> web.Response:
    if (denied := _denied(request)) is not None:
        return denied
    return web.json_response(_node(request).capabilities())


async def status(request: web.Request) -> web.Response:
    if (denied := _denied(request)) is not None:
        return denied
    return web.json_response(_node(request).status())


async def switch(request: web.Request) -> web.Response:
    if (denied := _denied(request)) is not None:
        return denied
    body = await _valid_body(request, "/v1/node/switch")
    if isinstance(body, web.Response):
        return body
    try:
        code, payload = _node(request).switch(
            engine=body["engine"],
            model=body["model"],
            holder=body["holder"],
            ttl_s=body.get("ttl_s"),
            drain_timeout_s=body.get("drain_timeout_s"),
            warmup_timeout_s=body.get("warmup_timeout_s"),
        )
    except NodeError as exc:
        return _node_error(exc)
    return web.json_response(payload, status=code)


async def vacate(request: web.Request) -> web.Response:
    if (denied := _denied(request)) is not None:
        return denied
    body = await _valid_body(request, "/v1/node/vacate")
    if isinstance(body, web.Response):
        return body
    try:
        code, payload = _node(request).vacate(
            holder=body["holder"],
            ttl_s=body.get("ttl_s"),
            drain_timeout_s=body.get("drain_timeout_s"),
        )
    except NodeError as exc:
        return _node_error(exc)
    return web.json_response(payload, status=code)


async def release(request: web.Request) -> web.Response:
    if (denied := _denied(request)) is not None:
        return denied
    body = await _valid_body(request, "/v1/node/release")
    if isinstance(body, web.Response):
        return body
    node = _node(request)
    try:
        code = node.release(holder=body["holder"], force=bool(body.get("force", False)))
    except NodeError as exc:
        return _node_error(exc)
    if code == 204:
        return web.Response(status=204)
    return web.json_response(node.status(), status=code)


async def passthrough(request: web.Request) -> web.StreamResponse:
    if (denied := _denied(request)) is not None:
        return denied
    node = _node(request)
    is_lab_chat = request.method == "POST" and request.path == CHAT_PATH
    is_count_tokens = request.method == "POST" and request.path == COUNT_TOKENS_PATH
    try:
        port = node.begin_request(is_lab_chat)
    except NodeError as exc:
        return _node_error(exc)
    generation = node.generation
    link: SlotLink | None = None
    try:
        payload = await request.read()
        if is_lab_chat:
            payload, link = await _pin_to_free_slot(node, payload)
        elif is_count_tokens:
            payload = _rewrite_model_alias(node, payload)
        if node.generation != generation:
            return web.json_response(
                error_body("engine_unavailable", "the engine changed while the request was read"),
                status=503,
            )
        return await _forward(request, port, payload)
    finally:
        node.end_request(is_lab_chat, link)


def _rewrite_model_alias(node: NodeService, payload: bytes) -> bytes:
    """Rewrite a model alias on a JSON request body to the active model's canonical ID."""
    try:
        body = json.loads(payload)
    except ValueError:
        return payload
    if not isinstance(body, dict):
        return payload
    requested_model = body.get("model")
    if isinstance(requested_model, str):
        canonical = node.resolve_active_model(requested_model)
        if canonical is not None:
            body["model"] = canonical
            return json.dumps(body).encode()
    return payload


async def _pin_to_free_slot(node: NodeService, payload: bytes) -> tuple[bytes, SlotLink | None]:
    """Set ``id_slot`` on a lab chat body to a free slot. Other fields are left as they were.

    The node owns ``id_slot``: a client-supplied value is removed, and when no free slot can be
    linked the body goes out without one. A body that is not a JSON object is forwarded unchanged.
    """
    try:
        body = json.loads(payload)
    except ValueError:
        return payload, None
    if not isinstance(body, dict):
        return payload, None
    body.pop("id_slot", None)
    requested_model = body.get("model")
    if isinstance(requested_model, str):
        canonical = node.resolve_active_model(requested_model)
        if canonical is not None:
            body["model"] = canonical
    link = await node.link_slot()
    if link is not None:
        body["id_slot"] = link.slot_id
    return json.dumps(body).encode(), link


async def _forward(request: web.Request, port: int, payload: bytes) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app[UPSTREAM_KEY]
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() != "content-encoding"
    }
    headers["Host"] = UPSTREAM_HOST
    url = f"http://{UPSTREAM_HOST}:{port}{request.raw_path}"
    try:
        upstream = await session.request(
            request.method, url, headers=headers, data=payload, allow_redirects=False
        )
    except aiohttp.ClientError as exc:
        return web.json_response(error_body("engine_unreachable", str(exc)), status=502)
    async with upstream:
        reply = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for key, value in upstream.headers.items():
            if key.lower() not in HOP_BY_HOP:
                reply.headers[key] = value
        await reply.prepare(request)
        async for chunk in upstream.content.iter_any():
            await reply.write(chunk)
        await reply.write_eof()
        return reply
