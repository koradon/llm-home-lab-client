"""The node's HTTP surface: liveness, node operations, and the engine passthrough.

Every operation except ``/health`` needs the shared bearer token. A node started without a
token serves every operation openly; startup allows that only on a loopback listen address or
with ``proxy.allow_unauthenticated``. Request bodies for node operations are read up to
``NODE_MAX_BODY_BYTES`` and checked against the contract before they reach the node.
Passthrough requests are forwarded to the active engine on 127.0.0.1 with ``Host`` rewritten to
``127.0.0.1``. A llama-server router loads whichever model a request names; only the node's own
switch may load one there, so a passthrough request that does not name the active model reaches
a router with ``autoload=false``.

Each forwarded request runs in a relay task that ends its engine request whenever it stops early:
when the caller hangs up, when the node cuts a lab chat during a drain, or when the engine sends
nothing for ``idle_read_timeout_s`` after its reply has started.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from dataclasses import dataclass
from typing import Any

import aiohttp
from aiohttp import web
from jsonschema import ValidationError

from llm_home_lab_client.config import DEFAULT_IDLE_READ_TIMEOUT_S
from llm_home_lab_client.contract import validate_request_body
from llm_home_lab_client.node import NodeError, NodeService, SlotLink, error_body

LOG = logging.getLogger(__name__)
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
# A switch, vacate or release body is a few hundred bytes; the cap leaves room for long names
# without letting one call make the node read and parse megabytes.
NODE_MAX_BODY_BYTES = 16 * 1024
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
IDLE_READ_KEY = web.AppKey("idle_read_timeout_s", float)


def create_app(
    node: NodeService,
    document: dict[str, Any],
    token: str | None,
    *,
    idle_read_timeout_s: float = DEFAULT_IDLE_READ_TIMEOUT_S,
) -> web.Application:
    """Build the aiohttp application. ``document`` is the loaded contract used for validation."""
    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app[NODE_KEY] = node
    app[TOKEN_KEY] = token or ""
    app[DOCUMENT_KEY] = document
    app[IDLE_READ_KEY] = idle_read_timeout_s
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


def create_runner(app: web.Application) -> web.AppRunner:
    """Wrap ``app`` in the runner the node service listens through.

    ``handler_cancellation`` makes a caller that hangs up cancel its handler, and so its relay,
    which closes the engine request. Without it the engine keeps the slot until the first token.
    """
    return web.AppRunner(app, handler_cancellation=True)


async def _open_upstream(app: web.Application) -> None:
    # auto_decompress=False keeps engine bodies and their Content-Encoding header in agreement.
    # No read timeout here: the wait for the first bytes covers prompt evaluation, which can run
    # for minutes. _copy_body bounds the silence after them instead.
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
        body: dict[str, Any] = await request.clone(client_max_size=NODE_MAX_BODY_BYTES).json()
    except web.HTTPRequestEntityTooLarge:
        return web.json_response(
            error_body(
                "body_too_large", f"a node operation body is at most {NODE_MAX_BODY_BYTES} bytes"
            ),
            status=413,
        )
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


@dataclass(eq=False)
class _Relay:
    """What one relay has done so far, read by its handler after the relay task ends."""

    link: SlotLink | None = None
    reply: web.StreamResponse | None = None


async def passthrough(request: web.Request) -> web.StreamResponse:
    if (denied := _denied(request)) is not None:
        return denied
    node = _node(request)
    is_lab_chat = _is_post_to(request, CHAT_PATH)
    try:
        port = node.begin_request(is_lab_chat)
    except NodeError as exc:
        return _node_error(exc)
    relay = _Relay()
    # begin_request, create_task and hold_relay run with no await between them, so every lab
    # chat the node counts is one it can cut.
    task = asyncio.create_task(_relay(request, node, port, node.generation, relay))
    if is_lab_chat:
        node.hold_relay(task)
    try:
        return await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
        return _cut_reply(request, relay)
    finally:
        node.end_request(is_lab_chat, relay.link)


async def _relay(
    request: web.Request, node: NodeService, port: int, generation: int, relay: _Relay
) -> web.StreamResponse:
    payload = await request.read()
    if _is_post_to(request, CHAT_PATH):
        payload, relay.link = await _pin_to_free_slot(node, payload)
    elif _is_post_to(request, COUNT_TOKENS_PATH):
        payload = _rewrite_model_alias(node, payload)
    if node.generation != generation:
        return web.json_response(
            error_body("engine_unavailable", "the engine changed while the request was read"),
            status=503,
        )
    return await _forward(request, port, _engine_path(request, node, payload), payload, relay)


def _is_post_to(request: web.Request, path: str) -> bool:
    return request.method == "POST" and request.path == path


def _cut_reply(request: web.Request, relay: _Relay) -> web.StreamResponse:
    """Answer a lab chat the node cut: 503 before the reply started, else end the reply early."""
    if relay.reply is None or not relay.reply.prepared:
        return web.json_response(
            error_body("engine_unavailable", "the node stopped this request to change its engine"),
            status=503,
        )
    _drop_caller(request)
    return relay.reply


def _drop_caller(request: web.Request) -> None:
    """Close the caller's connection mid-reply, so it reads the reply as incomplete.

    aiohttp's own end of the reply then fails on the closed transport and counts it as a
    premature disconnect, rather than sending the final chunk of a complete-looking reply.
    """
    if request.transport is not None:
        request.transport.close()


def _engine_path(request: web.Request, node: NodeService, payload: bytes) -> str:
    """Return the path and query the engine gets: the caller's, but never a router model load.

    A llama-server router serves the model a GET names in its ``model`` query parameter, or a
    POST in its body's ``model`` field, and loads that model first unless the query says
    ``autoload=false``. A request that does not name the active model therefore goes out with
    ``autoload=false`` in place of any value the caller set. Other engines get the path as sent.
    """
    if not node.routes_by_model():
        return request.raw_path
    requested = request.query.get("model") if request.method == "GET" else _body_model(payload)
    if requested is not None and node.is_active_model(requested):
        return request.raw_path
    return str(request.rel_url.update_query(autoload="false"))


def _body_model(payload: bytes) -> str | None:
    try:
        body = json.loads(payload)
    except ValueError:
        return None
    model = body.get("model") if isinstance(body, dict) else None
    return model if isinstance(model, str) else None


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


async def _forward(
    request: web.Request, port: int, path: str, payload: bytes, relay: _Relay
) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app[UPSTREAM_KEY]
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() != "content-encoding"
    }
    headers["Host"] = UPSTREAM_HOST
    url = f"http://{UPSTREAM_HOST}:{port}{path}"
    try:
        upstream = await session.request(
            request.method, url, headers=headers, data=payload, allow_redirects=False
        )
    except aiohttp.ClientError as exc:
        return web.json_response(error_body("engine_unreachable", str(exc)), status=502)
    async with upstream:
        try:
            reply = web.StreamResponse(status=upstream.status, reason=upstream.reason)
            for key, value in upstream.headers.items():
                if key.lower() not in HOP_BY_HOP:
                    reply.headers[key] = value
            relay.reply = reply
            await reply.prepare(request)
            idle_s = request.app[IDLE_READ_KEY]
            finished = await _copy_body(upstream, reply, idle_s)
        except BaseException:
            # Close the engine connection now rather than leave it to the pool's handling of an
            # unread body: the closed connection is what stops the engine's work on it.
            upstream.close()
            raise
        if not finished:
            LOG.warning("engine sent nothing for %gs mid-reply on %s; ending it", idle_s, url)
            upstream.close()
            _drop_caller(request)
            return reply
        await reply.write_eof()
        return reply


async def _copy_body(
    upstream: aiohttp.ClientResponse, reply: web.StreamResponse, idle_s: float
) -> bool:
    """Copy the engine's body to the caller. Return False when the engine went silent.

    The first bytes may take as long as prompt evaluation does, so only the gaps after them are
    bounded by ``idle_s``.
    """
    chunk = await upstream.content.readany()
    while chunk:
        await reply.write(chunk)
        try:
            async with asyncio.timeout(idle_s):
                chunk = await upstream.content.readany()
        except TimeoutError:
            return False
    return True
