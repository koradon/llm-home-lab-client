"""Lab chats are linked to the engine slot they are pinned to; foreign_in_flight counts the rest."""

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_home_lab_client import node as node_module
from llm_home_lab_client.contract import load_contract
from llm_home_lab_client.node import NodeService, SlotLink
from llm_home_lab_client.process import fetch_json
from llm_home_lab_client.proxy import create_app
from tests.support import SECOND_MODEL, make_config, running_node, settle

DOCUMENT = load_contract()
TOKEN = "slot-link-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CHAT = {"messages": [{"role": "user", "content": "hello"}]}


async def _set_foreign(port: int, slots: list[int]) -> None:
    async with aiohttp.ClientSession() as session:
        url = f"http://127.0.0.1:{port}/control/processing"
        async with session.post(url, json={"slots": slots}) as resp:
            assert resp.status == 200


def _engine_port(node: NodeService) -> int:
    return node._config.engines["llama-cpp"].port


async def _start_chat(
    client: TestClient[web.Request, web.Application], body: dict[str, Any]
) -> asyncio.Future[Any]:
    return asyncio.ensure_future(client.post("/v1/chat/completions", json=body, headers=AUTH))


def test_non_streamed_lab_chat_holds_its_slot_and_is_not_foreign(tmp_path: Path) -> None:
    config = make_config(tmp_path, llama_extra=("--chat-work", "1.5"))

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                chat = await _start_chat(client, CHAT)
                await asyncio.sleep(0.4)
                await node.sample_telemetry()
                status = node.status()
                resp = await chat
                echoed: dict[str, Any] = await resp.json()
        return status, echoed

    status, echoed = asyncio.run(scenario())

    assert status["lab_in_flight"] == 1
    assert status["foreign_in_flight"] == 0
    assert status["external_load"] is False
    assert echoed["slot"] == 0


def test_relay_after_the_slot_is_free_does_not_hide_a_new_foreign_slot(tmp_path: Path) -> None:
    config = make_config(tmp_path, llama_extra=("--chat-work", "1.0", "--chat-body-delay", "3.0"))

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                chat = await _start_chat(client, CHAT)
                await asyncio.sleep(0.4)
                await node.sample_telemetry()
                await asyncio.sleep(1.2)
                await node.sample_telemetry()
                await _set_foreign(_engine_port(node), [0])
                await node.sample_telemetry()
                status = node.status()
                await _set_foreign(_engine_port(node), [])
                resp = await chat
                await resp.read()
        return status

    status = asyncio.run(scenario())

    assert status["lab_in_flight"] == 1
    assert status["foreign_in_flight"] == 1
    assert status["external_load"] is True


def test_queued_lab_request_holds_no_slot_and_does_not_reduce_the_count(tmp_path: Path) -> None:
    config = make_config(tmp_path, llama_extra=("--chat-queue", "1.5", "--chat-work", "0.5"))

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                chat = await _start_chat(client, CHAT)
                await asyncio.sleep(0.3)
                await _set_foreign(_engine_port(node), [1])
                await node.sample_telemetry()
                status = node.status()
                await _set_foreign(_engine_port(node), [])
                resp = await chat
                await resp.read()
        return status

    status = asyncio.run(scenario())

    assert status["lab_in_flight"] == 1
    assert status["foreign_in_flight"] == 1
    assert status["external_load"] is True


def test_lab_chat_body_carries_id_slot_and_other_fields_are_unchanged(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    body = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2, "max_tokens": 16}

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                resp = await client.post("/v1/chat/completions", json=body, headers=AUTH)
                echoed: dict[str, Any] = await resp.json()
        return echoed

    echoed = asyncio.run(scenario())
    forwarded = json.loads(echoed["body"])

    assert forwarded == {**body, "id_slot": 0}
    assert echoed["slot"] == 0


def test_non_chat_passthrough_body_gets_no_id_slot(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                resp = await client.post("/tokenize", json={"content": "hi"}, headers=AUTH)
                echoed: dict[str, Any] = await resp.json()
        return echoed

    echoed = asyncio.run(scenario())

    assert json.loads(echoed["body"]) == {"content": "hi"}


def test_a_lab_chat_does_not_wait_a_second_for_a_late_slot_list(tmp_path: Path) -> None:
    # The engine answers the list after 1 s with every slot free, so a chat that waited for it
    # would be pinned.
    config = make_config(tmp_path, llama_extra=("--slots-delay", "1.0"))

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                resp = await client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
                echoed: dict[str, Any] = await resp.json()
            return echoed, node.status()

    echoed, status = asyncio.run(scenario())

    assert json.loads(echoed["body"]) == CHAT
    assert status["lab_in_flight"] == 0


def test_foreign_request_on_the_pinned_slot_is_counted_while_the_lab_relay_is_open(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, llama_extra=("--chat-work", "1.0", "--chat-body-delay", "3.0"))

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                chat = await _start_chat(client, CHAT)
                await asyncio.sleep(0.4)
                await node.sample_telemetry()
                await asyncio.sleep(1.2)

                await _set_foreign(_engine_port(node), [0])
                await node.sample_telemetry()
                status = node.status()
                await _set_foreign(_engine_port(node), [])
                resp = await chat
                await resp.read()
        return status

    status = asyncio.run(scenario())

    assert status["lab_in_flight"] == 1
    assert status["foreign_in_flight"] == 1
    assert status["external_load"] is True


def test_task_appearing_after_an_idle_sample_is_counted_while_the_relay_is_open(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, llama_extra=("--chat-work", "0.0", "--chat-body-delay", "3.0"))

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                chat = await _start_chat(client, CHAT)
                await asyncio.sleep(0.4)
                await node.sample_telemetry()

                await _set_foreign(_engine_port(node), [0])
                await node.sample_telemetry()
                status = node.status()
                await _set_foreign(_engine_port(node), [])
                resp = await chat
                await resp.read()
        return status

    status = asyncio.run(scenario())

    assert status["lab_in_flight"] == 1
    assert status["foreign_in_flight"] == 1
    assert status["external_load"] is True


def test_link_created_while_a_sample_is_fetching_survives_that_sample(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[SlotLink | None, dict[str, Any]]:
        async with running_node(config) as node:
            real_fetch = fetch_json
            pending = [True]
            linked: list[SlotLink | None] = []

            async def fetch_and_link(
                session: aiohttp.ClientSession, url: str, **options: float
            ) -> Any:
                result = await real_fetch(session, url, **options)
                if pending:
                    pending.clear()
                    linked.append(await node.link_slot())
                return result

            with patch.object(node_module, "fetch_json", fetch_and_link):
                await node.sample_telemetry()

            await _set_foreign(_engine_port(node), [0])
            await node.sample_telemetry()
            status = node.status()
            await _set_foreign(_engine_port(node), [])
        return linked[0], status

    link, status = asyncio.run(scenario())

    assert link is not None
    assert link.slot_id == 0
    assert status["foreign_in_flight"] == 0
    assert status["external_load"] is False


def test_link_created_during_a_fetch_that_shows_its_slot_busy_is_not_foreign(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[SlotLink | None, dict[str, Any]]:
        async with running_node(config) as node:
            real_fetch = fetch_json
            pending = [True]
            linked: list[SlotLink | None] = []

            async def fetch_and_link(
                session: aiohttp.ClientSession, url: str, **options: float
            ) -> Any:
                result = await real_fetch(session, url, **options)
                if pending:
                    pending.clear()
                    await _set_foreign(_engine_port(node), [])
                    linked.append(await node.link_slot())
                return result

            await _set_foreign(_engine_port(node), [0])
            with patch.object(node_module, "fetch_json", fetch_and_link):
                await node.sample_telemetry()
            status = node.status()
            await _set_foreign(_engine_port(node), [])
        return linked[0], status

    link, status = asyncio.run(scenario())

    assert link is not None
    assert link.slot_id == 0
    assert status["foreign_in_flight"] == 0
    assert status["external_load"] is False


def test_a_lab_link_that_ends_during_the_slots_fetch_still_covers_its_slot(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[SlotLink | None, dict[str, Any]]:
        async with running_node(config) as node:
            link = await node.link_slot()
            await _set_foreign(_engine_port(node), [0])
            await node.sample_telemetry()
            real_fetch = fetch_json
            ended = [True]

            async def fetch_then_end(
                session: aiohttp.ClientSession, url: str, **options: float
            ) -> Any:
                result = await real_fetch(session, url, **options)
                if ended:
                    ended.clear()
                    node.end_request(occupies_slot=False, link=link)
                return result

            with patch.object(node_module, "fetch_json", fetch_then_end):
                await node.sample_telemetry()
            status = node.status()
            await _set_foreign(_engine_port(node), [])
        return link, status

    link, status = asyncio.run(scenario())

    assert link is not None
    assert link.task_id is not None
    assert status["foreign_in_flight"] == 0
    assert status["external_load"] is False


def test_a_link_chosen_while_the_engine_is_switched_away_is_not_left_behind(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[SlotLink | None, bool]:
        async with running_node(config) as node:
            real_fetch = fetch_json
            pending = [True]

            async def fetch_then_switch(
                session: aiohttp.ClientSession, url: str, **options: float
            ) -> Any:
                result = await real_fetch(session, url, **options)
                if pending:
                    pending.clear()
                    node.switch(
                        engine="llama-cpp",
                        model=SECOND_MODEL,
                        holder="gateway",
                        ttl_s=None,
                        drain_timeout_s=None,
                        warmup_timeout_s=None,
                    )
                    await settle(node)
                return result

            with patch.object(node_module, "fetch_json", fetch_then_switch):
                link = await node.link_slot()
            return link, node.state == "ready"

    link, ready = asyncio.run(scenario())

    assert link is None
    assert ready is True


def test_sample_fetch_that_outlives_an_engine_stop_writes_no_engine_values(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            await _set_foreign(_engine_port(node), [0])
            real_fetch = fetch_json
            stopped = [False]

            async def fetch_then_stop(
                session: aiohttp.ClientSession, url: str, **options: float
            ) -> Any:
                result = await real_fetch(session, url, **options)
                if not stopped[0]:
                    stopped[0] = True
                    await node.shutdown()
                return result

            with patch.object(node_module, "fetch_json", fetch_then_stop):
                await node.sample_telemetry()
            return node.status()

    status = asyncio.run(scenario())

    assert status["active_engine"] is None
    assert status["foreign_in_flight"] == 0
    assert status["external_load"] is False


def test_client_supplied_id_slot_is_dropped_when_no_slot_is_free(tmp_path: Path) -> None:
    config = make_config(tmp_path, llama_extra=("--busy", "8"))
    body = {**CHAT, "id_slot": 2}

    async def scenario() -> dict[str, Any]:
        async with running_node(config) as node:
            app = create_app(node, DOCUMENT, TOKEN)
            async with TestClient(TestServer(app)) as client:
                resp = await client.post("/v1/chat/completions", json=body, headers=AUTH)
                echoed: dict[str, Any] = await resp.json()
        return echoed

    echoed = asyncio.run(scenario())

    assert json.loads(echoed["body"]) == CHAT
