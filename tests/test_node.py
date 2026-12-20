import asyncio
import logging
import os
import signal
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from llm_home_lab_client.catalog import Model
from llm_home_lab_client.contract import load_contract, validate_response_body
from llm_home_lab_client.node import NodeError, NodeService
from llm_home_lab_client.process import Backoff, ManagedProcess, ProcessError
from tests.support import (
    DEFAULT_MODEL,
    MISSING_MODEL,
    SECOND_MODEL,
    SLOW_MODEL,
    FakeClock,
    make_config,
    running_node,
    settle,
)

DOCUMENT = load_contract()
HOLDER = "lab-gateway"
SLOW_EXTRA = ("--slow-model", SLOW_MODEL)


def _expires(clock: FakeClock, ttl_s: int) -> str:
    return (clock.now + timedelta(seconds=ttl_s)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _switch(
    node: NodeService,
    model: str,
    *,
    holder: str = HOLDER,
    engine: str = "llama-cpp",
    drain_timeout_s: int | None = None,
    warmup_timeout_s: int | None = None,
) -> tuple[int, dict[str, Any]]:
    return node.switch(
        engine=engine,
        model=model,
        holder=holder,
        ttl_s=None,
        drain_timeout_s=drain_timeout_s,
        warmup_timeout_s=warmup_timeout_s,
    )


async def _wait_for(predicate: Callable[[], bool], timeout_s: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition was not reached in time")
        await asyncio.sleep(0.02)


def test_boot_lands_on_the_default_model_with_the_preset_slot_count(tmp_path: Path) -> None:
    async def scenario() -> dict[str, Any]:
        async with running_node(make_config(tmp_path)) as node:
            await node.sample_telemetry()
            return node.status()

    status = asyncio.run(scenario())

    assert status["state"] == "ready"
    assert status["active_engine"] == "llama-cpp"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["engine_total_slots"] == 8
    assert status["holder"] is None


def test_status_and_capabilities_validate_against_the_contract(tmp_path: Path) -> None:
    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            await node.sample_telemetry()
            return node.status(), node.capabilities()

    status, capabilities = asyncio.run(scenario())

    validate_response_body(DOCUMENT, "/v1/node/status", "get", "200", status)
    validate_response_body(DOCUMENT, "/v1/node/capabilities", "get", "200", capabilities)


def test_switch_moves_to_the_requested_model_and_holds_it(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any], dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            code, accepted = _switch(node, SECOND_MODEL)
            await settle(node)
            return code, accepted, node.status(), clock

    code, accepted, status, clock = asyncio.run(scenario())

    assert code == 202
    validate_response_body(DOCUMENT, "/v1/node/switch", "post", "202", accepted)
    assert status["active_model"] == SECOND_MODEL
    assert status["state"] == "ready"
    assert status["holder"] == HOLDER
    assert status["holder_expires_at"] == _expires(clock, 180)


def test_same_holder_on_the_same_model_renews_the_ttl_with_200(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            clock.advance(60)
            code, renewed = _switch(node, SECOND_MODEL)
            return code, renewed, clock

    code, renewed, clock = asyncio.run(scenario())

    assert code == 200
    assert renewed["holder_expires_at"] == _expires(clock, 180)


def test_another_holder_is_refused_with_409(tmp_path: Path) -> None:
    async def scenario() -> int:
        async with running_node(make_config(tmp_path)) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            with pytest.raises(NodeError) as raised:
                _switch(node, SECOND_MODEL, holder="someone-else")
            return raised.value.status

    assert asyncio.run(scenario()) == 409


def test_unknown_engine_unknown_model_and_missing_weights_are_refused(tmp_path: Path) -> None:
    async def scenario() -> list[int]:
        statuses: list[int] = []
        cases = [
            (SECOND_MODEL, "nope"),
            ("no-such-model", "llama-cpp"),
            (MISSING_MODEL, "llama-cpp"),
        ]
        async with running_node(make_config(tmp_path)) as node:
            for model, engine in cases:
                with pytest.raises(NodeError) as raised:
                    _switch(node, model, engine=engine)
                statuses.append(raised.value.status)
        return statuses

    assert asyncio.run(scenario()) == [404, 404, 412]


def test_ttl_expiry_returns_the_node_to_the_default_without_a_release(tmp_path: Path) -> None:
    async def scenario() -> dict[str, Any]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            clock.advance(181)
            node.status()
            await settle(node)
            return node.status()

    status = asyncio.run(scenario())

    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None
    assert status["holder_expires_at"] is None


def test_release_by_another_holder_is_refused_unless_forced(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            with pytest.raises(NodeError) as raised:
                node.release(holder="someone-else", force=False)
            assert raised.value.status == 403
            code = node.release(holder="someone-else", force=True)
            await settle(node)
            return code, node.status()

    code, status = asyncio.run(scenario())

    assert code == 202
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None


def test_releasing_the_default_model_is_immediate(tmp_path: Path) -> None:
    async def scenario() -> tuple[int, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            _switch(node, DEFAULT_MODEL)
            await settle(node)
            code = node.release(holder=HOLDER, force=False)
            return code, node.status()

    code, status = asyncio.run(scenario())

    assert code == 204
    assert status["holder"] is None


def test_release_without_a_holder_is_204(tmp_path: Path) -> None:
    async def scenario() -> int:
        async with running_node(make_config(tmp_path)) as node:
            return node.release(holder="anyone", force=False)

    assert asyncio.run(scenario()) == 204


def test_drain_timeout_keeps_the_current_model_serving(tmp_path: Path) -> None:
    async def scenario() -> dict[str, Any]:
        async with running_node(make_config(tmp_path)) as node:
            node.begin_request(True)
            _switch(node, SECOND_MODEL, drain_timeout_s=1)
            await settle(node)
            node.end_request(True)
            return node.status()

    status = asyncio.run(scenario())

    assert status["active_model"] == DEFAULT_MODEL
    assert status["state"] == "ready"
    assert status["holder"] is None


def test_failed_warmup_reverts_to_the_default_model(tmp_path: Path) -> None:
    async def scenario() -> dict[str, Any]:
        async with running_node(make_config(tmp_path, llama_extra=SLOW_EXTRA)) as node:
            _switch(node, SLOW_MODEL, warmup_timeout_s=1)
            await settle(node)
            return node.status()

    status = asyncio.run(scenario())

    assert status["state"] == "ready"
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None


def test_engine_crash_is_marked_and_the_default_restarts_after_backoff(tmp_path: Path) -> None:
    marker = tmp_path / "crash-once"
    extra = ("--crash-once-file", str(marker), "--exit-after", "0.6")

    async def scenario() -> tuple[str, str, str]:
        config = make_config(tmp_path, llama_extra=extra)
        async with running_node(config, backoff=Backoff(base_s=0.5, cap_s=0.5)) as node:
            booted = node.state
            await _wait_for(lambda: node.state == "error")
            crashed = node.state
            await _wait_for(lambda: node.state == "ready")
            status = node.status()
            return booted, crashed, status["active_model"]

    booted, crashed, active_model = asyncio.run(scenario())

    assert booted == "ready"
    assert crashed == "error"
    assert active_model == DEFAULT_MODEL


def test_non_slot_requests_are_not_counted_as_lab_load(tmp_path: Path) -> None:
    async def scenario() -> dict[str, Any]:
        config = make_config(tmp_path, llama_extra=("--busy", "3"))
        async with running_node(config) as node:
            node.begin_request(False)
            await node.sample_telemetry()
            during = node.status()
            node.end_request(False)
            return during

    during = asyncio.run(scenario())

    assert during["lab_in_flight"] == 0
    assert during["foreign_in_flight"] == 3


@pytest.mark.parametrize(
    "command",
    [
        ("/no/such/llama-server", "--port", "{port}"),
        ("sh", "-c", "echo {no_such_placeholder}"),
        ("sh", "-c", "echo {model[x]}"),
    ],
)
def test_an_engine_that_cannot_start_ends_in_error_not_switching(
    tmp_path: Path, command: tuple[str, ...]
) -> None:
    config = make_config(tmp_path)
    engine = replace(config.engines["llama-cpp"], command=command)
    broken = replace(config, engines={**config.engines, "llama-cpp": engine})

    async def scenario() -> tuple[str, int]:
        async with running_node(broken) as node:
            with pytest.raises(NodeError) as raised:
                node.begin_request(True)
            return node.state, raised.value.status

    state, status = asyncio.run(scenario())

    assert state == "error"
    assert status == 503


def test_a_cold_load_longer_than_the_ttl_is_not_reverted(tmp_path: Path) -> None:
    clock = FakeClock()
    config = make_config(tmp_path, llama_extra=("--ready-after", "1.0"))

    async def scenario() -> dict[str, Any]:
        async with running_node(config, clock=clock) as node:
            node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=1,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            await asyncio.sleep(0.2)
            clock.advance(5)
            node.status()
            await settle(node)
            return node.status()

    status = asyncio.run(scenario())

    assert status["active_model"] == SECOND_MODEL
    assert status["state"] == "ready"
    assert status["holder"] == HOLDER
    assert status["holder_expires_at"] == _expires(clock, 1)


def _release_trigger(node: NodeService, clock: FakeClock) -> None:
    node.release(holder=HOLDER, force=False)


def _expiry_trigger(node: NodeService, clock: FakeClock) -> None:
    clock.advance(181)
    node.status()


def _switch_back_trigger(node: NodeService, clock: FakeClock) -> None:
    _switch(node, DEFAULT_MODEL)


@pytest.mark.parametrize("trigger", [_release_trigger, _expiry_trigger, _switch_back_trigger])
def test_a_failed_drain_never_leaves_a_non_default_model_ready(
    tmp_path: Path, trigger: Callable[[NodeService, FakeClock], None]
) -> None:
    config = make_config(tmp_path)
    config = replace(config, policy=replace(config.policy, drain_timeout_s=1))

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        clock = FakeClock()
        async with running_node(config, clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            node.begin_request(True)
            trigger(node, clock)
            await asyncio.sleep(1.5)
            stuck = node.status()
            node.end_request(True)
            await settle(node)
            return stuck, node.status()

    stuck, status = asyncio.run(scenario())

    assert stuck["ready"] is False
    assert stuck["active_model"] == SECOND_MODEL
    assert stuck["holder"] == HOLDER
    assert status["active_model"] == DEFAULT_MODEL
    assert status["state"] == "ready"
    assert status["holder"] is None


def test_a_failed_switch_away_keeps_the_holder_until_the_default_serves(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config = replace(config, policy=replace(config.policy, drain_timeout_s=1))

    async def scenario() -> tuple[dict[str, Any], int, dict[str, Any]]:
        clock = FakeClock()
        async with running_node(config, clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            node.begin_request(True)
            _switch(node, DEFAULT_MODEL)
            await asyncio.sleep(1.5)
            stuck = node.status()
            with pytest.raises(NodeError) as raised:
                _switch(node, SECOND_MODEL, holder="someone-else")
            refused = raised.value.status
            node.end_request(True)
            await settle(node)
            return stuck, refused, node.status()

    stuck, refused, status = asyncio.run(scenario())

    assert stuck["ready"] is False
    assert stuck["active_model"] == SECOND_MODEL
    assert stuck["holder"] == HOLDER
    assert refused == 409
    assert status["active_model"] == DEFAULT_MODEL
    assert status["holder"] is None


def test_a_revert_with_no_default_in_the_catalog_stops_the_child_and_clears_the_holder(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    config = replace(config, policy=replace(config.policy, drain_timeout_s=1))

    async def scenario() -> tuple[dict[str, Any], int]:
        async with running_node(config) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            text = config.paths.models_ini.read_text(encoding="utf-8")
            config.paths.models_ini.write_text(
                text.replace(f"[{DEFAULT_MODEL}]", "[retired]"), encoding="utf-8"
            )
            await node.refresh_catalog(announce_change=False)
            node.begin_request(True)
            _switch(node, SLOW_MODEL)
            await settle(node)
            status = node.status()
            node.end_request(True)
            with pytest.raises(NodeError) as raised:
                node.begin_request(True)
            return status, raised.value.status

    status, refused = asyncio.run(scenario())

    assert status["state"] == "error"
    assert status["active_engine"] is None
    assert status["active_model"] is None
    assert status["holder"] is None
    assert refused == 503


def test_catalog_change_announces_the_new_revision(tmp_path: Path) -> None:
    changes: list[str] = []

    async def record(revision: str) -> None:
        changes.append(revision)

    async def scenario() -> tuple[str, str]:
        config = make_config(tmp_path)
        async with running_node(config, on_change=record) as node:
            initial = node.catalog_revision
            gemma = config.paths.gguf_cache / "gemma.gguf"
            with config.paths.models_ini.open("a", encoding="utf-8") as handle:
                handle.write(f"\n[extra-model]\nmodel = {gemma}\nnp = 1\n")
            await node.refresh_catalog(announce_change=True)
            await settle(node)
            return initial, node.catalog_revision

    initial, final = asyncio.run(scenario())

    assert final != initial
    assert changes == [final]


def test_switch_is_refused_with_409_until_the_default_has_booted(tmp_path: Path) -> None:
    async def scenario() -> int:
        async with running_node(make_config(tmp_path), boot=False) as node:
            with pytest.raises(NodeError) as raised:
                _switch(node, SECOND_MODEL)
            return raised.value.status

    assert asyncio.run(scenario()) == 409


def test_passthrough_is_refused_with_503_when_no_engine_serves(tmp_path: Path) -> None:
    async def scenario() -> int:
        async with running_node(make_config(tmp_path), boot=False) as node:
            with pytest.raises(NodeError) as raised:
                node.begin_request(True)
            return raised.value.status

    assert asyncio.run(scenario()) == 503


def test_a_second_switch_while_a_transition_is_pending_is_refused_and_keeps_the_holder(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[int, int, str, str | None]:
        async with running_node(config) as node:
            accepted, _ = node.switch(
                engine="llama-cpp",
                model=SECOND_MODEL,
                holder=HOLDER,
                ttl_s=None,
                drain_timeout_s=None,
                warmup_timeout_s=None,
            )
            with pytest.raises(NodeError) as raised:
                node.switch(
                    engine="llama-cpp",
                    model=SECOND_MODEL,
                    holder=HOLDER,
                    ttl_s=None,
                    drain_timeout_s=None,
                    warmup_timeout_s=None,
                )
            return accepted, raised.value.status, raised.value.code, node.status()["holder"]

    accepted, status, code, holder = asyncio.run(scenario())

    assert accepted == 202
    assert status == 409
    assert code == "transition_in_progress"
    assert holder == HOLDER


def test_crash_cleanup_blocks_concurrent_switch_and_keeps_single_owner(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    extra = ("--grandchild-pid-file", str(pid_file), "--grandchild-serves")
    config = make_config(tmp_path, llama_extra=extra)

    async def scenario() -> tuple[list[str], int, str, int]:
        owners: list[str] = []
        cleanup_started = asyncio.Event()
        allow_cleanup = asyncio.Event()
        async with running_node(config, backoff=Backoff(base_s=0.1, cap_s=0.1)) as node:
            child = node._child
            assert child is not None and child._proc is not None
            leader_pid = child._proc.pid
            grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
            real_cleanup = child.cleanup_group
            real_stop = child.stop

            async def tracked_cleanup() -> None:
                owners.append("cleanup")
                cleanup_started.set()
                await allow_cleanup.wait()
                await real_cleanup()

            async def tracked_stop() -> None:
                owners.append("stop")
                await real_stop()

            child.cleanup_group = tracked_cleanup  # type: ignore[method-assign]
            child.stop = tracked_stop  # type: ignore[method-assign]

            os.kill(leader_pid, signal.SIGKILL)
            await asyncio.wait_for(cleanup_started.wait(), timeout=5.0)
            with pytest.raises(NodeError) as raised:
                _switch(node, SECOND_MODEL)
            allow_cleanup.set()
            await _wait_for(lambda: node._child is not None and node._child is not child)
            await _wait_for(lambda: node.state == "ready")
            return owners, raised.value.status, raised.value.code, grandchild_pid

    owners, refused_status, refused_code, grandchild_pid = asyncio.run(scenario())

    assert owners == ["cleanup"]
    assert refused_status == 409
    assert refused_code == "transition_in_progress"
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild_pid, 0)


def test_switch_stop_does_not_trigger_watcher_cleanup_group(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> list[str]:
        owners: list[str] = []
        async with running_node(config) as node:
            child = node._child
            assert child is not None
            watchers = list(node._watchers)
            real_cleanup = child.cleanup_group
            real_stop = child.stop

            async def tracked_cleanup() -> None:
                owners.append("cleanup")
                await real_cleanup()

            async def tracked_stop() -> None:
                owners.append("stop")
                await real_stop()

            child.cleanup_group = tracked_cleanup  # type: ignore[method-assign]
            child.stop = tracked_stop  # type: ignore[method-assign]

            _switch(node, SECOND_MODEL)
            await settle(node)
            await asyncio.gather(*watchers, return_exceptions=True)
            return owners

    owners = asyncio.run(scenario())

    assert owners == ["stop"]


def test_engine_crash_clears_slot_links(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[int, list[object], int]:
        async with running_node(config, backoff=Backoff(base_s=0.5, cap_s=0.5)) as node:
            first = await node.link_slot()
            assert first is not None
            child = node._child
            assert child is not None and child._proc is not None

            os.kill(child._proc.pid, signal.SIGKILL)
            await _wait_for(lambda: node.state == "error")
            links_while_errored: list[object] = list(node._links)
            await _wait_for(lambda: node.state == "ready")
            after = await node.link_slot()
            assert after is not None
            return first.slot_id, links_while_errored, after.slot_id

    first_slot, links_while_errored, after_slot = asyncio.run(scenario())

    assert first_slot == 0
    assert links_while_errored == []
    assert after_slot == 0


def test_switch_from_error_during_backoff_cancels_default_restart_and_keeps_holder(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[int, list[str], dict[str, Any]]:
        accepted: list[int] = []
        activated: list[str] = []
        switched = asyncio.Event()
        target_node: list[NodeService] = []

        def trigger_switch() -> None:
            code, _ = _switch(target_node[0], SECOND_MODEL)
            accepted.append(code)
            switched.set()

        class RacingBackoff(Backoff):
            def next_delay(self) -> float:
                asyncio.get_running_loop().call_soon(trigger_switch)
                return 0.0

        async with running_node(config, backoff=RacingBackoff()) as node:
            target_node.append(node)
            child = node._child
            assert child is not None and child._proc is not None
            watchers = list(node._watchers)
            real_activate = node._activate_locked

            async def tracked_activate(
                engine: str,
                model: Any,
                warm_s: float,
                *,
                revert: object | None = None,
                crash_recovery: bool = False,
            ) -> None:
                activated.append(model.id)
                await real_activate(
                    engine, model, warm_s, revert=revert, crash_recovery=crash_recovery
                )

            node._activate_locked = tracked_activate  # type: ignore[method-assign]

            os.kill(child._proc.pid, signal.SIGKILL)
            await asyncio.wait_for(switched.wait(), timeout=5.0)
            await asyncio.gather(*watchers, return_exceptions=True)
            await settle(node)
            return accepted[0], activated, node.status()

    code, activated, status = asyncio.run(scenario())

    assert code == 202
    assert activated == [SECOND_MODEL]
    assert status["state"] == "ready"
    assert status["active_model"] == SECOND_MODEL
    assert status["holder"] == HOLDER
    assert status["holder_expires_at"] is not None


def _drop_default_section(config: Any) -> None:
    """Leave the default model out of models.ini, as if its section had been removed."""
    gguf = config.paths.gguf_cache
    config.paths.models_ini.write_text(
        f"[{SECOND_MODEL}]\nmodel = {gguf / 'second.gguf'}\nnp = 2\nc = 8192\n", encoding="utf-8"
    )


def test_release_keeps_the_holder_until_the_non_default_child_has_stopped(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], str]:
        clock = FakeClock()
        async with running_node(config, clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            _drop_default_section(config)
            await node.refresh_catalog(announce_change=False)
            node.release(holder=HOLDER, force=False)
            during = node.status()
            await settle(node)
            return during, node.status(), node.state

    during, after, state = asyncio.run(scenario())

    assert during["holder"] == HOLDER
    assert after["holder"] is None
    assert after["active_model"] is None
    assert state == "error"


def test_ttl_expiry_keeps_the_holder_until_the_non_default_child_has_stopped(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], str]:
        clock = FakeClock()
        async with running_node(config, clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            _drop_default_section(config)
            await node.refresh_catalog(announce_change=False)
            clock.advance(181)
            during = node.status()
            await settle(node)
            return during, node.status(), node.state

    during, after, state = asyncio.run(scenario())

    assert during["holder"] == HOLDER
    assert during["holder_expires_at"] is None
    assert after["holder"] is None
    assert after["active_model"] is None
    assert state == "error"


def test_a_second_release_during_drain_starts_no_new_revert_and_a_later_holder_survives(
    tmp_path: Path,
) -> None:
    async def scenario() -> tuple[int, str, dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            node.begin_request(occupies_slot=True)
            node.release(holder=HOLDER, force=False)
            await _wait_for(lambda: node.state == "draining")
            second = node.release(holder=HOLDER, force=False)
            state_after_second = node.state
            node.end_request(occupies_slot=True)
            await settle(node)
            _switch(node, SECOND_MODEL, holder="gateway-2")
            await settle(node)
            return second, state_after_second, node.status(), clock

    second, state_after_second, status, clock = asyncio.run(scenario())

    assert second == 202
    assert state_after_second == "draining"
    assert status["active_model"] == SECOND_MODEL
    assert status["state"] == "ready"
    assert status["holder"] == "gateway-2"
    assert status["holder_expires_at"] == _expires(clock, 180)


def test_a_failed_stop_keeps_the_survivor_tracked_so_a_later_release_stops_it_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stop = ManagedProcess.stop
    attempts: list[int] = []

    async def stop_that_leaves_a_live_survivor_once(self: ManagedProcess) -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise ProcessError("process group survived SIGKILL")
        await original_stop(self)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], int]:
        async with running_node(make_config(tmp_path)) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            monkeypatch.setattr(ManagedProcess, "stop", stop_that_leaves_a_live_survivor_once)
            node.release(holder=HOLDER, force=False)
            await settle(node)
            failed = node.status()
            node.release(holder=HOLDER, force=False)
            await settle(node)
            return failed, node.status(), len(attempts)

    failed, recovered, stop_attempts = asyncio.run(scenario())

    assert failed["state"] == "error"
    assert failed["holder"] == HOLDER
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None
    assert stop_attempts == 2


def test_a_failed_stop_rearms_the_holder_ttl_and_its_expiry_retries_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stop = ManagedProcess.stop
    failures: list[int] = []

    async def stop_that_fails_once(self: ManagedProcess) -> None:
        if not failures:
            failures.append(1)
            raise ProcessError("process group survived SIGKILL")
        await original_stop(self)

    async def scenario() -> tuple[dict[str, Any], str, dict[str, Any], str]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            monkeypatch.setattr(ManagedProcess, "stop", stop_that_fails_once)
            node.release(holder=HOLDER, force=False)
            await settle(node)
            failed = node.status()
            armed_until = _expires(clock, 180)
            clock.advance(181)
            await settle(node)
            node.status()
            await settle(node)
            return failed, node.state, node.status(), armed_until

    failed, state, recovered, armed_until = asyncio.run(scenario())

    assert failed["state"] == "error"
    assert failed["holder"] == HOLDER
    assert failed["holder_expires_at"] == armed_until
    assert state == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def test_a_switch_drain_timeout_during_a_queued_revert_leaves_one_revert_and_no_stale_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_schedule = NodeService._schedule_revert
    scheduled: list[int] = []

    def counting_schedule(self: NodeService) -> None:
        scheduled.append(1)
        original_schedule(self)

    async def scenario() -> tuple[dict[str, Any], dict[str, Any], FakeClock]:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            node.begin_request(occupies_slot=True)
            _switch(node, DEFAULT_MODEL, drain_timeout_s=1)
            await _wait_for(lambda: node.state == "draining")
            monkeypatch.setattr(NodeService, "_schedule_revert", counting_schedule)
            node.release(holder=HOLDER, force=False)
            await asyncio.sleep(1.5)
            node.end_request(occupies_slot=True)
            await settle(node)
            after_revert = node.status()
            _switch(node, SECOND_MODEL, holder="gateway-2")
            await settle(node)
            return after_revert, node.status(), clock

    after_revert, later, clock = asyncio.run(scenario())

    assert len(scheduled) == 1
    assert after_revert["active_model"] == DEFAULT_MODEL
    assert after_revert["holder"] is None
    assert later["active_model"] == SECOND_MODEL
    assert later["holder"] == "gateway-2"
    assert later["holder_expires_at"] == _expires(clock, 180)


def test_a_failed_stop_keeps_the_holder_in_error_and_a_later_release_still_reverts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stop = ManagedProcess.stop
    failures: list[int] = []

    async def stop_that_reports_failure_once(self: ManagedProcess) -> None:
        await original_stop(self)
        if not failures:
            failures.append(1)
            raise ProcessError("process group survived SIGKILL")

    async def scenario() -> tuple[dict[str, Any], str, dict[str, Any]]:
        async with running_node(make_config(tmp_path)) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            monkeypatch.setattr(ManagedProcess, "stop", stop_that_reports_failure_once)
            node.release(holder=HOLDER, force=False)
            await settle(node)
            failed = node.status()
            state_after_failure = node.state
            node.release(holder=HOLDER, force=False)
            await settle(node)
            return failed, state_after_failure, node.status()

    failed, state_after_failure, recovered = asyncio.run(scenario())

    assert failed["holder"] == HOLDER
    assert state_after_failure == "error"
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def _try_switch(node: NodeService, model: str, *, holder: str) -> tuple[int, str | None]:
    try:
        status, _ = _switch(node, model, holder=holder)
    except NodeError as exc:
        return exc.status, exc.code
    return status, None


def test_a_newer_switch_is_refused_while_a_revert_is_pending_and_no_holder_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    config = replace(config, policy=replace(config.policy, drain_timeout_s=1))

    async def scenario() -> tuple[
        dict[str, Any] | None,
        tuple[int, str | None] | None,
        tuple[int, str | None] | None,
        dict[str, Any],
    ]:
        after_timeout: dict[str, Any] | None = None
        newcomer_refused: tuple[int, str | None] | None = None
        holder_refused: tuple[int, str | None] | None = None
        async with running_node(config, clock=FakeClock()) as node:
            original_refresh = node.refresh_catalog

            async def observe_after_timeout(*, announce_change: bool) -> None:
                nonlocal after_timeout, newcomer_refused, holder_refused
                if after_timeout is None:
                    after_timeout = node.status()
                    newcomer_refused = _try_switch(node, SECOND_MODEL, holder="newcomer")
                    holder_refused = _try_switch(node, SECOND_MODEL, holder=HOLDER)
                await original_refresh(announce_change=announce_change)

            node.begin_request(True)
            _switch(node, SECOND_MODEL, holder=HOLDER)
            await _wait_for(lambda: node.state == "draining")
            monkeypatch.setattr(node, "refresh_catalog", observe_after_timeout)
            node.release(holder=HOLDER, force=False)
            await _wait_for(lambda: after_timeout is not None)
            node.end_request(True)
            await settle(node)
            return after_timeout, newcomer_refused, holder_refused, node.status()

    after_timeout, newcomer_refused, holder_refused, final = asyncio.run(scenario())

    assert after_timeout is not None
    assert after_timeout["holder"] == HOLDER
    assert after_timeout["state"] == "releasing"
    assert newcomer_refused is not None
    assert newcomer_refused[0] == 409
    assert holder_refused == (409, "transition_in_progress")
    assert final["active_model"] == DEFAULT_MODEL
    assert final["state"] == "ready"
    assert final["holder"] is None


def test_switch_is_refused_while_a_revert_is_pending_even_after_a_failed_stop_enters_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stop = ManagedProcess.stop

    async def scenario() -> tuple[
        dict[str, Any] | None, tuple[int, str | None] | None, dict[str, Any]
    ]:
        failed_once = False
        observed: dict[str, Any] | None = None
        refused: tuple[int, str | None] | None = None
        async with running_node(make_config(tmp_path), clock=FakeClock()) as node:
            original_refresh = node.refresh_catalog

            async def stop_that_releases_and_fails_once(self: ManagedProcess) -> None:
                nonlocal failed_once
                if not failed_once:
                    failed_once = True
                    node.release(holder=HOLDER, force=False)
                    raise ProcessError("process group survived SIGKILL")
                await original_stop(self)

            async def observe_before_revert(*, announce_change: bool) -> None:
                nonlocal observed, refused
                if failed_once and observed is None:
                    observed = node.status()
                    refused = _try_switch(node, SECOND_MODEL, holder=HOLDER)
                await original_refresh(announce_change=announce_change)

            monkeypatch.setattr(ManagedProcess, "stop", stop_that_releases_and_fails_once)
            monkeypatch.setattr(node, "refresh_catalog", observe_before_revert)

            _switch(node, SECOND_MODEL, holder=HOLDER)
            await settle(node)
            return observed, refused, node.status()

    observed, refused, final = asyncio.run(scenario())

    assert observed is not None
    assert observed["state"] == "error"
    assert observed["holder"] == HOLDER
    assert refused == (409, "transition_in_progress")
    assert final["active_model"] == DEFAULT_MODEL
    assert final["state"] == "ready"
    assert final["holder"] is None


def test_a_release_during_a_draining_switch_never_starts_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_start = NodeService._start_locked
    started: list[str] = []

    async def recording_start(
        self: NodeService, engine_name: str, model: Model, warm_s: float
    ) -> None:
        started.append(model.id)
        await original_start(self, engine_name, model, warm_s)

    async def scenario() -> dict[str, Any]:
        async with running_node(make_config(tmp_path), clock=FakeClock()) as node:
            monkeypatch.setattr(NodeService, "_start_locked", recording_start)
            node.begin_request(True)

            _switch(node, SECOND_MODEL, holder=HOLDER, drain_timeout_s=5)
            await _wait_for(lambda: node.state == "draining")
            node.release(holder=HOLDER, force=False)
            node.end_request(True)
            await settle(node)
            return node.status()

    final = asyncio.run(scenario())

    assert started == []
    assert final["active_model"] == DEFAULT_MODEL
    assert final["state"] == "ready"
    assert final["holder"] is None


def test_a_release_during_unload_never_starts_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_start = NodeService._start_locked
    original_stop = NodeService._stop_child_locked
    started: list[str] = []

    async def recording_start(
        self: NodeService, engine_name: str, model: Model, warm_s: float
    ) -> None:
        started.append(model.id)
        await original_start(self, engine_name, model, warm_s)

    async def scenario() -> dict[str, Any]:
        released = False
        async with running_node(make_config(tmp_path), clock=FakeClock()) as node:

            async def stop_then_release(self: NodeService) -> None:
                nonlocal released
                await original_stop(self)
                if not released:
                    released = True
                    self.release(holder=HOLDER, force=False)

            monkeypatch.setattr(NodeService, "_start_locked", recording_start)
            monkeypatch.setattr(NodeService, "_stop_child_locked", stop_then_release)

            _switch(node, SECOND_MODEL, holder=HOLDER)
            await settle(node)
            return node.status()

    final = asyncio.run(scenario())

    assert SECOND_MODEL not in started
    assert started == [DEFAULT_MODEL]
    assert final["active_model"] == DEFAULT_MODEL
    assert final["state"] == "ready"
    assert final["holder"] is None


def test_a_release_during_activation_keeps_node_releasing_and_unarmed_until_revert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_start = NodeService._start_locked

    async def scenario() -> tuple[dict[str, Any] | None, int | None, dict[str, Any]]:
        released = False
        observed: dict[str, Any] | None = None
        begin_status: int | None = None
        async with running_node(make_config(tmp_path), clock=FakeClock()) as node:
            original_refresh = node.refresh_catalog

            async def release_during_start(
                self: NodeService, engine_name: str, model: Model, warm_s: float
            ) -> None:
                nonlocal released
                await original_start(self, engine_name, model, warm_s)
                if model.id == SECOND_MODEL and not released:
                    released = True
                    self.release(holder=HOLDER, force=False)

            async def observe_after_activate(*, announce_change: bool) -> None:
                nonlocal observed, begin_status
                if released and observed is None:
                    observed = node.status()
                    try:
                        node.begin_request(True)
                    except NodeError as exc:
                        begin_status = exc.status
                    else:
                        begin_status = 200
                        node.end_request(True)
                await original_refresh(announce_change=announce_change)

            monkeypatch.setattr(NodeService, "_start_locked", release_during_start)
            monkeypatch.setattr(node, "refresh_catalog", observe_after_activate)

            _switch(node, SECOND_MODEL, holder=HOLDER)
            await settle(node)
            return observed, begin_status, node.status()

    observed, begin_status, final = asyncio.run(scenario())

    assert observed is not None
    assert observed["state"] == "releasing"
    assert observed["ready"] is False
    assert observed["holder"] == HOLDER
    assert observed["holder_expires_at"] is None
    assert begin_status == 503
    assert final["active_model"] == DEFAULT_MODEL
    assert final["state"] == "ready"
    assert final["holder"] is None


def _patch_starts(monkeypatch: pytest.MonkeyPatch, failing: list[str]) -> list[str]:
    """Record each engine start from now on. A start of a model listed in ``failing`` fails once."""
    starts: list[str] = []
    original_start = NodeService._start_locked

    async def recording_start(
        self: NodeService, engine_name: str, model: Any, warm_s: float
    ) -> None:
        starts.append(model.id)
        if model.id in failing:
            failing.remove(model.id)
            raise ProcessError(f"{model.id} failed to start")
        await original_start(self, engine_name, model, warm_s)

    monkeypatch.setattr(NodeService, "_start_locked", recording_start)
    return starts


def test_a_release_whose_default_fails_to_start_keeps_the_holder_until_its_expiry_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()

    async def scenario() -> tuple[dict[str, Any], str, list[str], list[str], dict[str, Any]]:
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            starts = _patch_starts(monkeypatch, [DEFAULT_MODEL])

            node.release(holder=HOLDER, force=False)
            await settle(node)
            failed = node.status()
            armed_until = _expires(clock, 180)
            starts_after_failure = list(starts)

            clock.advance(181)
            node.status()
            await settle(node)
            return failed, armed_until, starts_after_failure, list(starts), node.status()

    failed, armed_until, starts_after_failure, starts_after_expiry, recovered = asyncio.run(
        scenario()
    )

    assert failed["state"] == "error"
    assert failed["holder"] == HOLDER
    assert failed["holder_expires_at"] == armed_until
    assert starts_after_failure == [DEFAULT_MODEL]
    assert starts_after_expiry == [DEFAULT_MODEL, DEFAULT_MODEL]
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def test_a_switch_whose_target_and_default_both_fail_keeps_the_holder_until_its_expiry_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()

    async def scenario() -> tuple[dict[str, Any], str, list[str], list[str], dict[str, Any]]:
        async with running_node(make_config(tmp_path), clock=clock) as node:
            await settle(node)
            starts = _patch_starts(monkeypatch, [SECOND_MODEL, DEFAULT_MODEL])

            _switch(node, SECOND_MODEL)
            await settle(node)
            failed = node.status()
            armed_until = _expires(clock, 180)
            starts_after_failure = list(starts)

            clock.advance(181)
            node.status()
            await settle(node)
            return failed, armed_until, starts_after_failure, list(starts), node.status()

    failed, armed_until, starts_after_failure, starts_after_expiry, recovered = asyncio.run(
        scenario()
    )

    assert failed["state"] == "error"
    assert failed["holder"] == HOLDER
    assert failed["holder_expires_at"] == armed_until
    assert starts_after_failure == [SECOND_MODEL, DEFAULT_MODEL]
    assert starts_after_expiry == [SECOND_MODEL, DEFAULT_MODEL, DEFAULT_MODEL]
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def test_failed_stop_during_held_crash_recovery_keeps_holder_and_does_not_start_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()

    async def scenario() -> tuple[dict[str, Any], str, list[str], bool, dict[str, Any], int]:
        async with running_node(
            make_config(tmp_path), clock=clock, backoff=Backoff(base_s=0.05, cap_s=0.05)
        ) as node:
            _switch(node, SECOND_MODEL)
            await settle(node)
            child = node._child
            assert child is not None and child._proc is not None
            watchers = list(node._watchers)
            starts = _patch_starts(monkeypatch, [])
            real_stop = child.stop
            stop_calls: list[int] = []

            async def failing_cleanup() -> None:
                raise ProcessError("process group survived SIGKILL")

            async def tracked_stop() -> None:
                stop_calls.append(1)
                await real_stop()

            child.cleanup_group = failing_cleanup  # type: ignore[method-assign]
            child.stop = tracked_stop  # type: ignore[method-assign]

            os.kill(child._proc.pid, signal.SIGKILL)
            await asyncio.gather(*watchers, return_exceptions=True)
            await asyncio.sleep(0.15)
            await settle(node)
            after_crash = node.status()
            armed_until = _expires(clock, 180)
            still_tracked = node._child is child
            starts_after_crash = list(starts)

            clock.advance(181)
            node.status()
            await settle(node)
            return (
                after_crash,
                armed_until,
                starts_after_crash,
                still_tracked,
                node.status(),
                len(stop_calls),
            )

    after_crash, armed_until, starts_after_crash, still_tracked, recovered, stop_calls = (
        asyncio.run(scenario())
    )

    assert after_crash["state"] == "error"
    assert after_crash["active_model"] is None
    assert after_crash["holder"] == HOLDER
    assert after_crash["holder_expires_at"] == armed_until
    assert starts_after_crash == []
    assert still_tracked is True
    assert stop_calls == 1
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def test_failed_stop_during_unheld_crash_recovery_retries_stop_before_starting_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> tuple[list[str], int, dict[str, Any]]:
        async with running_node(
            make_config(tmp_path), backoff=Backoff(base_s=0.05, cap_s=0.05)
        ) as node:
            child = node._child
            assert child is not None and child._proc is not None
            watchers = list(node._watchers)
            starts = _patch_starts(monkeypatch, [])
            real_stop = child.stop
            stop_calls: list[int] = []

            async def failing_cleanup() -> None:
                raise ProcessError("process group survived SIGKILL")

            async def tracked_stop() -> None:
                stop_calls.append(1)
                await real_stop()

            child.cleanup_group = failing_cleanup  # type: ignore[method-assign]
            child.stop = tracked_stop  # type: ignore[method-assign]

            os.kill(child._proc.pid, signal.SIGKILL)
            await asyncio.gather(*watchers, return_exceptions=True)
            await settle(node)
            return starts, len(stop_calls), node.status()

    starts, stop_calls, recovered = asyncio.run(scenario())

    assert stop_calls == 1
    assert starts == [DEFAULT_MODEL]
    assert recovered["state"] == "ready"
    assert recovered["active_model"] == DEFAULT_MODEL
    assert recovered["holder"] is None


def test_failed_stop_retry_during_unheld_crash_recovery_stays_in_error_without_starting_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> tuple[list[str], bool, dict[str, Any]]:
        async with running_node(
            make_config(tmp_path), backoff=Backoff(base_s=0.05, cap_s=0.05)
        ) as node:
            child = node._child
            assert child is not None and child._proc is not None
            watchers = list(node._watchers)
            starts = _patch_starts(monkeypatch, [])
            real_stop = child.stop
            retry_failed = False

            async def failing_cleanup() -> None:
                raise ProcessError("process group survived SIGKILL")

            async def stop_failing_first_retry() -> None:
                nonlocal retry_failed
                if not retry_failed:
                    retry_failed = True
                    raise ProcessError("process group still survived SIGKILL")
                await real_stop()

            child.cleanup_group = failing_cleanup  # type: ignore[method-assign]
            child.stop = stop_failing_first_retry  # type: ignore[method-assign]

            os.kill(child._proc.pid, signal.SIGKILL)
            await asyncio.gather(*watchers, return_exceptions=True)
            await settle(node)
            return starts, node._child is child, node.status()

    starts, still_tracked, status = asyncio.run(scenario())

    assert starts == []
    assert still_tracked is True
    assert status["state"] == "error"
    assert status["active_model"] is None
    assert status["holder"] is None


def test_an_expired_holder_with_a_line_break_is_logged_on_one_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="llm_home_lab_client.node")

    async def scenario() -> None:
        clock = FakeClock()
        async with running_node(make_config(tmp_path), clock=clock) as node:
            _switch(node, SECOND_MODEL, holder="gw\nmade-up line")
            await settle(node)
            clock.advance(181)

            node.status()

            await settle(node)

    asyncio.run(scenario())

    expiries = [r.getMessage() for r in caplog.records if "expired" in r.getMessage()]
    assert expiries == ["holder 'gw\\nmade-up line' expired; returning to the default model"]
