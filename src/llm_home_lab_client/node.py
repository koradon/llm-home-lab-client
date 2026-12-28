"""The node supervisor: one engine serves at a time, behind a holder TTL.

Boot and every expiry or release land on the default engine and model. A switch moves through
drain, unload, load and warmup. A vacate moves through drain and unload and leaves no engine
running, state ``vacant``, until the holder releases or expires. Transitions are serialized by
one lock, and a failed transition reverts to the default model. ``NodeLifecycle`` keeps the state
and the holder, and refuses a move its transition table does not list.

A drain waits for lab chats, but never past its deadline: the chats still in flight then are
cut, and so are the ones a forced release finds, so one stuck chat cannot hold the lock.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Any
from urllib.parse import quote

import aiohttp

from llm_home_lab_client.catalog import (
    Catalog,
    Model,
    TrainedContextReader,
    build_catalog,
    read_trained_context,
)
from llm_home_lab_client.config import EngineConfig, NodeConfig
from llm_home_lab_client.contract import timing_ceilings
from llm_home_lab_client.lifecycle import NodeLifecycle, NodeState
from llm_home_lab_client.process import (
    POLL_S,
    Backoff,
    ManagedProcess,
    ProcessError,
    child_environment,
    fetch_json,
)
from llm_home_lab_client.telemetry import HostTelemetry

LOG = logging.getLogger(__name__)
LOCAL_BASE = "http://127.0.0.1:{port}"
# A switch or vacate may start only from these states; in any other the node boots or a move runs.
SETTLED_STATES = frozenset({NodeState.READY, NodeState.VACANT, NodeState.ERROR})
# The longest a lab chat waits for the slot list it is pinned from. An engine busy with a batch
# answers GET /slots only once the batch ends, which can take seconds; past this the chat goes
# out unpinned instead of waiting.
SLOT_READ_TIMEOUT_S = 0.2
ChangeCallback = Callable[[str], Coroutine[Any, Any, None]]


@dataclass(eq=False)
class SlotLink:
    """In-memory link from one lab chat request to the engine slot it was pinned to.

    ``task_id`` is the slot's ``id_task`` as first seen while the slot processes. The link lives
    only while the slot keeps reporting that task, so a foreign request that takes the slot later
    is counted even while the lab relay is still open. The link is never persisted.
    """

    slot_id: int
    task_id: int | None = None


class NodeError(Exception):
    """A request the node refuses. ``status`` and ``code`` follow the contract's Error shape."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def error_body(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def build_argv(engine: EngineConfig, model: Model) -> list[str]:
    """Fill the engine's command template for one model. Placeholders are the only variables."""
    values = {
        "port": str(engine.port),
        "model": model.id,
        "model_path": model.model_path,
        "parallel": str(model.parallel),
        "context_window": str(model.context_window),
    }
    return [part.format(**values) for part in engine.command]


def is_router_engine(engine: EngineConfig) -> bool:
    """Return True when the managed engine runs in llama-server router mode."""
    return "--models-preset" in engine.command or "--models-dir" in engine.command


def _router_model_state(payload: Any, model_id: str) -> str | None:
    if not isinstance(payload, dict):
        return None
    entries = payload.get("data")
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("id") != model_id:
            continue
        status = entry.get("status")
        if not isinstance(status, dict):
            return None
        value = status.get("value")
        if value == "loaded":
            return "loaded"
        if value == "unloaded" and (
            status.get("failed") is True
            or (isinstance(status.get("exit_code"), int) and status["exit_code"] != 0)
        ):
            return "failed"
        return str(value) if value is not None else None
    return None


def _check_seconds(name: str, value: int | None, ceiling: int) -> None:
    """Refuse a timing outside the contract's range with 400.

    Without the ceiling a huge value overflows ``float`` or ``timedelta``, and a merely large
    one holds the node for years.
    """
    if value is not None and not 1 <= value <= ceiling:
        raise NodeError(400, "invalid_request", f"{name} must be between 1 and {ceiling} seconds")


def _iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class NodeService:
    """Owns the engine process, the holder, the catalog and the in-flight counters."""

    def __init__(
        self,
        config: NodeConfig,
        *,
        session: aiohttp.ClientSession,
        telemetry: HostTelemetry,
        hardware: dict[str, object],
        on_catalog_change: ChangeCallback | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        backoff: Backoff | None = None,
        trained_reader: TrainedContextReader = read_trained_context,
    ) -> None:
        self._config = config
        self._trained_reader = trained_reader
        self._session = session
        self._telemetry = telemetry
        self._hardware = hardware
        self._on_catalog_change = on_catalog_change
        self._clock = clock
        self._backoff = backoff or Backoff()
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._watchers: set[asyncio.Task[None]] = set()
        self._child: ManagedProcess | None = None
        self._generation = 0
        self._lifecycle = NodeLifecycle()
        self._engine: str | None = None
        self._model: str | None = None
        self._catalog = Catalog(engines={})
        self._catalog_lock = asyncio.Lock()
        self._revision = self._catalog.revision()
        self._revert_token: object | None = None
        self._stage: str | None = None
        self._stage_started = 0.0
        self._lab_in_flight = 0
        self._relays: set[asyncio.Task[Any]] = set()
        self._links: list[SlotLink] = []
        self._foreign_in_flight = 0
        self._engine_slots: int | None = None
        self._memory_pressure = "normal"
        self._swap_used_mb = 0

    # ----- read-only views -------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._lifecycle.state.value

    @property
    def catalog_revision(self) -> str:
        return self._revision

    def status(self) -> dict[str, Any]:
        self.expire_holder()
        state = self._lifecycle.state
        holder = self._lifecycle.holder
        return {
            "contract_version": self._config.contract_version,
            "catalog_revision": self._revision,
            "state": state.value,
            "ready": state is NodeState.READY,
            "active_engine": self._engine,
            "active_model": self._model,
            "engine_total_slots": self._total_slots(),
            "lab_in_flight": self._lab_in_flight,
            "foreign_in_flight": self._foreign_in_flight,
            "external_load": self._foreign_in_flight > 0,
            "memory_pressure": self._memory_pressure,
            "swap_used_mb": self._swap_used_mb,
            "holder": holder.name if holder is not None else None,
            "holder_expires_at": _iso(holder.expires_at if holder is not None else None),
            "transition": self._transition_body(),
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "contract_version": self._config.contract_version,
            "catalog_revision": self._revision,
            "node_id": self._config.node_id,
            "hardware": self._hardware,
            "policy": asdict(self._config.policy),
            "engines": [
                {
                    "name": engine.name,
                    "kind": engine.kind,
                    "models": [m.to_contract() for m in self._catalog.engines.get(name, ())],
                }
                for name, engine in self._config.engines.items()
            ],
        }

    # ----- startup and catalog ---------------------------------------------------------

    async def refresh_catalog(self, *, announce_change: bool) -> None:
        # The scan reads files in a worker thread, so two refreshes can overlap. The lock keeps
        # them in call order, so an older scan never replaces the catalog a newer one stored.
        async with self._catalog_lock:
            catalog = await build_catalog(
                self._config, self._session, (self._engine, self._model), self._trained_reader
            )
            revision = catalog.revision()
            changed = revision != self._revision
            self._catalog = catalog
            self._revision = revision
        if changed and announce_change and self._on_catalog_change is not None:
            self._spawn(self._on_catalog_change(revision))

    async def boot(self) -> None:
        """Start the default engine and model. Boot always lands here, never on a held model."""
        engine, model_id = self._default_pair()
        async with self._lock:
            model = self._catalog.find(engine, model_id)
            if model is None:
                self._lifecycle.move_to(NodeState.ERROR)
                LOG.error("default model %s is not in the catalog", model_id)
            else:
                await self._activate_locked(
                    engine, model, self._config.policy.cold_warmup_timeout_s
                )
                self._clear_stage()
        await self.refresh_catalog(announce_change=True)

    # ----- node operations -------------------------------------------------------------

    def switch(
        self,
        *,
        engine: str,
        model: str,
        holder: str,
        ttl_s: int | None,
        drain_timeout_s: int | None,
        warmup_timeout_s: int | None,
    ) -> tuple[int, dict[str, Any]]:
        """Start a switch, or renew the holder when the model already serves for it.

        Every value is checked and computed before the first state change, so a refusal leaves
        the node as it was.
        """
        ceilings = timing_ceilings()
        _check_seconds("ttl_s", ttl_s, ceilings.holder_ttl_s)
        _check_seconds("drain_timeout_s", drain_timeout_s, ceilings.drain_timeout_s)
        _check_seconds("warmup_timeout_s", warmup_timeout_s, ceilings.warmup_timeout_s)
        self.expire_holder()
        try:
            self._config.managed_engine(engine)
        except KeyError:
            raise NodeError(404, "unknown_engine", f"engine {engine!r} is not known") from None
        target = self._catalog.find(engine, model)
        if target is None:
            raise NodeError(404, "unknown_model", f"model {model!r} is not known to {engine!r}")
        if not target.weights_present:
            raise NodeError(412, "weights_missing", f"weights for {model!r} are not present")
        self._refuse_unless_free_for(holder)
        policy = self._config.policy
        ttl = timedelta(seconds=ttl_s or policy.default_holder_ttl_s)
        drain = float(drain_timeout_s or policy.drain_timeout_s)
        warm = float(warmup_timeout_s or self._warm_timeout(target))

        if (
            self._lifecycle.held_by(holder)
            and self._lifecycle.in_state(NodeState.READY)
            and self._serving(engine, model)
        ):
            self._lifecycle.arm(self._now() + ttl)
            return 200, self.status()

        self._lifecycle.move_to(NodeState.DRAINING)
        self._lifecycle.hold(holder)
        if not self._child_running():
            self._generation += 1
        self._set_stage("drain")
        self._spawn(self._transition(engine, target, drain, warm, holder=holder, ttl=ttl))
        return 202, self.status()

    def vacate(
        self, *, holder: str, ttl_s: int | None, drain_timeout_s: int | None
    ) -> tuple[int, dict[str, Any]]:
        """Stop the engine and hold the node for ``holder`` with no engine running.

        Answers 200 when the holder renews a node that is already vacant for it, and 202 when
        the drain and unload start. The TTL is armed once the node is vacant, so a slow drain
        cannot expire the holder before the engine has stopped. Every value is checked and
        computed before the first state change, so a refusal leaves the node as it was.
        """
        ceilings = timing_ceilings()
        _check_seconds("ttl_s", ttl_s, ceilings.holder_ttl_s)
        _check_seconds("drain_timeout_s", drain_timeout_s, ceilings.drain_timeout_s)
        self.expire_holder()
        self._refuse_unless_free_for(holder)
        policy = self._config.policy
        ttl = timedelta(seconds=ttl_s or policy.default_holder_ttl_s)
        drain = float(drain_timeout_s or policy.drain_timeout_s)

        if self._lifecycle.held_by(holder) and self._lifecycle.in_state(NodeState.VACANT):
            self._lifecycle.arm(self._now() + ttl)
            return 200, self.status()

        self._lifecycle.move_to(NodeState.DRAINING)
        self._lifecycle.hold(holder)
        if not self._child_running():
            self._generation += 1
        self._set_stage("drain")
        self._spawn(self._vacate(drain, holder=holder, ttl=ttl))
        return 202, self.status()

    def release(self, *, holder: str, force: bool) -> int:
        """Return 204 when nothing needs to run, 202 when a revert started, 403 on mismatch.

        A forced release does not wait for lab chats in flight: it cuts them, so a running drain
        ends now and the revert's own drain finds nothing to wait for.
        """
        self.expire_holder()
        current = self._lifecycle.holder
        if current is None:
            return 204
        if current.name != holder and not force:
            raise NodeError(403, "holder_mismatch", "holder does not match and force is not set")
        if self._lifecycle.in_state(NodeState.READY) and self._serving(*self._default_pair()):
            self._lifecycle.clear_holder()
            return 204
        self._lifecycle.disarm()
        if self._revert_token is None:
            self._schedule_revert()
        if force:
            self._cut_relays("forced release")
        return 202

    def expire_holder(self) -> None:
        """Clear a holder whose TTL has passed and return the node to the default model."""
        holder = self._lifecycle.holder
        if holder is None or not holder.expired(self._now()):
            return
        # %r: the holder is the caller's own string, and quoting it keeps any line break in it
        # from starting a line of its own in the log.
        LOG.info("holder %r expired; returning to the default model", holder.name)
        self._lifecycle.disarm()
        if self._lifecycle.in_state(NodeState.READY) and self._serving(*self._default_pair()):
            self._lifecycle.clear_holder()
            return
        if self._revert_token is None:
            self._schedule_revert()

    # ----- proxy hooks -----------------------------------------------------------------

    @property
    def generation(self) -> int:
        return self._generation

    def routes_by_model(self) -> bool:
        """Whether the serving engine is a llama-server router, which picks a model per request."""
        engine = self._engine
        return engine is not None and is_router_engine(self._config.managed_engine(engine))

    def is_active_model(self, requested: str) -> bool:
        """Whether ``requested`` names the active model, by its ID or one of its aliases."""
        return self._model is not None and (
            requested == self._model or self.resolve_active_model(requested) is not None
        )

    def resolve_active_model(self, requested: str) -> str | None:
        """Map an alias of the currently active model to its canonical served model ID."""
        if self._engine is None or self._model is None or requested == self._model:
            return None
        entry = self._catalog.find(self._engine, requested)
        if entry is not None and entry.id == self._model:
            return self._model
        return None

    def begin_request(self, occupies_slot: bool) -> int:
        """Return the serving engine's port; count the request only when it occupies a slot."""
        engine = self._engine
        if (
            not self._lifecycle.in_state(NodeState.READY)
            or engine is None
            or not self._child_running()
        ):
            raise NodeError(503, "engine_unavailable", f"node is {self._lifecycle.state.value}")
        if occupies_slot:
            self._lab_in_flight += 1
        return self._config.managed_engine(engine).port

    def end_request(self, occupies_slot: bool, link: SlotLink | None = None) -> None:
        if occupies_slot:
            self._lab_in_flight -= 1
        if link is not None and link in self._links:
            self._links.remove(link)

    def hold_relay(self, relay: asyncio.Task[Any]) -> None:
        """Keep the task relaying one counted lab chat, so a drain can cut it.

        The caller registers it in the same step as ``begin_request``, so every chat a drain
        counts can be cut. Cutting cancels the task; ``end_request`` stays the caller's job.
        """
        self._relays.add(relay)
        relay.add_done_callback(self._relays.discard)

    async def link_slot(self) -> SlotLink | None:
        """Pick a free slot from the engine's slot list and link one lab chat to it.

        Returns None when the list does not arrive within ``SLOT_READ_TIMEOUT_S`` or no slot is
        free. The request then goes unpinned.
        """
        engine = self._engine
        if engine is None or not self._child_running():
            return None
        generation = self._generation
        slots = await fetch_json(
            self._session, self._slots_url(engine), timeout_s=SLOT_READ_TIMEOUT_S
        )
        if generation != self._generation or not self._child_running():
            return None
        if not isinstance(slots, list):
            return None
        taken = {link.slot_id for link in self._links}
        for slot in slots:
            if not isinstance(slot, dict) or slot.get("is_processing"):
                continue
            slot_id = slot.get("id")
            if isinstance(slot_id, int) and slot_id not in taken:
                link = SlotLink(slot_id=slot_id)
                self._links.append(link)
                return link
        return None

    # ----- passive telemetry -----------------------------------------------------------

    async def sample_telemetry(self) -> None:
        """Read host memory and the engine's slot list. Read-only; never blocks a request."""
        host = await self._telemetry.sample()
        self._memory_pressure = host.memory_pressure
        self._swap_used_mb = host.swap_used_mb
        if (
            not self._lifecycle.in_state(NodeState.READY)
            or self._engine is None
            or not self._child_running()
        ):
            self._engine_slots = None
            self._foreign_in_flight = 0
            return
        generation = self._generation
        sampled = list(self._links)
        slots = await fetch_json(self._session, self._slots_url(self._engine))
        if generation != self._generation:
            return
        if not isinstance(slots, list):
            self._engine_slots = None
            self._foreign_in_flight = 0
            return
        self._engine_slots = len(slots)
        slots_by_id = {
            slot["id"]: slot
            for slot in slots
            if isinstance(slot, dict) and isinstance(slot.get("id"), int)
        }
        processing = {slot_id for slot_id, slot in slots_by_id.items() if slot.get("is_processing")}
        judged = self._update_links(sampled, slots_by_id)
        linked = {link.slot_id for link in judged if link.task_id is not None}
        created_during_fetch = {link.slot_id for link in self._links if link not in sampled}
        self._foreign_in_flight = len(processing - linked - created_during_fetch)

    def _update_links(
        self, sampled: list[SlotLink], slots_by_id: dict[int, dict[str, Any]]
    ) -> list[SlotLink]:
        """Judge only the links that existed when the sample's fetch started.

        Adopt the first task a linked slot reports while processing. A link whose slot is seen
        idle before any task was adopted is dropped, so a task that appears on that slot later is
        counted as foreign. An adopted link is dropped as soon as its slot reports a different
        ``id_task`` or none at all, even while the slot stays busy and even while the lab relay is
        still open. Links created while the fetch was in flight are left for the next sample.
        """
        dropped: list[SlotLink] = []
        for link in sampled:
            slot = slots_by_id.get(link.slot_id, {})
            task = slot.get("id_task")
            if link.task_id is None:
                if not slot.get("is_processing"):
                    dropped.append(link)
                elif isinstance(task, int):
                    link.task_id = task
            elif task != link.task_id:
                dropped.append(link)
        self._links = [link for link in self._links if link not in dropped]
        return [link for link in sampled if link not in dropped]

    # ----- lifecycle -------------------------------------------------------------------

    async def shutdown(self) -> None:
        background = [*self._tasks, *self._watchers]
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        async with self._lock:
            await self._stop_child_locked()

    # ----- internals: state helpers ----------------------------------------------------

    def _now(self) -> datetime:
        return self._clock()

    def _default_pair(self) -> tuple[str, str]:
        return self._config.policy.default_engine, self._config.policy.default_model

    def _child_running(self) -> bool:
        return self._child is not None and self._child.is_running()

    def _slots_url(self, engine_name: str) -> str:
        engine = self._config.managed_engine(engine_name)
        base = f"{LOCAL_BASE.format(port=engine.port)}/slots"
        if is_router_engine(engine) and self._model is not None:
            return f"{base}?model={quote(self._model, safe='')}&autoload=false"
        return base

    def _serving(self, engine: str, model_id: str) -> bool:
        return self._engine == engine and self._model == model_id and self._child_running()

    def _warm_timeout(self, model: Model) -> float:
        policy = self._config.policy
        return float(
            policy.warm_switch_timeout_s
            if model.presence == "hot"
            else policy.cold_warmup_timeout_s
        )

    def _total_slots(self) -> int | None:
        if self._engine is None:
            return None
        if self._engine_slots is not None:
            return self._engine_slots
        model = self._catalog.find(self._engine, self._model or "")
        return model.parallel if model is not None else None

    def _transition_body(self) -> dict[str, Any] | None:
        if self._stage is None:
            return None
        return {"stage": self._stage, "elapsed_s": round(monotonic() - self._stage_started, 3)}

    def _set_stage(self, stage: str) -> None:
        self._stage = stage
        self._stage_started = monotonic()

    def _clear_stage(self) -> None:
        self._stage = None

    def _refuse_unless_free_for(self, holder: str) -> None:
        """Refuse a switch or vacate while another holder holds the node or a move is running."""
        current = self._lifecycle.holder
        if current is not None and current.name != holder:
            raise NodeError(409, "held_by_other", f"node is held by {current.name!r}")
        if self._revert_token is not None:
            raise NodeError(409, "transition_in_progress", "a revert to the default is pending")
        if self._lifecycle.state not in SETTLED_STATES or self._lock.locked():
            raise NodeError(409, "transition_in_progress", "a transition is in progress")

    def _cut_relays(self, reason: str) -> None:
        relays = [relay for relay in self._relays if not relay.done()]
        if not relays:
            return
        LOG.warning("cutting %d lab chat request(s) in flight: %s", len(relays), reason)
        for relay in relays:
            relay.cancel()

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            LOG.error("node task failed", exc_info=task.exception())

    def _other_revert_pending(self, revert: object | None) -> bool:
        return self._revert_token is not None and self._revert_token is not revert

    def _schedule_revert(self) -> None:
        """Start one revert to the default. The holder stays set until the default is serving.

        The token marks the revert as pending until it finishes under the lock. Releases and
        expiries do not schedule another revert while the token is set, whatever state it is in.
        """
        if not self._child_running():
            self._generation += 1
        self._lifecycle.disarm()
        self._lifecycle.move_to(NodeState.RELEASING)
        token = object()
        self._revert_token = token
        engine, model_id = self._default_pair()
        model = self._catalog.find(engine, model_id)
        if model is None:
            LOG.error("default model %s is not in the catalog", model_id)
            self._spawn(self._abandon_revert(token))
            return
        self._spawn(
            self._transition(
                engine,
                model,
                float(self._config.policy.drain_timeout_s),
                float(self._warm_timeout(model)),
                revert=token,
            )
        )

    # ----- internals: transitions ------------------------------------------------------

    async def _transition(
        self,
        engine: str,
        model: Model,
        drain_s: float,
        warm_s: float,
        *,
        holder: str | None = None,
        ttl: timedelta | None = None,
        revert: object | None = None,
    ) -> None:
        async with self._lock:
            try:
                if self._other_revert_pending(revert):
                    self._lifecycle.move_to(NodeState.RELEASING)
                elif self._serving(engine, model.id):
                    self._lifecycle.move_to(NodeState.READY)
                else:
                    await self._switch_locked(engine, model, drain_s, warm_s, revert)
                if self._lifecycle.in_state(NodeState.READY) and self._other_revert_pending(revert):
                    self._lifecycle.move_to(NodeState.RELEASING)
                if (
                    holder is not None
                    and ttl is not None
                    and self._lifecycle.held_by(holder)
                    and self._lifecycle.in_state(NodeState.READY)
                ):
                    self._lifecycle.arm(self._now() + ttl)
                if (
                    revert is not None
                    and self._revert_token is revert
                    and self._lifecycle.in_state(NodeState.READY)
                    and self._serving(engine, model.id)
                ):
                    self._lifecycle.clear_holder()
            finally:
                if self._revert_token is revert:
                    self._revert_token = None
                self._rearm_holder_after_failure()
                self._clear_stage()
        await self.refresh_catalog(announce_change=True)

    async def _vacate(self, drain_s: float, *, holder: str, ttl: timedelta) -> None:
        async with self._lock:
            try:
                if self._other_revert_pending(None):
                    self._lifecycle.move_to(NodeState.RELEASING)
                elif await self._drain_or_abandon_locked(drain_s, "vacate", None):
                    await self._vacate_locked()
                if self._lifecycle.held_by(holder) and self._lifecycle.in_state(NodeState.VACANT):
                    self._lifecycle.arm(self._now() + ttl)
            finally:
                self._rearm_holder_after_failure()
                self._clear_stage()
        await self.refresh_catalog(announce_change=True)

    async def _vacate_locked(self) -> None:
        """Stop the engine's whole process group, so its memory is free while the node is held.

        A router engine is stopped as a whole too, not asked to unload its model, so nothing it
        started keeps memory.
        """
        try:
            await self._stop_child_locked()
        except ProcessError as exc:
            self._stop_failed(exc)
            return
        if self._other_revert_pending(None):
            self._lifecycle.move_to(NodeState.RELEASING)
            return
        self._lifecycle.move_to(NodeState.VACANT)

    async def _abandon_revert(self, token: object) -> None:
        async with self._lock:
            try:
                await self._stop_child_locked()
            except ProcessError as exc:
                self._stop_failed(exc)
            else:
                self._lifecycle.clear_holder()
                self._lifecycle.move_to(NodeState.ERROR)
            finally:
                if self._revert_token is token:
                    self._revert_token = None
                self._clear_stage()
        await self.refresh_catalog(announce_change=True)

    def _rearm_holder_after_failure(self) -> None:
        """A holder kept in error gets a fresh TTL, so its expiry retries the return to default."""
        if self._lifecycle.in_state(NodeState.ERROR) and self._lifecycle.holder is not None:
            self._lifecycle.arm(
                self._now() + timedelta(seconds=self._config.policy.default_holder_ttl_s)
            )

    async def _switch_locked(
        self, engine: str, model: Model, drain_s: float, warm_s: float, revert: object | None
    ) -> None:
        if await self._drain_or_abandon_locked(drain_s, f"switch to {engine}/{model.id}", revert):
            await self._activate_locked(engine, model, warm_s, revert=revert)

    async def _drain_or_abandon_locked(
        self, drain_s: float, move: str, revert: object | None
    ) -> bool:
        """Drain before a switch or vacate. Return True when the move may go on.

        A drain timeout cuts the lab chats still in flight and abandons the move: the node keeps
        serving the default and drops the holder, or, serving another model, starts a revert to
        the default, whose drain then finds nothing left to wait for.
        """
        try:
            await self._drain_locked(drain_s)
        except ProcessError as exc:
            LOG.warning("%s abandoned: %s", move, exc)
            if self._other_revert_pending(revert):
                self._lifecycle.move_to(NodeState.RELEASING)
                return False
            if self._serving(*self._default_pair()):
                self._lifecycle.clear_holder()
                self._lifecycle.move_to(NodeState.READY)
            else:
                self._lifecycle.move_to(NodeState.ERROR)
                if self._revert_token is None or self._revert_token is revert:
                    self._schedule_revert()
            return False
        if self._other_revert_pending(revert):
            self._lifecycle.move_to(NodeState.RELEASING)
            return False
        return True

    async def _drain_locked(self, timeout_s: float) -> None:
        """Wait for slot-occupying requests to finish. New ones are refused while draining.

        At the deadline the requests still in flight are cut, so none outlives the drain.
        """
        self._lifecycle.move_to(NodeState.DRAINING)
        self._set_stage("drain")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while self._lab_in_flight > 0:
            if loop.time() >= deadline:
                in_flight = self._lab_in_flight
                self._cut_relays(f"drain deadline of {timeout_s:g}s passed")
                raise ProcessError(
                    f"drain timed out after {timeout_s:g}s with {in_flight} requests in flight"
                )
            await asyncio.sleep(POLL_S)

    async def _activate_locked(
        self,
        engine: str,
        model: Model,
        warm_s: float,
        *,
        revert: object | None = None,
        crash_recovery: bool = False,
    ) -> None:
        self._lifecycle.move_to(NodeState.SWITCHING)
        target_engine = self._config.managed_engine(engine)
        if (
            not crash_recovery
            and self._engine == engine
            and self._child is not None
            and self._child.is_running()
            and is_router_engine(target_engine)
        ):
            self._engine_slots = None
            self._foreign_in_flight = 0
            self._links.clear()
            self._set_stage("load")
            try:
                await self._load_router_model_locked(
                    self._child, target_engine.port, model.id, warm_s
                )
            except ProcessError as exc:
                LOG.error("router switch to %s/%s failed: %s", engine, model.id, exc)
                await self._recover_locked(
                    str(exc), failed=(engine, model.id), crash_recovery=crash_recovery
                )
                return
            self._model = model.id
            self._backoff.reset()
            self._lifecycle.move_to(NodeState.READY)
            return

        try:
            await self._stop_child_locked()
        except ProcessError as exc:
            self._stop_failed(exc)
            return
        if self._other_revert_pending(revert):
            self._lifecycle.move_to(NodeState.RELEASING)
            return
        try:
            await self._start_locked(engine, model, warm_s)
        except ProcessError as exc:
            LOG.error("activating %s/%s failed: %s", engine, model.id, exc)
            await self._recover_locked(
                str(exc), failed=(engine, model.id), crash_recovery=crash_recovery
            )
            return
        self._lifecycle.move_to(NodeState.READY)

    def _stop_failed(self, exc: ProcessError) -> None:
        """The old child may still run, so keep the holder and stop here in error."""
        LOG.error("stopping the engine failed: %s", exc)
        self._lifecycle.move_to(NodeState.ERROR)
        self._rearm_holder_after_failure()

    async def _load_router_model_locked(
        self, child: ManagedProcess, port: int, model_id: str, timeout_s: float
    ) -> None:
        """Ask a running llama-server router to load ``model_id`` and wait until it is loaded."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        base = LOCAL_BASE.format(port=port)
        remaining = max(0.1, deadline - loop.time())
        try:
            async with self._session.post(
                f"{base}/models/load",
                json={"model": model_id},
                timeout=aiohttp.ClientTimeout(total=remaining),
            ) as resp:
                if resp.status >= 400:
                    body = (await resp.text()).strip()
                    raise ProcessError(
                        f"router refused load of {model_id}: HTTP {resp.status} {body}".strip()
                    )
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            raise ProcessError(f"router load request failed for {model_id}: {exc}") from exc

        while True:
            if not child.is_running():
                raise ProcessError(f"router exited while loading {model_id}")
            payload = await fetch_json(self._session, f"{base}/models")
            state = _router_model_state(payload, model_id)
            if state == "loaded":
                return
            if state == "failed":
                raise ProcessError(f"router failed to load {model_id}")
            if loop.time() >= deadline:
                raise ProcessError(f"router did not load {model_id} within {timeout_s:g}s")
            await asyncio.sleep(POLL_S)

    async def _start_locked(self, engine_name: str, model: Model, warm_s: float) -> None:
        engine = self._config.managed_engine(engine_name).for_model(model.id, model.model_path)
        try:
            argv = build_argv(engine, model)
            port = engine.port
        except (LookupError, ValueError, AttributeError, TypeError) as exc:
            raise ProcessError(f"engine {engine_name} has a bad command template: {exc}") from exc
        if not argv:
            raise ProcessError(f"engine {engine_name} has no command configured")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + warm_s
        self._generation += 1
        child = ManagedProcess(argv, port=port, env=child_environment(self._config.token_env))
        self._child = child
        self._set_stage("load")
        await child.start()
        self._track_watcher(child, self._generation)
        self._set_stage("warmup")
        url = f"{LOCAL_BASE.format(port=port)}{engine.ready_path}"
        await child.wait_ready(url, max(0.1, deadline - loop.time()))
        if is_router_engine(engine):
            await self._load_router_model_locked(
                child, port, model.id, max(0.1, deadline - loop.time())
            )
        self._engine = engine_name
        self._model = model.id
        self._backoff.reset()

    def _clear_engine_locked(self) -> ManagedProcess | None:
        child, self._child = self._child, None
        self._engine = None
        self._model = None
        self._engine_slots = None
        self._foreign_in_flight = 0
        self._links.clear()
        return child

    async def _stop_child_locked(self) -> None:
        self._generation += 1
        child = self._clear_engine_locked()
        if child is None:
            return
        self._set_stage("unload")
        try:
            await child.stop()
        except ProcessError:
            self._child = child
            raise

    async def _recover_locked(
        self, reason: str, failed: tuple[str, str], *, crash_recovery: bool
    ) -> None:
        """After a failed activation, recover to the default model."""
        default = self._default_pair()
        model = self._catalog.find(*default)
        if (
            model is not None
            and failed != default
            and self._child is not None
            and self._child.is_running()
            and self._engine == default[0]
            and is_router_engine(self._config.managed_engine(default[0]))
        ):
            default_engine = self._config.managed_engine(default[0])
            try:
                await self._load_router_model_locked(
                    self._child,
                    default_engine.port,
                    model.id,
                    float(self._config.policy.cold_warmup_timeout_s),
                )
            except ProcessError as exc:
                LOG.error("%s; in-router default revert failed: %s", reason, exc)
            else:
                self._model = model.id
                self._backoff.reset()
                self._lifecycle.clear_holder()
                self._lifecycle.move_to(NodeState.READY)
                return
        try:
            await self._stop_child_locked()
        except ProcessError as exc:
            self._stop_failed(exc)
            return
        if model is None:
            self._lifecycle.clear_holder()
            self._lifecycle.move_to(NodeState.ERROR)
            return
        if failed == default:
            self._default_unavailable(crash_recovery)
            return
        try:
            await self._start_locked(
                default[0], model, float(self._config.policy.cold_warmup_timeout_s)
            )
        except ProcessError as exc:
            try:
                await self._stop_child_locked()
            except ProcessError as stop_exc:
                self._stop_failed(stop_exc)
                return
            LOG.error("%s; default revert failed: %s", reason, exc)
            self._default_unavailable(crash_recovery)
            return
        self._lifecycle.clear_holder()
        self._lifecycle.move_to(NodeState.READY)

    def _default_unavailable(self, crash_recovery: bool) -> None:
        """The default cannot start. Crash recovery drops the holder. Any other failure keeps it,
        re-arms its TTL, and leaves the node in error, so the expiry retries the default."""
        if crash_recovery:
            self._lifecycle.clear_holder()
        self._lifecycle.move_to(NodeState.ERROR)
        self._rearm_holder_after_failure()

    # ----- internals: crash supervision ------------------------------------------------

    def _track_watcher(self, child: ManagedProcess, generation: int) -> None:
        task: asyncio.Task[None] = asyncio.create_task(self._watch_child(child, generation))
        self._watchers.add(task)
        task.add_done_callback(self._watchers.discard)

    async def _watch_child(self, child: ManagedProcess, generation: int) -> None:
        """Mark an unexpected exit as an error, then restart the default after a backoff."""
        code = await child.wait_exit()
        failed_held_cleanup = False
        async with self._lock:
            if generation != self._generation:
                return
            LOG.error("engine process exited with code %s", code)
            self._generation += 1
            expected = self._generation
            self._clear_engine_locked()
            self._lifecycle.move_to(NodeState.ERROR)
            try:
                await child.cleanup_group()
            except ProcessError as exc:
                self._child = child
                self._stop_failed(exc)
                failed_held_cleanup = self._lifecycle.holder is not None
        if failed_held_cleanup:
            await self.refresh_catalog(announce_change=True)
            return
        await asyncio.sleep(self._backoff.next_delay())
        async with self._lock:
            if expected != self._generation or not self._lifecycle.in_state(NodeState.ERROR):
                return
            engine, model_id = self._default_pair()
            model = self._catalog.find(engine, model_id)
            if model is None:
                try:
                    await self._stop_child_locked()
                except ProcessError as exc:
                    self._stop_failed(exc)
                else:
                    self._lifecycle.clear_holder()
            else:
                await self._activate_locked(
                    engine,
                    model,
                    float(self._config.policy.cold_warmup_timeout_s),
                    crash_recovery=True,
                )
                if self._serving(engine, model_id):
                    self._lifecycle.clear_holder()
                if self._lifecycle.in_state(NodeState.READY) and self._other_revert_pending(None):
                    self._lifecycle.move_to(NodeState.RELEASING)
                self._clear_stage()
        await self.refresh_catalog(announce_change=True)
