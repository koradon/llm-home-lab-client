"""The node's lifecycle: its state, the moves allowed between states, and who holds it.

The states are the contract's ``NodeStatus.state`` values. ``TRANSITIONS`` lists every move the
supervisor makes; ``NodeLifecycle.move_to`` refuses any other move with ``IllegalTransition``,
so a supervisor bug surfaces as an error instead of a node in a state it cannot leave.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType


class NodeState(StrEnum):
    IDLE = "idle"
    DRAINING = "draining"
    SWITCHING = "switching"
    READY = "ready"
    VACANT = "vacant"
    RELEASING = "releasing"
    ERROR = "error"


# A release or a holder's expiry starts a revert synchronously, between any two steps of a running
# move, so RELEASING is reachable from every state that can have a holder. A crashed engine moves
# the node to ERROR from any state an engine runs in.
TRANSITIONS: Mapping[NodeState, frozenset[NodeState]] = MappingProxyType(
    {
        # Boot starts the default engine, or stops in error when the default is not in the catalog.
        NodeState.IDLE: frozenset({NodeState.SWITCHING, NodeState.ERROR}),
        # DRAINING repeats: a switch or vacate enters it when accepted and again when its queued
        # drain starts under the lock.
        NodeState.DRAINING: frozenset(
            {
                NodeState.DRAINING,
                NodeState.SWITCHING,
                NodeState.READY,
                NodeState.VACANT,
                NodeState.RELEASING,
                NodeState.ERROR,
            }
        ),
        NodeState.SWITCHING: frozenset({NodeState.READY, NodeState.RELEASING, NodeState.ERROR}),
        NodeState.READY: frozenset({NodeState.DRAINING, NodeState.RELEASING, NodeState.ERROR}),
        NodeState.VACANT: frozenset({NodeState.DRAINING, NodeState.RELEASING}),
        # RELEASING repeats: a move queued behind a pending revert yields to it. READY follows when
        # the revert finds the default already serving, or when an activation the release
        # interrupted completes; the node then moves back to RELEASING until the revert runs.
        NodeState.RELEASING: frozenset(
            {NodeState.RELEASING, NodeState.DRAINING, NodeState.READY, NodeState.ERROR}
        ),
        # ERROR repeats when another stop or start fails. The holder of a node in error may switch
        # or vacate it, and a crash restart activates the default.
        NodeState.ERROR: frozenset(
            {NodeState.ERROR, NodeState.DRAINING, NodeState.SWITCHING, NodeState.RELEASING}
        ),
    }
)


class IllegalTransition(RuntimeError):
    """A lifecycle change the transition table or the holder rule does not allow.

    It marks a bug in the supervisor, never a refused request: requests are refused with
    ``NodeError`` before any change.
    """


@dataclass(frozen=True)
class Holder:
    """Who holds the node, and until when.

    ``expires_at`` is None while the TTL is not armed: until a switch or vacate completes, and while
    a revert to the default runs.
    """

    name: str
    expires_at: datetime | None = None

    def armed(self, until: datetime) -> Holder:
        return replace(self, expires_at=until)

    def disarmed(self) -> Holder:
        return replace(self, expires_at=None)

    def expired(self, now: datetime) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class NodeLifecycle:
    """The node's state and its holder. Every change goes through the transition table."""

    def __init__(self) -> None:
        self._state = NodeState.IDLE
        self._holder: Holder | None = None

    @property
    def state(self) -> NodeState:
        return self._state

    @property
    def holder(self) -> Holder | None:
        return self._holder

    def in_state(self, state: NodeState) -> bool:
        # A call, unlike ``lifecycle.state is state``, which mypy keeps narrowed across an await
        # even though the state changes during one.
        return self._state is state

    def move_to(self, target: NodeState) -> None:
        if target not in TRANSITIONS[self._state]:
            raise IllegalTransition(f"node cannot move from {self._state} to {target}")
        self._state = target

    def hold(self, name: str) -> None:
        """Give the node to ``name`` with its TTL not armed yet."""
        self._holder = Holder(name)

    def arm(self, until: datetime) -> None:
        if self._holder is None:
            raise IllegalTransition("node has no holder whose TTL could be armed")
        self._holder = self._holder.armed(until)

    def disarm(self) -> None:
        if self._holder is not None:
            self._holder = self._holder.disarmed()

    def clear_holder(self) -> None:
        self._holder = None

    def held_by(self, name: str) -> bool:
        return self._holder is not None and self._holder.name == name
