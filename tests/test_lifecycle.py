"""The node lifecycle's transition table and its holder.

Intent: the node's lifecycle is an explicit state machine. Its transition table has tests of its
own, a move the table does not list raises, and the holder is a value of a name and an expiry.
"""

from datetime import UTC, datetime, timedelta
from itertools import product

import pytest

from llm_home_lab_client import load_contract
from llm_home_lab_client.lifecycle import Holder, IllegalTransition, NodeLifecycle, NodeState

CONTRACT_STATES: list[str] = load_contract()["components"]["schemas"]["Status"]["properties"][
    "state"
]["enum"]

# Every move the supervisor made during a full run of the test suite before the lifecycle existed,
# recorded by tracing each state change.
ALLOWED = {
    ("idle", "switching"),
    ("idle", "error"),
    ("draining", "draining"),
    ("draining", "switching"),
    ("draining", "ready"),
    ("draining", "vacant"),
    ("draining", "releasing"),
    ("draining", "error"),
    ("switching", "ready"),
    ("switching", "releasing"),
    ("switching", "error"),
    ("ready", "draining"),
    ("ready", "releasing"),
    ("ready", "error"),
    ("vacant", "draining"),
    ("vacant", "releasing"),
    ("releasing", "releasing"),
    ("releasing", "draining"),
    ("releasing", "ready"),
    ("releasing", "error"),
    ("error", "error"),
    ("error", "draining"),
    ("error", "switching"),
    ("error", "releasing"),
}
NOT_ALLOWED = sorted(set(product(CONTRACT_STATES, CONTRACT_STATES)) - ALLOWED)

# The moves that bring a new lifecycle to each state the way a node gets there: by boot, a
# switch, a vacate or a release.
PATH_FROM_BOOT = {
    "idle": (),
    "switching": ("switching",),
    "ready": ("switching", "ready"),
    "draining": ("switching", "ready", "draining"),
    "vacant": ("switching", "ready", "draining", "vacant"),
    "releasing": ("switching", "ready", "releasing"),
    "error": ("error",),
}


def _lifecycle_in(state: str) -> NodeLifecycle:
    lifecycle = NodeLifecycle()
    for step in PATH_FROM_BOOT[state]:
        lifecycle.move_to(NodeState(step))
    return lifecycle


def test_the_lifecycle_states_are_the_contract_states() -> None:
    assert sorted(NodeState) == sorted(CONTRACT_STATES)


@pytest.mark.parametrize(("source", "target"), sorted(ALLOWED))
def test_the_node_makes_each_move_the_table_lists(source: str, target: str) -> None:
    lifecycle = _lifecycle_in(source)

    lifecycle.move_to(NodeState(target))

    assert lifecycle.state == target


@pytest.mark.parametrize(("source", "target"), NOT_ALLOWED)
def test_any_other_move_raises_and_leaves_the_state_as_it_was(source: str, target: str) -> None:
    lifecycle = _lifecycle_in(source)

    with pytest.raises(IllegalTransition):
        lifecycle.move_to(NodeState(target))

    assert lifecycle.state == source


def test_a_holder_expires_once_its_armed_time_comes_and_never_while_unarmed() -> None:
    until = datetime(2026, 12, 9, 12, 3, tzinfo=UTC)
    armed = Holder("lab-gateway", until)
    unarmed = Holder("lab-gateway")

    readings = (
        armed.expired(until - timedelta(seconds=1)),
        armed.expired(until),
        unarmed.expired(until + timedelta(days=365)),
    )

    assert readings == (False, True, False)
