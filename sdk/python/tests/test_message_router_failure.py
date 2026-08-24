"""Read behavior of :class:`MessageRouter` once the transport has failed.

``fail_all`` appends the transport failure to every queue it knows about so that
callers already blocked on one are woken. Callers that arrive later still have to
be told, which is what these tests pin down: whatever already arrived stays
readable, and the read after that raises instead of waiting for a reader thread
that has exited.
"""

from __future__ import annotations

import threading
from typing import Callable

import pytest

from openai_codex._message_router import MessageRouter
from openai_codex.errors import TransportClosedError
from openai_codex.models import Notification, UnknownNotification

# Long enough that a busy CI machine will not trip it, short enough that a
# regression fails the suite instead of hanging it.
_READ_DEADLINE_S = 5.0


def _turn_notification(turn_id: str, method: str = "turn/delta") -> Notification:
    """Build a routable notification carrying only the ids the router reads."""
    return Notification(
        method=method,
        payload=UnknownNotification(params={"turnId": turn_id}),
    )


def _read_outcome(read: Callable[[], object]) -> BaseException:
    """Return the exception ``read`` raises, failing the test if it blocks.

    A bare ``pytest.raises`` would hang the whole suite if a read ever goes back
    to waiting on a queue the transport can no longer fill, so the read runs on a
    worker thread with a deadline.
    """
    raised: list[BaseException] = []

    def run() -> None:
        try:
            read()
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller
            raised.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=_READ_DEADLINE_S)

    assert not worker.is_alive(), (
        "read blocked after the transport failed instead of reporting the failure"
    )
    assert raised, "read returned a notification after the transport failed"
    return raised[0]


def test_notifications_that_already_arrived_stay_readable() -> None:
    """A failed transport must not discard events the reader already delivered.

    ``fail_all`` appends the failure rather than replacing the queue contents, so
    a consumer drains the real events first and only then learns the transport is
    gone.
    """
    router = MessageRouter()
    router.register_turn("turn-1")
    delivered = _turn_notification("turn-1")
    router.route_notification(delivered)
    failure = TransportClosedError("transport closed")

    router.fail_all(failure)

    assert router.next_turn_notification("turn-1") is delivered
    assert _read_outcome(lambda: router.next_turn_notification("turn-1")) is failure


def test_every_registered_waiter_learns_about_the_failure() -> None:
    """The failure reaches each queue, including the global one."""
    router = MessageRouter()
    waiter = router.create_response_waiter("request-1")
    router.register_login("login-1")
    router.register_turn("turn-1")
    failure = TransportClosedError("transport closed")

    router.fail_all(failure)

    assert waiter.get_nowait() is failure
    assert _read_outcome(lambda: router.next_turn_notification("turn-1")) is failure
    assert _read_outcome(router.next_global_notification) is failure


def test_repeated_reads_after_failure_keep_reporting_it() -> None:
    """Reads stay non-blocking however many times they are repeated.

    The first read drains the single failure item ``fail_all`` enqueued. Nothing
    is ever enqueued again because the reader thread has exited, so every later
    read has to raise rather than wait.
    """
    router = MessageRouter()
    router.register_turn("turn-1")
    failure = TransportClosedError("transport closed")
    router.fail_all(failure)

    reads: tuple[Callable[[], object], ...] = (
        lambda: router.next_turn_notification("turn-1"),
        router.next_global_notification,
    )
    for read in reads:
        for _ in range(3):
            assert _read_outcome(read) is failure


def test_a_turn_registered_after_the_failure_does_not_wait() -> None:
    """Late registration cannot revive a transport that is already gone."""
    router = MessageRouter()
    failure = TransportClosedError("transport closed")
    router.fail_all(failure)

    router.register_turn("turn-late")

    assert _read_outcome(lambda: router.next_turn_notification("turn-late")) is failure


def test_unknown_routes_still_report_a_caller_mistake() -> None:
    """Before any failure, an unregistered id is a programming error."""
    router = MessageRouter()

    with pytest.raises(RuntimeError, match="not registered"):
        router.next_turn_notification("turn-missing")
    with pytest.raises(RuntimeError, match="not registered"):
        router.next_login_notification("login-missing")
