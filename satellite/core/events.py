"""Synchronous observer bus; handlers must hand off blocking tasks."""
from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from threading import Lock
from typing import TypeVar, cast

Event = TypeVar("Event")
log = logging.getLogger(__name__)


class EventBus:
    def __init__(self) -> None:
        self._lock = Lock()
        self._handlers: dict[type[object], list[Callable[[object], None]]] = defaultdict(list)

    def subscribe(self, kind: type[Event], handler: Callable[[Event], None]) -> None:
        with self._lock:
            self._handlers[kind].append(cast(Callable[[object], None], handler))

    def publish(self, event: object) -> None:
        with self._lock:
            handlers = tuple(self._handlers.get(type(event), ()))
        for handler in handlers:
            try:
                handler(event)
            except Exception:
                log.exception("Event handler failed for %s", type(event).__name__)
