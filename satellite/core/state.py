"""Atomic state transitions for voice sessions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from threading import RLock

from .events import EventBus


class State(Enum):
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()


@dataclass(frozen=True)
class StateChanged:
    previous: State
    current: State


class StateMachine:
    _allowed = {
        State.IDLE: {State.LISTENING},
        State.LISTENING: {State.IDLE, State.PROCESSING},
        State.PROCESSING: {State.IDLE, State.SPEAKING},
        State.SPEAKING: {State.IDLE},
    }

    def __init__(self, bus: EventBus) -> None:
        self._state = State.IDLE
        self._lock = RLock()
        self._bus = bus

    @property
    def current(self) -> State:
        with self._lock:
            return self._state

    def transition(self, target: State) -> bool:
        with self._lock:
            if target not in self._allowed[self._state]:
                return False
            previous, self._state = self._state, target
            self._bus.publish(StateChanged(previous, target))
            return True
