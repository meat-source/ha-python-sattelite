"""Voice-session worker, isolated from the microphone thread."""
import logging
from queue import Empty, Queue
from threading import Event, Thread

from satellite.audio.interfaces import AudioPlayer
from satellite.audio.stt_vosk import Command

from .events import EventBus
from .ha_client import HomeAssistantClient
from .state import State, StateMachine

log = logging.getLogger(__name__)


class VoiceSession:
    def __init__(self, bus: EventBus, state: StateMachine,
                 ha: HomeAssistantClient, player: AudioPlayer) -> None:
        self._state = state
        self._ha = ha
        self._player = player
        self._pending: Queue[Command] = Queue()
        self._stop = Event()
        self._thread = Thread(target=self._run, name="voice-session", daemon=True)
        bus.subscribe(Command, self._pending.put_nowait)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    command = self._pending.get(timeout=0.2)
                except Empty:
                    continue
                try:
                    answer = self._ha.converse(command.text)
                    if answer and not self._stop.is_set():
                        audio = self._ha.synthesize(answer)
                        if not self._stop.is_set() and self._state.transition(State.SPEAKING):
                            self._player.play_tts(audio)
                except Exception:
                    if not self._stop.is_set():
                        log.exception("Failed to handle voice command")
                finally:
                    self._state.transition(State.IDLE)
        finally:
            self._ha.close()
