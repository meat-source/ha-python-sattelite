"""Bounded microphone handoff and local Vosk recognition."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray
from vosk import KaldiRecognizer, Model

from satellite.config.settings import Settings, device_id, wake_aliases
from satellite.core.events import EventBus
from satellite.core.state import State, StateChanged, StateMachine

from .devices import sample_rate
from .interfaces import AudioInput

log = logging.getLogger(__name__)
COMMAND_TIMEOUT = 8.0
EDGE_PUNCTUATION = re.compile(r"^[\s\W_]+|[\s\W_]+$")


@dataclass(frozen=True)
class Command:
    text: str


def load_model(path: Path) -> Model:
    if not path.is_dir():
        raise FileNotFoundError(f"Vosk model directory not found: {path}")
    return Model(str(path))


def wake_pattern(wake_word: str) -> re.Pattern[str]:
    phrases = sorted(wake_aliases(wake_word), key=len, reverse=True)
    alternatives = [r"\s+".join(map(re.escape, phrase.split())) for phrase in phrases]
    return re.compile(rf"(?<!\w)(?:{'|'.join(alternatives)})(?!\w)", re.IGNORECASE)


def make_recognizers(model: Model, rate: int, wake_word: str) -> tuple[KaldiRecognizer, KaldiRecognizer]:
    aliases = wake_aliases(wake_word)
    for word in dict.fromkeys(word for alias in aliases for word in alias.split()):
        if model.vosk_model_find_word(word) < 0:
            log.warning("Wake word token %r is not in the Vosk vocabulary", word)
    grammar = json.dumps([*aliases, "[unk]"], ensure_ascii=False)
    return KaldiRecognizer(model, rate, grammar), KaldiRecognizer(model, rate)


class SpeechRecognizer(Protocol):
    def AcceptWaveform(self, data: bytes) -> bool | int: ...
    def Result(self) -> str: ...
    def PartialResult(self) -> str: ...
    def Reset(self) -> None: ...


class VoiceDecoder:
    """Route live PCM by state; replay recent PCM once on activation."""

    def __init__(self, wake_rec: SpeechRecognizer, cmd_rec: SpeechRecognizer, pattern: re.Pattern[str],
                 bus: EventBus, state: StateMachine, preroll_chunks: int) -> None:
        self._wake = wake_rec
        self._cmd = cmd_rec
        self._pattern = pattern
        self._bus = bus
        self._state = state
        self._preroll: deque[bytes] = deque(maxlen=preroll_chunks)
        self._deadline = 0.0

    def _reset(self) -> None:
        self._wake.Reset()
        self._cmd.Reset()
        self._preroll.clear()

    def expire(self, now: float) -> None:
        if self._state.current is State.LISTENING and now >= self._deadline:
            self._reset()
            if self._state.transition(State.IDLE):
                log.info("Listening timeout (%.0f seconds); returning to IDLE", COMMAND_TIMEOUT)

    def feed(self, pcm: bytes, now: float) -> None:
        self.expire(now)
        current = self._state.current
        if current is State.LISTENING:
            self._feed_command(pcm)
        elif current is State.IDLE:
            self._preroll.append(pcm)
            if self._wake.AcceptWaveform(pcm):
                text = json.loads(self._wake.Result()).get("text", "")
            else:
                text = json.loads(self._wake.PartialResult()).get("partial", "")
            for phrase in text.split("[unk]"):
                match = self._pattern.search(phrase)
                if match:
                    self._activate(match.group(), now)
                    break

    def _activate(self, alias: str, now: float) -> None:
        history = tuple(self._preroll)
        self._deadline = now + COMMAND_TIMEOUT
        if not self._state.transition(State.LISTENING):
            return
        log.info("Wake word detected: %r; listening for a command", alias)
        self._reset()
        wake_seen = False
        for pcm in history:
            # Do not submit completed utterances from before the wake word.
            done, matched = self._feed_command(pcm, require_wake=not wake_seen)
            if done:
                break
            wake_seen = wake_seen or matched

    def _feed_command(self, pcm: bytes, *, require_wake: bool = False) -> tuple[bool, bool]:
        if not self._cmd.AcceptWaveform(pcm):
            return False, False
        text = json.loads(self._cmd.Result()).get("text", "")
        match = self._pattern.search(text)
        if require_wake and match is None:
            return False, False
        if match:
            text = text[match.end():]
        text = EDGE_PUNCTUATION.sub("", text)
        if text and self._state.transition(State.PROCESSING):
            self._reset()
            log.info("Recognized command for Home Assistant: %r", text)
            self._bus.publish(Command(text))
            return True, match is not None
        return False, match is not None


class VoskRecognizer(AudioInput):
    def __init__(self, settings: Settings, bus: EventBus, state: StateMachine) -> None:
        self._settings = settings
        self._bus = bus
        self._state = state
        self._pattern = wake_pattern(settings.wake_word)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._muted = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: Exception | None = None
        self._frames: queue.Queue[NDArray[np.float32]] = queue.Queue(maxsize=16)
        bus.subscribe(StateChanged, self._on_state)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="vosk", daemon=True)
        self._thread.start()
        if not self._ready.wait(45):
            raise TimeoutError("Vosk initialization timed out")
        if self.error is not None:
            raise RuntimeError("Vosk input failed to start") from self.error

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _on_state(self, event: StateChanged) -> None:
        if event.current in (State.PROCESSING, State.SPEAKING):
            self._muted.set()
        elif event.current is State.IDLE and self._muted.is_set():
            while True:
                try:
                    self._frames.get_nowait()
                except queue.Empty:
                    break
            self._muted.clear()

    def _capture(self, data: NDArray[np.float32], _frames: int,
                 _timing: Any, _status: sd.CallbackFlags) -> None:
        if self._muted.is_set():
            return
        try:
            self._frames.put_nowait(data[:, 0].copy())
        except queue.Full:
            return

    def _run(self) -> None:
        try:
            model = load_model(self._settings.vosk_model_path)
            rate = sample_rate(self._settings.input_device, "input")
            wake_rec, cmd_rec = make_recognizers(model, rate, self._settings.wake_word)
            blocksize = rate // 20
            decoder = VoiceDecoder(wake_rec, cmd_rec, self._pattern, self._bus, self._state,
                                   preroll_chunks=round(1.5 * rate / blocksize))
            if self._stop.is_set():
                return
            with sd.InputStream(device=device_id(self._settings.input_device), channels=1,
                                dtype="float32", samplerate=rate, blocksize=blocksize,
                                callback=self._capture):
                self._ready.set()
                self._consume(decoder)
        except Exception as exc:
            self.error = exc
            log.exception("Vosk capture failed")
        finally:
            self._ready.set()

    def _consume(self, decoder: VoiceDecoder) -> None:
        last_rms_log = 0.0
        while not self._stop.is_set():
            try:
                chunk = self._frames.get(timeout=0.1)
            except queue.Empty:
                decoder.expire(time.monotonic())
                continue
            if self._muted.is_set():
                continue
            np.clip(chunk * self._settings.mic_gain, -1, 1, out=chunk)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            now = time.monotonic()
            if now - last_rms_log > 2.0:
                log.debug("Mic RMS: %.5f (threshold: %.5f)", rms, self._settings.noise_threshold)
                last_rms_log = now
            if rms < self._settings.noise_threshold:
                chunk.fill(0)
            decoder.feed((chunk * 32767).astype("<i2").tobytes(), now)
