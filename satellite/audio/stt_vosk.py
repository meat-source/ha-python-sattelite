"""Bounded microphone handoff and local Vosk recognition."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray
from vosk import KaldiRecognizer, Model

from satellite.config.settings import Settings, device_id
from satellite.core.events import EventBus
from satellite.core.state import State, StateMachine

from .devices import sample_rate
from .interfaces import AudioInput

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Command:
    text: str


def load_model(path: Path) -> Model:
    if not path.is_dir():
        raise FileNotFoundError(f"Vosk model directory not found: {path}")
    return Model(str(path))


def wake_pattern(wake_word: str) -> re.Pattern[str]:
    words = r"\s+".join(map(re.escape, wake_word.split()))
    return re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)


class VoskRecognizer(AudioInput):
    def __init__(self, settings: Settings, bus: EventBus, state: StateMachine) -> None:
        self._settings = settings
        self._bus = bus
        self._state = state
        self._pattern = wake_pattern(settings.wake_word)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: Exception | None = None
        self._frames: queue.Queue[NDArray[np.float32]] = queue.Queue(maxsize=16)
        self._deadline = 0.0
        self._wake_in_segment = False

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

    def _capture(self, data: NDArray[np.float32], _frames: int,
                 _timing: Any, _status: sd.CallbackFlags) -> None:
        try:
            self._frames.put_nowait(data[:, 0].copy())
        except queue.Full:
            return

    def _run(self) -> None:
        try:
            model = load_model(self._settings.vosk_model_path)
            rate = sample_rate(self._settings.input_device, "input")
            recognizer = KaldiRecognizer(model, rate)
            if self._stop.is_set():
                return
            with sd.InputStream(device=device_id(self._settings.input_device), channels=1,
                                dtype="float32", samplerate=rate, blocksize=rate // 20,
                                callback=self._capture):
                self._ready.set()
                self._consume(recognizer)
        except Exception as exc:
            self.error = exc
            log.exception("Vosk capture failed")
        finally:
            self._ready.set()

    def _consume(self, recognizer: KaldiRecognizer) -> None:
        muted = False
        last_rms_log = 0.0
        while not self._stop.is_set():
            try:
                chunk = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            current = self._state.current
            if current in (State.PROCESSING, State.SPEAKING):
                if not muted:
                    recognizer.Reset()
                muted = True
                continue
            muted = False
            if current is State.LISTENING and time.monotonic() > self._deadline:
                log.debug("Listening timeout, returning to IDLE")
                self._state.transition(State.IDLE)
                self._wake_in_segment = False
                recognizer.Reset()

            np.clip(chunk * self._settings.mic_gain, -1, 1, out=chunk)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            now = time.monotonic()
            if now - last_rms_log > 2.0:
                log.debug("Mic RMS: %.5f (threshold: %.5f)", rms, self._settings.noise_threshold)
                last_rms_log = now

            if rms < self._settings.noise_threshold:
                chunk.fill(0)
            final = recognizer.AcceptWaveform((chunk * 32767).astype("<i2").tobytes())
            if final:
                res_text = json.loads(recognizer.Result()).get("text", "")
                if res_text:
                    log.debug("Vosk FINAL: %r", res_text)
                self._handle(res_text, final=True)
                self._wake_in_segment = False
            elif self._state.current is State.IDLE:
                part_text = json.loads(recognizer.PartialResult()).get("partial", "")
                if part_text:
                    log.debug("Vosk PARTIAL: %r", part_text)
                self._handle(part_text, final=False)


    def _handle(self, text: str, *, final: bool) -> None:
        match = self._pattern.search(text)
        if match:
            if self._state.transition(State.LISTENING):
                self._deadline = time.monotonic() + 8
            self._wake_in_segment = True
            text = text[match.end():]
        elif self._wake_in_segment or self._state.current is not State.LISTENING:
            return
        text = text.strip(" ,.!?:;-—")
        if final and text and self._state.transition(State.PROCESSING):
            self._bus.publish(Command(text))
