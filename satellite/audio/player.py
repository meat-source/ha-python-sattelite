"""Single-device PCM mixer with independent voice and streaming music buses."""
from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import miniaudio
import numpy as np
import sounddevice as sd

from satellite.config.settings import Device, device_id
from satellite.core.events import EventBus
from satellite.core.state import State, StateChanged

from .devices import sample_rate
from .http_audio import PCM, decoded_stream
from .interfaces import AudioPlayer

log = logging.getLogger(__name__)


@dataclass
class Track:
    cancel: threading.Event = field(default_factory=threading.Event)
    blocks: queue.Queue[PCM] = field(default_factory=lambda: queue.Queue(maxsize=16))
    remainder: PCM | None = None
    paused: bool = False

    def mix(self, output: PCM, gain: float) -> None:
        offset = 0
        while offset < len(output):
            block = self.remainder
            if block is None:
                try:
                    block = self.blocks.get_nowait()
                except queue.Empty:
                    return
            length = min(len(output) - offset, len(block))
            output[offset:offset + length] += block[:length] * gain
            self.remainder = block[length:] if length < len(block) else None
            offset += length


class PortAudioPlayer(AudioPlayer):
    def __init__(self, device: Device, volume: float, bus: EventBus,
                 wake_sound_path: Path | None = None) -> None:
        self._device: Device = device
        self._volume = volume
        self._tts_volume = volume
        self._duck = 1.0
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._music: Track | None = None
        self._voice = Track()
        self._wake_sound_path = wake_sound_path
        self._wake_samples: PCM | None = None
        self._cue: Track | None = None
        self._voice_done = threading.Event()
        self._voice_produced = threading.Event()
        self._jobs: queue.Queue[tuple[str, Track]] = queue.Queue(maxsize=1)
        self._stream: sd.OutputStream | None = None
        self._worker = threading.Thread(target=self._download, name="music-source", daemon=True)
        self._rate = 0
        bus.subscribe(StateChanged, self._on_state)

    def start(self) -> None:
        self._rate = sample_rate(self._device, "output")
        self._load_wake_sound()
        stream = sd.OutputStream(device=device_id(self._device), samplerate=self._rate,
                                       channels=2, dtype="float32", blocksize=1024, callback=self._mix)
        self._stream = stream
        stream.start()
        self._worker.start()

    def _load_wake_sound(self) -> None:
        path = self._wake_sound_path
        if path is None:
            return
        try:
            audio = miniaudio.decode(path.read_bytes(), output_format=miniaudio.SampleFormat.FLOAT32,
                                     nchannels=2, sample_rate=self._rate)
            samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1, 2)
            if not len(samples):
                raise ValueError("Empty wake sound")
            self._wake_samples = samples
        except (OSError, ValueError, miniaudio.DecodeError) as exc:
            log.warning("Wake sound disabled: %s (%s)", path, exc)

    def _on_state(self, event: StateChanged) -> None:
        self._duck = 1.0 if event.current is State.IDLE else 0.15
        if (event.previous is State.IDLE and event.current is State.LISTENING
                and self._wake_samples is not None and not self._closed.is_set()):
            self._cue = Track(remainder=self._wake_samples)
            log.info("Playing wake sound: %s", self._wake_sound_path)
        elif event.current is State.SPEAKING:
            self._cue = None

    def _mix(self, output: PCM, _frames: int, _timing: Any, _status: sd.CallbackFlags) -> None:
        output.fill(0)
        music = self._music
        if music is not None and not music.paused and not music.cancel.is_set():
            music.mix(output, self._volume * self._duck)
        cue = self._cue
        if cue is not None:
            cue.mix(output, self._tts_volume)
        produced = self._voice_produced.is_set()
        self._voice.mix(output, self._tts_volume)
        np.clip(output, -1, 1, out=output)
        if produced and self._voice.remainder is None and self._voice.blocks.empty():
            self._voice_done.set()

    def play(self, url: str) -> None:
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Player is closed")
            if self._music is not None:
                self._music.cancel.set()
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                pass
            self._music = Track()
            self._jobs.put_nowait((url, self._music))

    def stop(self) -> None:
        with self._lock:
            if self._music is not None:
                self._music.cancel.set()
            self._music = None

    def pause(self) -> bool:
        with self._lock:
            if self._music is None:
                return False
            self._music.paused = not self._music.paused
            return self._music.paused

    def set_volume(self, level: float) -> None:
        self._volume = level

    def play_tts(self, data: bytes) -> None:
        if self._stream is None or self._closed.is_set():
            return
        audio = miniaudio.decode(data, output_format=miniaudio.SampleFormat.FLOAT32,
                                 nchannels=2, sample_rate=self._rate)
        samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1, 2)
        self._voice_produced.clear()
        self._voice_done.clear()
        for offset in range(0, len(samples), 1024):
            if not self._put(self._voice, samples[offset:offset + 1024]):
                return
        self._voice_produced.set()
        while not self._closed.is_set() and not self._voice_done.wait(0.1):
            if not self._stream.active:
                raise RuntimeError("Audio output stopped during TTS")
        latency = self._stream.latency
        output_latency = latency[-1] if isinstance(latency, tuple) else latency
        self._closed.wait(float(output_latency) + 0.12)

    def _put(self, track: Track, block: PCM) -> bool:
        while not self._closed.is_set() and not track.cancel.is_set():
            try:
                track.blocks.put(block, timeout=0.1)
                return True
            except queue.Full:
                if self._stream is not None and not self._stream.active:
                    raise RuntimeError("Audio output stopped")
        return False

    def _download(self) -> None:
        while not self._closed.is_set():
            try:
                url, track = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            if track.cancel.is_set():
                continue
            try:
                with_stream = decoded_stream(url, self._rate, track.cancel)
                try:
                    for block in with_stream:
                        if not self._put(track, block):
                            break
                finally:
                    with_stream.close()
                while not track.cancel.wait(0.05) and not self._closed.is_set():
                    if track.blocks.empty() and track.remainder is None:
                        break
            except Exception as exc:
                if not track.cancel.is_set():
                    log.warning("Music stream failed (%s)", type(exc).__name__)
            finally:
                with self._lock:
                    if self._music is track:
                        self._music = None

    def close(self) -> None:
        self._closed.set()
        self.stop()
        if self._worker.ident is not None:
            self._worker.join(timeout=1)
        if self._stream is not None:
            self._stream.close()
