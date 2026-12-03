"""Finite smoke tests without a live HA connection."""
import logging
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

import httpx

from satellite.audio.devices import check_devices, sample_rate
from satellite.audio.stt_vosk import load_model, make_recognizers, wake_pattern
from satellite.config.settings import Settings, device_id, wake_aliases
from satellite.core.events import EventBus
from satellite.core.ha_client import HomeAssistantClient
from satellite.core.state import State, StateMachine

from satellite.server.media_api import MediaServer

log = logging.getLogger(__name__)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def test_ha() -> None:
    def mock(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/conversation/process":
            require(request.headers["authorization"] == "Bearer test", "Conversation auth missing")
            return httpx.Response(200, json={"response": {"speech": {"plain": {"speech": "Да"}}}})
        if request.url.path == "/api/tts_get_url":
            return httpx.Response(200, json={"url": "/audio.mp3"})
        require(request.url.path == "/audio.mp3", "Unexpected TTS audio URL")
        return httpx.Response(200, content=b"audio")

    ha = HomeAssistantClient("http://ha.invalid", "test", "google_translate", httpx.MockTransport(mock))
    try:
        require(ha.converse("Свет") == "Да", "Invalid Conversation speech")
        require(ha.synthesize("Да") == b"audio", "Invalid TTS response")
    finally:
        ha.close()


@dataclass
class TestPlayer:
    url: str = ""
    paused: bool = False
    volume: float = 1.0

    def play(self, url: str) -> None:
        self.url = url

    def stop(self) -> None:
        self.url = ""

    def pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def set_volume(self, level: float) -> None:
        self.volume = level


def test_api() -> None:
    player = TestPlayer()
    server = MediaServer(player, "127.0.0.1", 0, "self-test")
    try:
        server.start()
        with httpx.Client(base_url=f"http://127.0.0.1:{server.port}", timeout=3,
                          trust_env=False) as client:
            require(client.post("/stop").status_code == 401, "Missing auth accepted")
            client.headers["Authorization"] = "Bearer self-test"
            require(client.post("/volume", json={"level": 2}).status_code == 422, "Invalid volume accepted")
            require(client.post("/volume", json={"level": 0.5}).json()["level"] == player.volume == 0.5,
                    "Volume update failed")
            url = "https://example.invalid/music.mp3"
            require(client.post("/play", json={"url": url}).status_code == 202 and player.url == url,
                    "Play request failed")
            require(client.post("/pause").json()["paused"] is True, "Pause failed")
            require(client.post("/pause").json()["paused"] is False, "Resume failed")
            require(client.post("/stop").status_code == 200 and not player.url, "Stop failed")
    finally:
        server.close()
    require(not server.running, "HTTP server did not stop")
    log.info("Media API: all four endpoints passed on loopback")


def test_audio(settings: Settings) -> None:
    check_devices(settings.input_device, settings.output_device)
    input_rate = sample_rate(settings.input_device, "input")
    output_rate = sample_rate(settings.output_device, "output")
    with (sd.InputStream(device=device_id(settings.input_device), channels=1, samplerate=input_rate,
                         dtype="float32") as mic,
          sd.OutputStream(device=device_id(settings.output_device), channels=2, samplerate=output_rate,
                          dtype="float32") as speaker):
        mic.read(input_rate // 20)
        speaker.write(np.zeros((output_rate // 20, 2), dtype=np.float32))
    log.info("Audio: microphone and speaker streams opened and transferred PCM")


def self_test(settings: Settings) -> None:
    test_ha()
    state = StateMachine(EventBus())
    for target in (State.LISTENING, State.PROCESSING, State.SPEAKING, State.IDLE):
        require(state.transition(target), "Invalid state transition")
    pattern = wake_pattern(settings.wake_word)
    for alias in wake_aliases(settings.wake_word):
        require(pattern.search(f"before {alias.upper()} text") is not None, "Wake alias did not match")
    log.info("Configuration, state machine, wake word and mocked Conversation/TTS passed")
    test_api()
    test_audio(settings)
    model = load_model(settings.vosk_model_path)
    rate = sample_rate(settings.input_device, "input")
    for recognizer in make_recognizers(model, rate, settings.wake_word):
        recognizer.AcceptWaveform(bytes((rate // 10) * 2))
    log.info("Self-test passed, including native Vosk initialization")
