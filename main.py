"""Home Assistant voice satellite entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from time import sleep

from satellite.audio.player import PortAudioPlayer
from satellite.audio.stt_vosk import VoskRecognizer
from satellite.cli.setup_menu import setup
from satellite.config.settings import ConfigManager, ROOT, Settings, with_environment
from satellite.core.events import EventBus
from satellite.core.ha_client import HomeAssistantClient
from satellite.core.session import VoiceSession
from satellite.core.state import StateMachine
from satellite.self_test import self_test
from satellite.server.media_api import MediaServer

log = logging.getLogger(__name__)


def run(settings: Settings) -> None:
    if not settings.ha_token.strip():
        raise ValueError("Set HA_TOKEN or ha_token before running the satellite")
    bus = EventBus()
    state = StateMachine(bus)
    player = PortAudioPlayer(settings.output_device, settings.volume, bus, settings.wake_sound_path)
    recognizer = VoskRecognizer(settings, bus, state)
    ha = HomeAssistantClient(settings.ha_url, settings.ha_token, settings.tts_platform)
    session = VoiceSession(bus, state, ha, player)
    server = None
    session_started = False
    try:
        player.start()
        session.start()
        session_started = True
        recognizer.start()
        server = MediaServer(player, settings.server_host, settings.server_port, settings.media_api_token)
        server.start()
        log.info("Satellite ready; media API on %s:%s", settings.server_host, server.port)
        while recognizer.error is None and server.running:
            sleep(0.25)
        raise RuntimeError("A satellite worker stopped") from recognizer.error
    finally:
        if server is not None:
            server.close()
        recognizer.close()
        player.close()
        if session_started:
            session.close()
        else:
            ha.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--setup", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Enable diagnostic logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.DEBUG if args.debug else logging.WARNING)
    try:
        manager = ConfigManager(args.config)
        settings = manager.load()
        if args.setup:
            setup(manager, settings)
        elif args.self_test:
            self_test(settings)
        else:
            run(with_environment(settings))
    except KeyboardInterrupt:
        return 0
    except Exception:
        log.exception("Satellite failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
