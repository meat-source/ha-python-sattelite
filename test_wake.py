"""Regression tests for wake recognition and activation audio."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from satellite.audio.command_text import CommandTextProcessor
from satellite.audio.player import PortAudioPlayer
from satellite.audio.stt_vosk import Command, VoiceDecoder
from satellite.config.settings import ConfigManager
from satellite.core.events import EventBus
from satellite.core.state import State, StateMachine


class ScriptedRecognizer:
    def __init__(self, segments: dict[bytes, str], partials: dict[bytes, str] | None = None) -> None:
        self.segments = segments
        self.partials = partials or {}
        self.inputs: list[bytes] = []
        self.current = b""
        self.resets = 0

    def AcceptWaveform(self, data: bytes) -> bool:
        self.inputs.append(data)
        self.current = data
        return data in self.segments

    def Result(self) -> str:
        return json.dumps({"text": self.segments[self.current]})

    def PartialResult(self) -> str:
        return json.dumps({"partial": self.partials.get(self.current, "[unk]")})

    def Reset(self) -> None:
        self.current = b""
        self.resets += 1


class WakeTests(TestCase):
    def setUp(self) -> None:
        self.bus = EventBus()
        self.state = StateMachine(self.bus)
        self.commands: list[Command] = []
        self.bus.subscribe(Command, self.commands.append)

    def test_partial_wake_replays_bounded_history_and_submits_only_command(self) -> None:
        wake = ScriptedRecognizer({}, {b"wake": "[unk] жорик [unk]"})
        cmd = ScriptedRecognizer({b"prior": "выключи свет", b"end": "включи Жорик, свет!"})
        decoder = VoiceDecoder(wake, cmd, "жора, Жорик", self.bus, self.state, 3)
        for chunk in (b"old", b"prior", b"begin", b"wake"):
            decoder.feed(chunk, 1.0)
        self.assertEqual(cmd.inputs, [b"prior", b"begin", b"wake"])
        self.assertEqual(self.state.current, State.LISTENING)
        self.assertFalse(self.commands)
        decoder.feed(b"end", 2.0)
        self.assertEqual(self.commands, [Command("включи свет")])
        self.assertEqual(self.state.current, State.PROCESSING)
        self.assertTrue(self.state.transition(State.SPEAKING))
        decoder.feed(b"ignored", 3.0)
        self.assertEqual(cmd.inputs[-1], b"end")
        self.assertEqual(wake.inputs[-1], b"wake")
        self.assertEqual((wake.resets, cmd.resets), (2, 2))

    def test_final_wake_with_pause_and_timeout_without_input(self) -> None:
        wake = ScriptedRecognizer({b"wake": "жора"})
        cmd = ScriptedRecognizer({b"wake": "«Норов!»", b"later": "— включи шоры."})
        decoder = VoiceDecoder(wake, cmd, "жора", self.bus, self.state, 30)
        decoder.feed(b"wake", 1.0)
        self.assertEqual(self.state.current, State.LISTENING)
        self.assertFalse(self.commands)
        decoder.feed(b"later", 4.0)
        self.assertEqual(self.commands, [Command("включи шоры")])
        self.assertTrue(self.state.transition(State.IDLE))
        decoder.feed(b"wake", 10.0)
        decoder.expire(17.99)
        self.assertEqual(self.state.current, State.LISTENING)
        decoder.expire(18.0)
        self.assertEqual(self.state.current, State.IDLE)
        self.assertEqual(len(self.commands), 1)

    def test_wake_sound_config_and_mixer(self) -> None:
        def mix_once(player: PortAudioPlayer) -> np.ndarray:
            from satellite.audio.http_audio import PCM
            frames: PCM = np.zeros((4, 2), dtype=np.float32)
            player._mix(frames, len(frames), None, None)  # type: ignore[arg-type]
            return frames

        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            manager = ConfigManager(path)
            self.assertIsNone(manager.load().wake_sound_path)
            path.write_text(json.dumps({"wake_sound_path": "assets/beep.mp3"}), encoding="utf-8")
            settings = manager.load()
            sound = Path(directory) / "assets/beep.mp3"
            self.assertEqual(settings.wake_sound_path, sound)
            manager.save(settings)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["wake_sound_path"], "assets/beep.mp3")
            sound.parent.mkdir()
            sound.write_bytes(b"test cue")
            player = PortAudioPlayer("default", 0.5, self.bus, sound)
            with patch("satellite.audio.player.miniaudio.decode") as decode:
                decode.return_value.samples = [0.5] * 8
                player._load_wake_sound()
                decode.assert_called_once()
            self.assertTrue(self.state.transition(State.LISTENING))
            np.testing.assert_allclose(mix_once(player), 0.25)
            self.assertEqual(self.state.current, State.LISTENING)
            np.testing.assert_allclose(mix_once(player), 0)
            player.close()


    def test_missing_wake_sound_does_not_block_listening(self) -> None:
        with TemporaryDirectory() as directory:
            player = PortAudioPlayer("default", 0.5, self.bus, Path(directory) / "missing.mp3")
            with self.assertLogs("satellite.audio.player", level="WARNING") as captured:
                player._load_wake_sound()
            self.assertIn("Wake sound disabled", captured.output[0])
            self.assertTrue(self.state.transition(State.LISTENING))
            self.assertIsNone(player._cue)
            player.close()


class CommandTextTests(TestCase):
    def test_distorted_wake_in_any_position(self) -> None:
        processor = CommandTextProcessor("жора")
        for raw in ("норов включи музыку", "включи ижора музыку", "включи музыку норов",
                    "включи музыку жоры!"):
            with self.subTest(raw=raw):
                self.assertEqual(processor.process(raw), ("включи музыку", True))

    def test_global_best_and_multiword_alias(self) -> None:
        processor = CommandTextProcessor("жора, эй жорик")
        self.assertEqual(processor.process("норов включи жора музыку"), ("норов включи музыку", True))
        self.assertEqual(processor.process("включи эй жорек музыку"), ("включи музыку", True))

    def test_replacements_run_once_and_only_after_wake_removal(self) -> None:
        processor = CommandTextProcessor("жора")
        with patch.dict("satellite.audio.replacements.WORD_REPLACEMENTS", {"норов": "шум", "включи": "старт"}):
            self.assertEqual(processor.process("Вклечи   норов   Музыкау Алиса"),
                             ("включи музыку Алиса", True))
        self.assertEqual(processor.process("свет"), ("свет", False))
        self.assertEqual(processor.process("ижора"), ("", True))


if __name__ == "__main__":
    main()
