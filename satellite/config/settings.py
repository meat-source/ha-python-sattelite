"""Validated, atomic JSON configuration."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import urlsplit

Device = int | Literal["default"]
ROOT = Path(__file__).resolve().parents[2]


def device_id(value: Device) -> int | None:
    return value if isinstance(value, int) else None


def wake_aliases(value: str) -> tuple[str, ...]:
    aliases = tuple(dict.fromkeys(phrase for item in value.split(",")
                                  if (phrase := " ".join(item.lower().split()))))
    if not aliases or any("[unk]" in alias for alias in aliases):
        raise ValueError("wake_word must contain at least one phrase and must not contain [unk]")
    return aliases


@dataclass(frozen=True)
class Settings:
    ha_url: str
    ha_token: str
    wake_word: str
    vosk_model_path: Path
    tts_platform: str
    input_device: Device
    output_device: Device
    mic_gain: float
    noise_threshold: float
    volume: float
    server_port: int
    server_host: str
    media_api_token: str
    wake_sound_path: Path | None = None

    def __post_init__(self) -> None:
        url = urlsplit(self.ha_url)
        if (url.scheme not in {"http", "https"} or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ValueError("ha_url must be an HTTP(S) base URL without credentials")
        _ = url.port  # validate an explicit port
        wake_aliases(self.wake_word)
        if not self.tts_platform.strip():
            raise ValueError("tts_platform must not be empty")
        for value in (self.input_device, self.output_device):
            if value != "default" and (type(value) is not int or value < 0):
                raise ValueError("audio device must be 'default' or a nonnegative integer")
        for name, low, high in (("mic_gain", 0.01, 100), ("noise_threshold", 0, 1), ("volume", 0, 1)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if type(self.server_port) is not int or not 1 <= self.server_port <= 65535:
            raise ValueError("server_port must be between 1 and 65535")
        if not self.server_host.strip():
            raise ValueError("server_host must not be empty")


class ConfigManager:
    def __init__(self, path: Path = ROOT / "config.json") -> None:
        self.path = path.resolve()
        self.template = Path(__file__).with_name("config.example.json")

    def load(self) -> Settings:
        defaults = json.loads(self.template.read_text(encoding="utf-8"))
        if not self.path.exists():
            self._write(defaults)
        values = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("config.json must contain an object")
        merged = {**defaults, **values}
        for name in ("ha_url", "ha_token", "wake_word", "vosk_model_path", "tts_platform",
                     "server_host", "media_api_token", "wake_sound_path"):
            if not isinstance(merged[name], str):
                raise ValueError(f"{name} must be a string")
        merged["vosk_model_path"] = self.path.parent / Path(merged["vosk_model_path"])
        sound = merged["wake_sound_path"].strip()
        merged["wake_sound_path"] = self.path.parent / Path(sound) if sound else None
        return Settings(**merged)

    def save(self, settings: Settings) -> None:
        values = asdict(settings)
        for name, path in (("vosk_model_path", settings.vosk_model_path),
                           ("wake_sound_path", settings.wake_sound_path)):
            if path is None:
                values[name] = ""
            else:
                values[name] = (path.relative_to(self.path.parent).as_posix()
                                if path.is_relative_to(self.path.parent) else path.as_posix())
        self._write(values)

    def _write(self, values: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                delete=False) as temporary:
            name = Path(temporary.name)
            try:
                json.dump(values, temporary, indent=2, ensure_ascii=False, allow_nan=False)
                temporary.write("\n")
            except Exception:
                temporary.close()
                name.unlink(missing_ok=True)
                raise
        try:
            os.replace(name, self.path)
        finally:
            name.unlink(missing_ok=True)


def with_environment(settings: Settings) -> Settings:
    return replace(settings, ha_token=os.getenv("HA_TOKEN", settings.ha_token),
                   media_api_token=os.getenv("MEDIA_API_TOKEN", settings.media_api_token))
