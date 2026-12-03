"""Interactive audio selection and calibration."""
from dataclasses import replace
from typing import Literal
import sys

import numpy as np
import questionary
import sounddevice as sd
from rich.console import Console
from rich.live import Live
from rich.progress import BarColumn, Progress, TextColumn

from satellite.audio.devices import sample_rate
from satellite.config.settings import ConfigManager, Device, Settings, device_id

console = Console()
Direction = Literal["input", "output"]


def choose_device(direction: Direction, current: Device) -> Device:
    apis = sd.query_hostapis()
    priorities = {"Windows WASAPI": 0, "Windows DirectSound": 1, "MME": 2, "Windows WDM-KS": 3}
    devices = [(i, str(d["name"]), str(apis[d["hostapi"]]["name"]))
               for i, d in enumerate(sd.query_devices()) if d[f"max_{direction}_channels"] > 0]
    if sys.platform == "win32":
        devices.sort(key=lambda item: priorities.get(item[2], 9))
        unique: list[tuple[int, str, str]] = []
        for item in devices:
            name = item[1].casefold().rstrip(") ")
            if not any(item[2] != api and (other.casefold().startswith(name) or
                       name.startswith(other.casefold().rstrip(") "))) for _, other, api in unique):
                unique.append(item)
        devices = unique
    choices = [questionary.Choice("Системное устройство (default)", value="default")]
    choices.extend(questionary.Choice(f"[{i}] {name} — {api}", value=i) for i, name, api in devices)
    default = next((choice for choice in choices if choice.value == current), choices[0])
    selected = questionary.select(f"Устройство ({direction})", choices=choices, default=default).ask()
    if selected is None:
        raise KeyboardInterrupt
    if selected == "default":
        return "default"
    if isinstance(selected, int):
        return selected
    raise ValueError("Invalid audio device selection")


def number(label: str, value: float, low: float, high: float) -> float:
    def validate(text: str) -> bool | str:
        try:
            if low <= float(text.replace(",", ".")) <= high:
                return True
        except ValueError:
            pass
        return f"Введите число от {low:g} до {high:g}"

    result = questionary.text(label, default=f"{value:g}", validate=validate).ask()
    if result is None:
        raise KeyboardInterrupt
    return float(result.replace(",", "."))


def vu_meter(settings: Settings) -> None:
    rate = sample_rate(settings.input_device, "input")
    progress = Progress(TextColumn("{task.description}"), BarColumn(), TextColumn("{task.completed:3.0f}%"))
    task = progress.add_task("RMS после усиления", total=100)
    console.print("Говорите нормальным голосом: измерение в течение 5 секунд.")
    with (sd.InputStream(device=device_id(settings.input_device), samplerate=rate,
                         channels=1, dtype="float32") as stream,
          Live(progress, console=console, refresh_per_second=12)):
        for _ in range(50):
            data, _overflow = stream.read(rate // 10)
            rms = float(np.sqrt(np.mean(np.clip(data * settings.mic_gain, -1, 1) ** 2)))
            progress.update(task, completed=rms * 100,
                            description=f"RMS {rms:.3f} | порог {settings.noise_threshold:g}")


def test_tone(settings: Settings) -> None:
    rate = sample_rate(settings.output_device, "output")
    t = np.arange(rate // 2, dtype=np.float32) / rate
    tone = np.sin(2 * np.pi * 440 * t) * settings.volume * 0.2
    tone *= np.minimum(1, np.minimum(t, t[-1] - t) / 0.02)
    with sd.OutputStream(device=device_id(settings.output_device), samplerate=rate,
                         channels=2, dtype="float32") as stream:
        stream.write(np.column_stack((tone, tone)).astype(np.float32))


def setup(manager: ConfigManager, settings: Settings) -> None:
    settings = replace(settings, input_device=choose_device("input", settings.input_device),
                       output_device=choose_device("output", settings.output_device))
    while True:
        settings = replace(settings, mic_gain=number("Усиление микрофона", settings.mic_gain, 0.01, 100),
                           noise_threshold=number("Порог RMS", settings.noise_threshold, 0, 1))
        vu_meter(settings)
        accepted = questionary.confirm("Принять настройки микрофона?").ask()
        if accepted is None:
            raise KeyboardInterrupt
        if accepted:
            break
    while True:
        settings = replace(settings, volume=number("Громкость (%)", settings.volume * 100, 0, 100) / 100)
        test_tone(settings)
        accepted = questionary.confirm("Принять громкость?").ask()
        if accepted is None:
            raise KeyboardInterrupt
        if accepted:
            break
    manager.save(settings)
    console.print(f"Настройки сохранены: {manager.path}", markup=False)
