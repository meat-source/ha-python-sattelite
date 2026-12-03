"""Shared PortAudio native-rate device settings."""
from typing import Literal

import sounddevice as sd

from satellite.config.settings import Device, device_id


def sample_rate(device: Device, direction: Literal["input", "output"]) -> int:
    return int(sd.query_devices(device_id(device), direction)["default_samplerate"])


def check_devices(input_device: Device, output_device: Device) -> None:
    sd.check_input_settings(device_id(input_device), channels=1, dtype="float32",
                            samplerate=sample_rate(input_device, "input"))
    sd.check_output_settings(device_id(output_device), channels=2, dtype="float32",
                             samplerate=sample_rate(output_device, "output"))
