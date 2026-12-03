"""Application-owned audio contracts."""
from abc import ABC, abstractmethod


class AudioInput(ABC):
    @abstractmethod
    def start(self) -> None:
        """Start capture and recognition."""

    @abstractmethod
    def close(self) -> None:
        """Stop capture."""


class AudioPlayer(ABC):
    @abstractmethod
    def play_tts(self, data: bytes) -> None:
        """Play encoded speech synchronously."""

    @abstractmethod
    def close(self) -> None:
        """Release audio resources."""
