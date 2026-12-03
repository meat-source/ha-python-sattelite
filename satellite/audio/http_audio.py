"""Incremental decoding of direct HTTP audio sources."""
from collections.abc import Generator, Iterator
from typing import TypeAlias
from pathlib import PurePosixPath
from threading import Event

import httpx
import miniaudio
import numpy as np
from numpy.typing import NDArray

PCM: TypeAlias = NDArray[np.float32]
FORMATS = {
    "audio/mpeg": miniaudio.FileFormat.MP3, "audio/mp3": miniaudio.FileFormat.MP3,
    "audio/ogg": miniaudio.FileFormat.VORBIS, "application/ogg": miniaudio.FileFormat.VORBIS,
    "audio/wav": miniaudio.FileFormat.WAV, "audio/x-wav": miniaudio.FileFormat.WAV,
    "audio/flac": miniaudio.FileFormat.FLAC,
}


class HTTPSource(miniaudio.StreamableSource):
    def __init__(self, chunks: Iterator[bytes], cancel: Event) -> None:
        self._chunks = chunks
        self._cancel = cancel
        self._buffer = bytearray()

    def read(self, num_bytes: int) -> bytes:
        while len(self._buffer) < num_bytes and not self._cancel.is_set():
            chunk = next(self._chunks, None)
            if chunk is None:
                break
            self._buffer.extend(chunk)
        if self._cancel.is_set():
            return b""
        data = bytes(self._buffer[:num_bytes])
        del self._buffer[:num_bytes]
        return data


def decoded_stream(url: str, rate: int, cancel: Event) -> Generator[PCM, None, None]:
    suffixes = {".mp3": miniaudio.FileFormat.MP3, ".ogg": miniaudio.FileFormat.VORBIS,
                ".wav": miniaudio.FileFormat.WAV, ".flac": miniaudio.FileFormat.FLAC}
    with httpx.Client(timeout=5, follow_redirects=True, max_redirects=5, trust_env=False) as client:
        with client.stream("GET", url, headers={"Icy-MetaData": "0", "Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            suffix = PurePosixPath(response.url.path).suffix.lower()
            encoding = FORMATS.get(mime, suffixes.get(suffix, miniaudio.FileFormat.UNKNOWN))
            with HTTPSource(response.iter_bytes(), cancel) as source:
                decoder = miniaudio.stream_any(source, source_format=encoding, nchannels=2,
                                               sample_rate=rate, frames_to_read=1024,
                                               output_format=miniaudio.SampleFormat.FLOAT32)
                try:
                    for samples in decoder:
                        if cancel.is_set():
                            break
                        yield np.frombuffer(samples, dtype=np.float32).reshape(-1, 2)
                    if source.error_in_readcallback is not None:
                        raise source.error_in_readcallback
                finally:
                    decoder.close()
