"""Home Assistant Conversation and legacy TTS API client."""
from urllib.parse import urljoin

import httpx


class HomeAssistantClient:
    def __init__(self, url: str, token: str, platform: str,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._url = url.rstrip("/")
        self._auth = {"Authorization": f"Bearer {token}"}
        self._tts = platform
        self._client = httpx.Client(timeout=15, transport=transport, trust_env=False)

    def converse(self, text: str) -> str:
        response = self._client.post(f"{self._url}/api/conversation/process", headers=self._auth,
                                     json={"text": text, "language": "ru"})
        response.raise_for_status()
        speech = response.json()["response"]["speech"]["plain"]["speech"]
        if not isinstance(speech, str):
            raise ValueError("Home Assistant returned invalid conversation speech")
        return speech.strip()

    def synthesize(self, text: str) -> bytes:
        response = self._client.post(f"{self._url}/api/tts_get_url", headers=self._auth,
                                     json={"platform": self._tts, "message": text})
        response.raise_for_status()
        base = httpx.URL(self._url)
        url = httpx.URL(urljoin(f"{self._url}/", response.json()["url"]))
        if url.scheme not in {"http", "https"} or url.userinfo:
            raise ValueError("Invalid TTS audio URL")
        auth = self._auth if (url.scheme, url.host, url.port) == (base.scheme, base.host, base.port) else None
        chunks = bytearray()
        with self._client.stream("GET", url, headers=auth) as audio:
            audio.raise_for_status()
            for chunk in audio.iter_bytes(chunk_size=65536):
                chunks.extend(chunk)
                if len(chunks) > 8 * 1024 * 1024:
                    raise ValueError("TTS audio exceeds 8 MiB")
        return bytes(chunks)

    def close(self) -> None:
        self._client.close()
