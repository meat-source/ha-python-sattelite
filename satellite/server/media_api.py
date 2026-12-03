"""Authenticated local media API and lifecycle-managed Uvicorn worker."""
from __future__ import annotations

import ipaddress
import secrets
import socket
import threading
import time
from typing import Annotated, Protocol

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, HttpUrl


class MediaControls(Protocol):
    def play(self, url: str) -> None: ...
    def stop(self) -> None: ...
    def pause(self) -> bool: ...
    def set_volume(self, level: float) -> None: ...


class PlayRequest(BaseModel):
    url: HttpUrl


class VolumeRequest(BaseModel):
    level: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def create_app(player: MediaControls, token: str) -> FastAPI:
    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if token and not secrets.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid media API token", headers={"WWW-Authenticate": "Bearer"})

    app = FastAPI(dependencies=[Depends(authorize)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/play", status_code=202)
    def play(request: PlayRequest) -> dict[str, str]:
        if request.url.username is not None or request.url.password is not None:
            raise HTTPException(422, "Credentials in URL are not supported")
        player.play(str(request.url))
        return {"status": "accepted"}

    @app.post("/stop")
    def stop() -> dict[str, str]:
        player.stop()
        return {"status": "stopped"}

    @app.post("/pause")
    def pause() -> dict[str, bool]:
        return {"paused": player.pause()}

    @app.post("/volume")
    def volume(request: VolumeRequest) -> dict[str, float]:
        player.set_volume(request.level)
        return {"level": request.level}

    return app


class MediaServer:
    def __init__(self, player: MediaControls, host: str, port: int, token: str) -> None:
        address = ipaddress.ip_address(host)
        if not address.is_loopback and not token.strip():
            raise ValueError("Set MEDIA_API_TOKEN before binding outside loopback")
        self._socket = socket.socket(socket.AF_INET6 if address.version == 6 else socket.AF_INET,
                                     socket.SOCK_STREAM)
        try:
            self._socket.bind((host, port))
        except OSError:
            self._socket.close()
            raise
        self.port: int = self._socket.getsockname()[1]
        config = uvicorn.Config(create_app(player, token), log_level="warning", access_log=False,
                                timeout_graceful_shutdown=2)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]},
                                        name="media-api", daemon=True)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 4
        while self.running and time.monotonic() < deadline:
            if self._server.started:
                return
            time.sleep(0.02)
        raise RuntimeError("Media API failed to start")

    def close(self) -> None:
        self._server.should_exit = True
        if self._thread.ident is not None:
            self._thread.join(timeout=3)
        self._socket.close()
