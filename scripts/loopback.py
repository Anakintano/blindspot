"""Serve the local app on an unused loopback port for HTTP and browser checks."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from blindspot.api import create_app
from blindspot.storage import Store


@contextmanager
def server(store: Store) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        instance = uvicorn.Server(
            uvicorn.Config(create_app(store), host="127.0.0.1", access_log=False, log_level="error")
        )
        thread = threading.Thread(target=instance.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(250):
                if instance.started:
                    break
                time.sleep(0.02)
            assert instance.started
            yield "http://127.0.0.1:" + str(sock.getsockname()[1])
        finally:
            instance.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()
