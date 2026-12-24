"""Waiting for an answer on behalf of someone who may leave: the gateway for its callers, a chat server for the gateway."""
from __future__ import annotations

import http.client
import select
import socket
import time

LEFT = getattr(select, "POLLRDHUP", 0)                         # the other side has closed the connection, even if something it sent is still unread


class Gone(ConnectionError):
    """The one who asked has closed the connection."""


def has_left(asker: socket.socket) -> bool:
    p = select.poll()
    p.register(asker, LEFT)
    return bool(p.poll(0))


def wait(conn: http.client.HTTPConnection, asker: socket.socket, seconds: float, check=lambda: None) -> None:
    """Return when the answer on ``conn`` begins. Raises Gone when ``asker`` leaves first and TimeoutError after ``seconds``. ``check`` is called about once a second."""
    p, end = select.poll(), time.monotonic() + seconds
    p.register(conn.sock, select.POLLIN)
    p.register(asker, LEFT)
    while (left := end - time.monotonic()) > 0:
        ready = {fd for fd, _ in p.poll(min(left, 1) * 1000)}
        if conn.sock.fileno() in ready:
            return
        if ready:
            raise Gone
        check()
    raise TimeoutError
