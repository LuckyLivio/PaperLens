"""Restrict PaperLens Python subprocesses to loopback network operations."""
import ipaddress
import os
import sys


def local_host(host):
    if host in (None, "", b"", "localhost", b"localhost"):
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="ignore")
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def loopback_only(event, arguments):
    if event in {"socket.connect", "socket.sendto", "socket.bind", "socket.sendmsg"}:
        address = arguments[-1]
        if isinstance(address, tuple) and address and not local_host(address[0]):
            raise PermissionError("PaperLens offline mode permits only loopback sockets")
    elif event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"}:
        target = arguments[0]
        host = target[0] if isinstance(target, tuple) else target
        if not local_host(host):
            raise PermissionError("PaperLens offline mode permits only loopback DNS")


if os.environ.get("PAPERLENS_SOCKET_GUARD") == "1":
    sys.addaudithook(loopback_only)
