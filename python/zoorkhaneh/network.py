"""Network endpoint validation shared by client entry points and transport."""

# TODO: A whole module just to parse a port is crazy XD

# TODO: Really? Why are we manually parsing addresses now?
def parse_address(address: str) -> tuple[str, int]:
    host, separator, port = address.rpartition(":")
    if not separator or not host or not port.isascii() or not port.isdecimal():
        raise ValueError(f"invalid experience address {address!r}: expected host:port")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    elif ":" in host or "[" in host or "]" in host:
        raise ValueError(f"invalid experience address {address!r}: bracket IPv6 hosts")
    if not host or any(c.isspace() for c in host) or not 1 <= int(port) <= 65535:
        raise ValueError(
            f"invalid experience address {address!r}: expected host:port (port 1-65535)"
        )
    return host, int(port)
