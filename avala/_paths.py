"""Request path construction and checks, shared by both HTTP transports."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Union
from urllib.parse import quote
from uuid import UUID

import httpx

# C0 controls, DEL and C1 controls. URL parsers drop or rewrite some of these,
# so a path containing one is never sent.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Escapes decode to single bytes below, where 0x80-0x9f are ordinary UTF-8
# continuation bytes, so only the ASCII controls are meaningful there.
_ASCII_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_ESCAPE = re.compile(r"%([0-9a-fA-F]{2})")
_MAX_DECODING_LAYERS = 8
# The printable characters a URL library leaves alone in a path.
_LITERAL_IN_PATH = "!#$%&'()*+,/:;=?@[\\]~"

PathValue = Union[str, int, UUID]


def _decodings(text: str, layers: int) -> Iterator[str]:
    """``text``, then each percent-decoding of it that changes something.

    URL libraries, proxies and the server may each decode once before routing, so a check
    that matters for routing has to hold for every one of these.
    """
    for _ in range(layers + 1):
        yield text
        following = _ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), text)
        if following == text:
            return
        text = following
    raise ValueError("Path exceeds the supported URL-encoding depth.")


def _is_one_segment(text: str) -> bool:
    try:
        # One layer fewer than a path may have: encoding the value adds one.
        return all(
            decoded not in {"", ".", ".."}
            and "/" not in decoded
            and "\\" not in decoded
            and not _ASCII_CONTROL_CHARACTERS.search(decoded)
            for decoded in _decodings(text, _MAX_DECODING_LAYERS - 1)
        ) and not _CONTROL_CHARACTERS.search(text)
    except ValueError:
        return False


def encode_path_segment(value: PathValue, name: str) -> str:
    """Encode one caller-supplied value as exactly one URL path segment.

    ``name`` is the argument's name. Errors give the name and never the value.

    Pass the raw value. It is always encoded once, so a value that already
    contains percent escapes is literal text: ``a%20b`` is sent as ``a%2520b``
    and names the resource whose identifier is ``a%20b``.

    Values that cannot be a single segment are refused rather than rewritten:
    empty strings, ``.``, ``..``, and anything containing a slash, a backslash
    or a control character. The same values written with percent escapes, such as
    ``a%2Fb``, are refused too, because a proxy may decode a path before routing it.
    """
    # Checked at runtime because untyped callers bypass the annotation. ``None``
    # would otherwise become the segment "None".
    if isinstance(value, bool) or not isinstance(value, (str, int, UUID)):
        raise TypeError(f"The path argument {name!r} must be a string, an integer or a UUID.")
    text = str(value)
    if not _is_one_segment(text):
        raise ValueError(
            f"The path argument {name!r} is not a valid URL path segment. It must not be empty, '.' or '..', or "
            "contain a slash, a backslash or a control character, written directly or percent-encoded."
        )
    return quote(text, safe="!'()*")


def validate_path(path: str) -> None:
    """Validate a request path before it goes on the wire.

    Resource classes encode every caller-supplied value with
    :func:`encode_path_segment`. These checks cover paths passed to a transport
    directly, and keep a mistake at one call site from changing the endpoint.
    """
    if not path.startswith("/"):
        raise ValueError("Path must start with '/' and be a relative API path.")
    if path.startswith("//") or "\n" in path or "\r" in path:
        raise ValueError("Invalid path format.")
    if _CONTROL_CHARACTERS.search(path):
        raise ValueError("Path must not contain control characters.")

    lowered = path.lower()
    # Scheme-relative or absolute URLs must never appear after the leading "/".
    if "://" in lowered:
        raise ValueError("Path must not contain a URL scheme.")
    # Literal and URL-encoded dot segments.
    if "/../" in path or path.endswith("/..") or "/./" in path:
        raise ValueError("Path must not contain traversal segments.")
    if "%2e%2e" in lowered:
        raise ValueError("Path must not contain URL-encoded traversal segments.")

    # Only the text is checked. The path itself is sent unchanged.
    slashes = path.count("/")
    for decoded in _decodings(path, _MAX_DECODING_LAYERS):
        if "\\" in decoded or decoded.count("/") != slashes:
            raise ValueError("Path must not contain a backslash or an encoded separator.")
        if any(segment in {".", ".."} for segment in decoded.split("/")):
            raise ValueError("Path must not contain normalized traversal segments.")
        if _ASCII_CONTROL_CHARACTERS.search(decoded):
            raise ValueError("Path must not contain control characters.")

    # Some URL resolvers collapse an embedded "//" into another resource root.
    if "//" in path[1:]:
        raise ValueError("Path must not contain '//' segments.")
    # Query values belong in ``params``, which encodes them.
    if "?" in path or "#" in path:
        raise ValueError("Path must not contain '?' or '#'.")


def _canonical(path: str) -> str:
    """Encode what a URL library may encode by itself, so both spellings compare equal."""
    return quote(path, safe=_LITERAL_IN_PATH)


def check_request_path(client: httpx.Client | httpx.AsyncClient, path: str) -> None:
    """Validate ``path``, then check that ``client`` would address exactly that path."""
    validate_path(path)
    base = client.base_url
    url = client.build_request("GET", path).url
    expected = base.raw_path.decode("ascii").rstrip("/") + path
    if (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port) or _canonical(
        url.raw_path.decode("ascii")
    ) != _canonical(expected):
        raise ValueError("Path must be sent exactly as written.")
