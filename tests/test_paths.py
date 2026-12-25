"""Contract: one caller-supplied value fills exactly one URL path segment.

Values are encoded once. A value that cannot be one segment is refused before
any request, and a request is sent only when its URL addresses the path the
SDK built.
"""

from __future__ import annotations

import ast
from pathlib import Path
from urllib.parse import unquote
from uuid import UUID

import httpx
import pytest
import respx

import avala
from avala import AsyncClient, Client
from avala._async_http import AsyncHTTPTransport
from avala._config import ClientConfig
from avala._http import SyncHTTPTransport
from avala._paths import encode_path_segment, validate_path
from avala.errors import ServerError

pytestmark = pytest.mark.usefixtures("no_outside_network")

BASE_URL = "https://api.example.com/api/v1"
RESOURCES_DIR = Path(avala.__file__).parent / "resources"

ENCODED = [
    ("plain-slug_1", "plain-slug_1"),
    ("name with spaces", "name%20with%20spaces"),
    ("@owner", "%40owner"),
    ("100%", "100%25"),
    ("a%20b", "a%2520b"),
    ("a?b=c#d", "a%3Fb%3Dc%23d"),
    ("café", "caf%C3%A9"),
    ("v1.2..3", "v1.2..3"),
]
NOT_A_SEGMENT = ["", ".", "..", "a/b", "../b", "a\\b", "a\tb", "a\nb", "a\rb", "a\0b", "a\x1fb", "a\x7fb", "a\x85b"]
# Percent-encoded spellings of the same values, which something downstream may decode.
NOT_A_SEGMENT += ["a%2fb", "a%2Fb", "a%5cb", "a%5Cb", "a%252fb", "a%25255Cb", "a%%32fb", "%2e%2e", "%2E", "a%0ab"]
NOT_A_SEGMENT += ["a%252Fb", "a%255cb", "a%25%32%46b", "a%25%35%63b", "a%2f%5Cb"]
NOT_A_SEGMENT += ["a%" + "25" * 12 + "41"]
REFUSED_PATHS = [
    # Control characters, written directly and at a later decoding layer.
    "/tasks/a\tb/",
    "/tasks/a\0b/",
    "/tasks/a\x7fb/",
    "/tasks/a\x85b/",
    "/tasks/a%0ab/",
    "/tasks/a%2509b/",
    # Query and fragment separators: query values belong in ``params``.
    "/tasks/?limit=10",
    "/tasks/a#b/",
    # Dot segments, in every spelling.
    "/tasks/.",
    "/tasks/%2e./agents/",
    "/tasks/.%2E/agents/",
    "/tasks/%2e/agents/",
    "/tasks/%252e%252e/agents/",
    "/tasks/a%2f..%2fagents/",
    "/tasks/a%5c..%5cagents/",
    "/tasks/..\\agents/",
    # Separators, in every encoded spelling and at every decoding layer.
    "/tasks/a%2fadmin/",
    "/tasks/a%2Fadmin/",
    "/tasks/a%5cadmin/",
    "/tasks/a%5Cadmin/",
    "/tasks/a\\admin/",
    "/tasks/a%252fadmin/",
    "/tasks/a%255cadmin/",
    "/tasks/a%25252Fadmin/",
    "/tasks/a%%32fadmin/",
    "/tasks/a%252Fadmin/",
    "/tasks/a%25%32%46admin/",
    "/tasks/a%25%35%63admin/",
    # More encoding layers than any real path has.
    "/tasks/%" + "25" * 12 + "2e/",
]


class TestEncodePathSegment:
    @pytest.mark.parametrize(("value", "expected"), ENCODED)
    def test_encodes_once(self, value, expected):
        assert encode_path_segment(value, "uid") == expected
        assert unquote(encode_path_segment(value, "uid")) == value

    def test_accepts_integers_and_uuids(self):
        uid = UUID("550e8400-e29b-41d4-a716-446655440000")
        assert encode_path_segment(42, "uid") == "42"
        assert encode_path_segment(uid, "uid") == str(uid)

    @pytest.mark.parametrize("value", NOT_A_SEGMENT)
    def test_refuses_values_that_are_not_one_segment(self, value):
        with pytest.raises(ValueError, match="'uid' is not a valid URL path segment") as caught:
            encode_path_segment(value, "uid")
        if len(value) > 2:
            assert value not in str(caught.value)

    @pytest.mark.parametrize(("value", "_expected"), ENCODED)
    def test_every_encoded_value_passes_the_path_check(self, value, _expected):
        validate_path(f"/tasks/{encode_path_segment(value, 'uid')}/")

    @pytest.mark.parametrize("value", [None, True, 1.5, b"a", ["a"], {}])
    def test_refuses_other_types(self, value):
        with pytest.raises(TypeError, match="'uid' must be a string"):
            encode_path_segment(value, "uid")


def _page() -> httpx.Response:
    return httpx.Response(200, json={"results": [], "next": None, "previous": None})


class TestResourcePaths:
    @respx.mock
    def test_sync_client_sends_identifiers_encoded_once(self):
        route = respx.route().mock(side_effect=lambda request: _page())
        client = Client(api_key="test-key", base_url=BASE_URL)
        client.datasets.list_items("@some owner", "100% real")
        client.slices.list("a?b=c#d")
        assert [call.request.url.raw_path for call in route.calls] == [
            b"/api/v1/datasets/%40some%20owner/100%25%20real/items/",
            b"/api/v1/slices/a%3Fb%3Dc%23d/list/",
        ]

    @respx.mock
    async def test_async_client_sends_identifiers_encoded_once(self):
        route = respx.route().mock(side_effect=lambda request: _page())
        client = AsyncClient(api_key="test-key", base_url=BASE_URL)
        await client.datasets.list_items("@some owner", "100% real")
        await client.slices.list("a?b=c#d")
        assert [call.request.url.raw_path for call in route.calls] == [
            b"/api/v1/datasets/%40some%20owner/100%25%20real/items/",
            b"/api/v1/slices/a%3Fb%3Dc%23d/list/",
        ]

    @respx.mock
    @pytest.mark.parametrize("uid", ["", ".", "..", "a/b", "a\\b", "a\tb", "a%2fb"])
    def test_sync_client_refuses_before_any_request(self, uid):
        route = respx.route().mock(side_effect=lambda request: _page())
        client = Client(api_key="test-key", base_url=BASE_URL)
        with pytest.raises(ValueError, match="not a valid URL path segment"):
            client.tasks.get(uid)
        with pytest.raises(ValueError, match="not a valid URL path segment"):
            client.sequence_outcomes.history("owner", "slug", uid)
        assert not route.called

    @respx.mock
    @pytest.mark.parametrize("uid", ["", ".", "..", "a/b", "a\\b", "a\tb", "a%2fb"])
    async def test_async_client_refuses_before_any_request(self, uid):
        route = respx.route().mock(side_effect=lambda request: _page())
        client = AsyncClient(api_key="test-key", base_url=BASE_URL)
        with pytest.raises(ValueError, match="not a valid URL path segment"):
            await client.tasks.get(uid)
        with pytest.raises(ValueError, match="not a valid URL path segment"):
            await client.sequence_outcomes.history("owner", "slug", uid)
        assert not route.called


class TestFrames:
    """``get_frame`` and ``get_calibration`` read the sequence, so they share its path."""

    @respx.mock
    def test_sync_sequence_uid_is_encoded(self):
        route = respx.route().mock(return_value=httpx.Response(500))
        client = Client(api_key="test-key", base_url=BASE_URL)
        for call in (
            lambda: client.datasets.get_frame("o", "s", "a?b", 0),
            lambda: client.datasets.get_calibration("o", "s", "a?b"),
        ):
            with pytest.raises(ServerError):
                call()
            assert route.calls.last.request.url.raw_path == b"/api/v1/datasets/o/s/sequences/a%3Fb/"
        with pytest.raises(ValueError, match="'sequence_uid' is not"):
            client.datasets.get_frame("o", "s", "../x", 0)

    @respx.mock
    async def test_async_sequence_uid_is_encoded(self):
        route = respx.route().mock(return_value=httpx.Response(500))
        client = AsyncClient(api_key="test-key", base_url=BASE_URL)
        for call in (client.datasets.get_frame("o", "s", "a?b", 0), client.datasets.get_calibration("o", "s", "a?b")):
            with pytest.raises(ServerError):
                await call
            assert route.calls.last.request.url.raw_path == b"/api/v1/datasets/o/s/sequences/a%3Fb/"
        with pytest.raises(ValueError, match="'sequence_uid' is not"):
            await client.datasets.get_frame("o", "s", "../x", 0)


class TestTransportPaths:
    """Paths given to a transport directly get the same checks on every method."""

    @respx.mock
    @pytest.mark.parametrize("path", REFUSED_PATHS)
    def test_sync_transport_refuses(self, path):
        route = respx.route().mock(side_effect=lambda request: _page())
        transport = SyncHTTPTransport(ClientConfig.from_params(api_key="test-key", base_url=BASE_URL))
        with pytest.raises(ValueError):
            transport.request("GET", path)
        with pytest.raises(ValueError):
            transport.request_page(path, avala.types.Task)
        with pytest.raises(ValueError):
            transport.request_list(path, avala.types.Task)
        assert not route.called

    @respx.mock
    @pytest.mark.parametrize("path", REFUSED_PATHS)
    async def test_async_transport_refuses(self, path):
        route = respx.route().mock(side_effect=lambda request: _page())
        transport = AsyncHTTPTransport(ClientConfig.from_params(api_key="test-key", base_url=BASE_URL))
        with pytest.raises(ValueError):
            await transport.request("GET", path)
        with pytest.raises(ValueError):
            await transport.request_page(path, avala.types.Task)
        with pytest.raises(ValueError):
            await transport.request_list(path, avala.types.Task)
        assert not route.called

    @respx.mock
    @pytest.mark.parametrize("path", ["/a b/", "/50%/", "/café/", '/a"<b>^`{|}/', "/a%20b/", "/@a:b;c=d,e/"])
    def test_ordinary_paths_reach_the_intended_address(self, path):
        route = respx.route().mock(side_effect=lambda request: httpx.Response(200, json={}))
        transport = SyncHTTPTransport(ClientConfig.from_params(api_key="test-key", base_url=BASE_URL))
        transport.request("GET", path, params={"q": "1"})
        sent = route.calls.last.request.url
        assert unquote(sent.raw_path.decode()) == f"/api/v1{unquote(path)}?q=1"

    def test_path_that_a_client_would_rewrite_is_refused(self):
        class Rewriting(httpx.Client):
            def build_request(self, method, url, **kwargs):
                return super().build_request(method, "/elsewhere/", **kwargs)

        transport = SyncHTTPTransport(ClientConfig.from_params(api_key="test-key", base_url=BASE_URL))
        transport._client = Rewriting(base_url=BASE_URL)
        with pytest.raises(ValueError, match="exactly as written"):
            transport.request("GET", "/tasks/")


# Transport methods, with the position of their path argument.
_SENDERS = {"request": 1, "request_page": 0, "request_list": 0}


class _PathScan:
    """Find request paths that contain a value the segment helper did not encode.

    Two rules. The path given to a transport method must resolve to literals and encoded
    values, through local names, attributes and helpers in the same file. And any string built
    from a literal that starts with "/" must be made of the same parts, wherever it goes.
    """

    def __init__(self, source: str) -> None:
        self.tree = ast.parse(source)
        self.parents = {child: node for node in ast.walk(self.tree) for child in ast.iter_child_nodes(node)}
        self.functions = {n.name: n for n in ast.walk(self.tree) if isinstance(n, _FUNCTIONS)}
        self.checked = 0
        self.raw: list[str] = []
        for node in ast.walk(self.tree):
            path = self._sent_path(node) or (node if self._builds_path(node) else None)
            if path is None:
                continue
            self.checked += 1
            if not self._safe(path):
                self.raw.append(ast.unparse(path))

    def _sent_path(self, node):
        if not isinstance(node, ast.Call):
            return None
        target, args = node.func, node.args
        if getattr(target, "id", None) == "partial" and args:
            target, args = args[0], args[1:]
        position = _SENDERS.get(getattr(target, "attr", ""))
        if position is None or "transport" not in ast.unparse(target):
            return None
        named = [keyword.value for keyword in node.keywords if keyword.arg == "path"]
        path = args[position] if len(args) > position else named[0]
        # A function that is itself called ``request`` passes its caller's path on.
        inside = self._function(node)
        forwards = inside is not None and inside.name == "request" and ast.unparse(path) == "path"
        return None if forwards else path

    def _builds_path(self, node) -> bool:
        if isinstance(node, ast.JoinedStr):
            first = node.values[0] if node.values else None
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            first = node.left
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") in {"format", "join"}:
            first = node.func.value
        else:
            return False
        return isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.startswith("/")

    def _function(self, node):
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, _FUNCTIONS):
                return node
        return None

    def _assigned(self, scope, text: str) -> list:
        found = []
        for node in ast.walk(scope):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                found += [node.value for target in targets if ast.unparse(target) == text]
        return found

    def _safe(self, node, seen: tuple = ()) -> bool:
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.JoinedStr):
            return all(self._safe(value, seen) for value in node.values)
        if isinstance(node, ast.FormattedValue):
            return node.conversion == -1 and node.format_spec is None and self._safe(node.value, seen)
        if isinstance(node, ast.IfExp):
            return self._safe(node.body, seen) and self._safe(node.orelse, seen)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._safe(node.left, seen) and self._safe(node.right, seen)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None)
            if name == "encode_path_segment":
                return True
            helper = self.functions.get(name)
            if helper is None or name in seen:
                return False
            returned = [n.value for n in ast.walk(helper) if isinstance(n, ast.Return)]
            return bool(returned) and all(self._safe(value, (*seen, name)) for value in returned)
        if isinstance(node, (ast.Name, ast.Attribute)):
            text = ast.unparse(node)
            function = self._function(node)
            if text in seen:
                return False
            if isinstance(node, ast.Name) and function is not None:
                arguments = function.args
                if text in {a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)}:
                    return False
            values = self._assigned(function, text) if function is not None and isinstance(node, ast.Name) else []
            values = values or self._assigned(self.tree, text)
            return bool(values) and all(self._safe(value, (*seen, text)) for value in values)
        return False


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


class TestResourceSource:
    @pytest.mark.parametrize(
        "source",
        [
            'def f(self, uid): self._transport.request("GET", f"/tasks/{uid}/")',
            'def f(self, uid): self._transport.request("GET", "/tasks/" + uid + "/")',
            'def f(self, uid): self._transport.request("GET", "/tasks/{}/".format(uid))',
            'def f(self, uid): self._transport.request("GET", "/tasks/%s/" % uid)',
            'def f(self, uid): self._transport.request("GET", "/".join(["/tasks", uid]))',
            'def f(self, uid): self._transport.request("GET", uid)',
            'def f(self, uid): self._transport.request("GET", path=f"/tasks/{uid}/")',
            'def f(self, uid): self._transport.request_page(f"/tasks/{uid}/", Task)',
            'def f(self, uid): retry(partial(self._transport.request, "GET", f"/tasks/{uid}/"))',
            'def f(self, uid):\n    path = f"/tasks/{uid}/"\n    self._transport.request_list(path, Task)',
            'def f(self, uid):\n    path = "/tasks/"\n    path += uid\n    self._transport.request("GET", path)',
            'def g(uid): return f"/tasks/{uid}/"\ndef f(self, uid): self._transport.request("GET", g(uid))',
            'def f(self, uid): self.endpoint = f"/tasks/{uid}"',
            'def f(self, uid): self._transport.request("GET", f"/tasks/{encode_path_segment(uid)!r}/")',
        ],
    )
    def test_scan_finds_raw_values(self, source):
        assert _PathScan(source).raw

    @pytest.mark.parametrize(
        "source",
        [
            'def f(self): self._transport.request("GET", "/tasks/")',
            'def f(self, uid): self._transport.request("GET", f"/tasks/{encode_path_segment(uid)}/")',
            'def g(uid): return f"/t/{encode_path_segment(uid)}/"\ndef f(self, u): self._transport.request("GET", g(u))',
            'def f(self, uid):\n    p = f"/t/{encode_path_segment(uid)}"\n    self._transport.request("GET", f"{p}/x/")',
        ],
    )
    def test_scan_accepts_encoded_values(self, source):
        scan = _PathScan(source)
        assert scan.checked and scan.raw == []

    def test_every_resource_path_value_is_encoded(self):
        # The managed consumer's own ``request`` takes an action such as "multipart/init"; the
        # next test pins that every caller passes a literal.
        allowed = {
            "_managed_consumer.py": ["f'{self.endpoint}/{action}/'"],
            # These two are compared with a signed storage URL and never sent to the API.
            "_managed_protocol.py": ["f\"/{segments[1]}/{quote(key, safe='/')}\""],
            "_upload_guard.py": ["'/' + quote(grant.s3_key, safe='/')"],
        }
        total, raw = 0, {}
        for file in sorted(RESOURCES_DIR.rglob("*.py")):
            scan = _PathScan(file.read_text(encoding="utf-8"))
            total += scan.checked
            if scan.raw != allowed.get(file.name, []):
                raw[file.name] = scan.raw
        assert raw == {}
        assert total > 200  # The scan must not silently match nothing.

    def test_managed_upload_actions_are_literals(self):
        tree = ast.parse((RESOURCES_DIR / "fleet" / "_managed_consumer.py").read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "self.request"]
        assert calls and all(isinstance(call.args[0], ast.Constant) for call in calls)

    def test_errors_name_the_argument_that_was_refused(self):
        for file in sorted(RESOURCES_DIR.rglob("*.py")):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "encode_path_segment":
                    assert ast.unparse(node.args[0]).split(".")[-1] == ast.literal_eval(node.args[1]), file.name
