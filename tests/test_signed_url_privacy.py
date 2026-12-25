"""Contract: a signed storage address stays between the SDK and the storage host.

Whoever holds the query string of a signed URL can use it until it expires, so
it never appears in an error the caller receives or in a log record.
"""

from __future__ import annotations

import hashlib
import io
import logging
import sys
import time
import traceback
import types
from uuid import uuid4

import httpx
import pytest
import respx

from avala import Client
from avala._managed_upload import transfer_managed_upload
from avala._resolver import DatasetAccessGrant, download_object_file
from avala._async_resolver import download_object_file as async_download_object_file
from avala import _uploads
from avala._uploads import private_transfer, validate_presigned_url
from avala.resources.fleet import _upload_guard
from avala.types.dataset import DatasetSequence

pytestmark = pytest.mark.usefixtures("no_outside_network")

BASE_URL = "https://api.example.com/api/v1"
PRESIGN_URL = f"{BASE_URL}/datasets/manual-upload/file-upload-url/"
STORAGE_URL = "https://bucket.s3.us-east-1.amazonaws.com/key"
QUERY = "X-Amz-Signature=synthetic-signature&X-Amz-Credential=synthetic-credential"
SIGNED_URL = f"{STORAGE_URL}?{QUERY}"
PRIVATE = ("synthetic-signature", "synthetic-credential")


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr("avala.resources.datasets.sleep_backoff", lambda *args, **kwargs: None)


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


def _chain(error: BaseException) -> list[BaseException]:
    """The error and everything it links to, whether or not a traceback would print it."""
    found: list[BaseException] = []
    waiting: list[BaseException | None] = [error]
    while waiting:
        current = waiting.pop()
        if current is not None and current not in found:
            found.append(current)
            waiting += [current.__cause__, current.__context__]
    return found


def _assert_private(error: BaseException, logs) -> None:
    shown = [*traceback.format_exception(type(error), error, None), logs.text]
    for linked in _chain(error):
        shown += [str(linked), repr(linked), repr(linked.args)]
        request = getattr(linked, "_request", None)
        if request is not None:
            shown += [str(request.url), repr(request.headers.raw)]
        if isinstance(linked, httpx.HTTPStatusError):
            shown += [str(linked.response.request.url), repr(linked.response.headers), linked.response.text]
    for value in PRIVATE:
        assert not [text for text in shown if value in text]


def _failures():
    return [
        httpx.Response(403, text=f"<Error>{QUERY}</Error>"),
        httpx.Response(307, headers={"Location": SIGNED_URL}),
        httpx.ConnectError("synthetic connection failure"),
    ]


def _outcome(result):
    return {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}


_FAILURE_IDS = ["refused", "redirected", "unreachable"]


@respx.mock
@pytest.mark.parametrize("failure", _failures(), ids=_FAILURE_IDS)
@pytest.mark.parametrize("method", ["PUT", "POST"])
def test_dataset_upload_failure(tmp_path, logs, method, failure):
    (tmp_path / "a.jpg").write_bytes(b"content")
    target = {"url": SIGNED_URL, "method": method, "fields": {}, "headers": {}}
    respx.post(PRESIGN_URL).mock(return_value=httpx.Response(200, json=target))
    storage = respx.route(method=method, host="bucket.s3.us-east-1.amazonaws.com").mock(**_outcome(failure))
    client = Client(api_key="test-key", base_url=BASE_URL)
    with pytest.raises(httpx.HTTPError) as caught:
        client.datasets.upload_files(dataset_name="name", files=[(str(tmp_path / "a.jpg"), "a.jpg")])
    assert storage.called
    _assert_private(caught.value, logs)


@respx.mock
def test_dataset_upload_success_is_not_logged_and_retries_still_work(tmp_path, logs):
    (tmp_path / "a.jpg").write_bytes(b"content")
    respx.post(PRESIGN_URL).mock(
        return_value=httpx.Response(200, json={"url": SIGNED_URL, "method": "PUT", "headers": {}})
    )
    storage = respx.put(url__startswith=STORAGE_URL).mock(side_effect=[httpx.Response(503), httpx.Response(200)])
    client = Client(api_key="test-key", base_url=BASE_URL)
    client.datasets.upload_files(dataset_name="name", files=[(str(tmp_path / "a.jpg"), "a.jpg")])
    assert storage.call_count == 2
    assert not [value for value in PRIVATE if value in logs.text]
    # Only the storage transfer is quiet; API requests are still logged.
    assert "file-upload-url" in logs.text


@respx.mock
@pytest.mark.parametrize("failure", _failures(), ids=_FAILURE_IDS)
@pytest.mark.parametrize("method", ["PUT", "MULTIPART"])
def test_managed_upload_failure(tmp_path, logs, method, failure):
    source = tmp_path / "file"
    source.write_bytes(b"content")
    respx.put(url__startswith=STORAGE_URL).mock(**_outcome(failure))
    with pytest.raises(httpx.HTTPError) as caught:
        transfer_managed_upload(
            str(source),
            {
                "method": method,
                "upload_uid": str(uuid4()),
                "url": SIGNED_URL,
                "part_size": 5 * 1024 * 1024,
                "part_count": 1,
            },
            request=lambda *args, **kwargs: {"parts": [{"part_number": 1, "url": SIGNED_URL}]},
            timeout=httpx.Timeout(10),
            cancelled=lambda: False,
        )
    _assert_private(caught.value, logs)


def _error_types() -> list[type[Exception]]:
    """Every error class this httpx version defines, so a new one is covered when it appears."""
    found: list[type[Exception]] = [httpx.HTTPError, httpx.InvalidURL, httpx.StreamError, httpx.CookieConflict]
    for error_type in found:
        found += [subclass for subclass in error_type.__subclasses__() if subclass not in found]
    return sorted(found, key=lambda error_type: error_type.__name__)


def _error(error_type: type[Exception], message: str) -> Exception:
    request = httpx.Request("PUT", SIGNED_URL, headers={"X-Private": "synthetic-credential"})
    if issubclass(error_type, httpx.HTTPStatusError):
        response = httpx.Response(403, text=QUERY, headers={"Location": SIGNED_URL}, request=request)
        return error_type(message, request=request, response=response)
    if issubclass(error_type, httpx.RequestError):
        return error_type(message, request=request)
    if issubclass(error_type, httpx.StreamError) and error_type is not httpx.StreamError:
        error = error_type()  # these write their own message
        error.args = (message,)
        return error
    return error_type(message)


_MESSAGES = {
    "address": f"No route for {SIGNED_URL}",
    "query": f"Bad target {QUERY}",
    "encoded": "Bad target X-Amz-Signature%3Dsynthetic-signature",
}


@pytest.mark.parametrize("message", _MESSAGES.values(), ids=_MESSAGES)
@pytest.mark.parametrize("error_type", _error_types(), ids=lambda error_type: error_type.__name__)
def test_every_httpx_error_type_is_cleaned_with_its_chain(logs, error_type, message):
    with pytest.raises(error_type) as caught:
        with private_transfer():
            try:
                try:
                    raise OSError(message)
                except OSError as first:
                    raise RuntimeError(message) from first
            except RuntimeError as second:
                raise _error(error_type, message) from second
    assert type(caught.value) is error_type
    _assert_private(caught.value, logs)


def test_error_table_is_not_empty():
    assert {httpx.ConnectError, httpx.ReadTimeout, httpx.HTTPStatusError, httpx.InvalidURL} <= set(_error_types())


@pytest.mark.parametrize("value", ["synthetic-signature", "synthetic-credential"])
def test_a_signed_value_alone_in_a_message_is_removed(logs, value):
    with pytest.raises(httpx.LocalProtocolError) as caught, private_transfer():
        raise _error(httpx.LocalProtocolError, f"Illegal header value b'{value}'")
    _assert_private(caught.value, logs)
    assert str(caught.value) == f"LocalProtocolError for {STORAGE_URL}"


@pytest.mark.parametrize(
    "message",
    [
        "",
        "[Errno 111] Connection refused",
        "The read operation timed out",
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1010)",
    ],
)
def test_an_ordinary_message_is_kept(message):
    with pytest.raises(httpx.ConnectError) as caught, private_transfer():
        raise _error(httpx.ConnectError, message)
    assert str(caught.value) == message
    assert str(caught.value.request.url) == STORAGE_URL


def test_an_error_from_the_caller_is_left_alone():
    cause = KeyError("cause")
    with pytest.raises(ValueError, match="a=b") as caught, private_transfer():
        raise ValueError("a=b") from cause
    assert caught.value.__cause__ is cause


@respx.mock
def test_a_media_client_that_raises_for_status_itself(logs):
    """A caller may hand the readers a client whose hook raises before the SDK sees the response."""
    pytest.importorskip("numpy")
    respx.get(url__startswith=STORAGE_URL).mock(return_value=httpx.Response(403, text=QUERY))
    hooks = {"response": [lambda response: response.raise_for_status()]}
    with httpx.Client(event_hooks=hooks) as media_client, pytest.raises(httpx.HTTPStatusError) as caught:
        _read_with("discover", media_client)
    assert caught.value.response.status_code == 403
    _assert_private(caught.value, logs)


@respx.mock
@pytest.mark.parametrize("error_type", [httpx.DecodingError, httpx.TooManyRedirects])
def test_fleet_file_transfer_failure(tmp_path, logs, error_type):
    content = b"content"
    (tmp_path / "a.mcap").write_bytes(content)
    file = types.SimpleNamespace(path="a.mcap", sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content))
    grant = types.SimpleNamespace(put_url=SIGNED_URL, headers={})
    respx.put(url__startswith=STORAGE_URL).mock(side_effect=error_type(f"Bad answer from {SIGNED_URL}"))
    with pytest.raises(error_type) as caught:
        _upload_guard._put_file(tmp_path, file, grant)  # type: ignore[arg-type]
    _assert_private(caught.value, logs)


def _sequence() -> DatasetSequence:
    return DatasetSequence(uid="seq", number_of_frames=1, frames=[{"image_urls": [SIGNED_URL]}])


def _read_with(reader: str, media_client: httpx.Client) -> None:
    import avala.lerobot as lerobot

    if reader == "discover":
        lerobot.discover_camera_specs({"image_urls": [SIGNED_URL]}, media_client)
    else:
        name = lerobot._camera_urls({"image_urls": [SIGNED_URL]})[0][0]
        features = {f"observation.images.{name}": {"dtype": "image", "shape": (3, 6, 8), "names": None}}
        list(lerobot.iter_frames(_sequence(), media_client=media_client, features=features, task="t"))


@respx.mock
@pytest.mark.parametrize("failure", _failures(), ids=_FAILURE_IDS)
@pytest.mark.parametrize("reader", ["discover", "iterate"])
def test_lerobot_image_failure(logs, reader, failure):
    pytest.importorskip("numpy")
    respx.get(url__startswith=STORAGE_URL).mock(**_outcome(failure))
    with httpx.Client() as media_client, pytest.raises(httpx.HTTPError) as caught:
        _read_with(reader, media_client)
    _assert_private(caught.value, logs)


@respx.mock
@pytest.mark.parametrize("reader", ["discover", "iterate"])
def test_lerobot_undecodable_image(logs, reader):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    respx.get(url__startswith=STORAGE_URL).mock(return_value=httpx.Response(200, content=b"not an image"))
    with httpx.Client() as media_client, pytest.raises(ValueError, match="failed to decode image") as caught:
        _read_with(reader, media_client)
    assert STORAGE_URL in str(caught.value)  # The object is still named.
    _assert_private(caught.value, logs)


@pytest.fixture
def torch_module(monkeypatch):
    """Import ``avala.torch`` without PyTorch: the item reader needs only the base classes."""
    torch, utils, data = (types.ModuleType(name) for name in ("torch", "torch.utils", "torch.utils.data"))
    data.Dataset = data.IterableDataset = object
    torch.utils, utils.data = utils, data
    for name, module in (("torch", torch), ("torch.utils", utils), ("torch.utils.data", data)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "avala.torch", raising=False)
    import avala.torch as reader

    yield reader
    sys.modules.pop("avala.torch", None)


@respx.mock
@pytest.mark.parametrize("failure", _failures(), ids=_FAILURE_IDS)
def test_torch_image_failure(logs, torch_module, failure):
    from avala.types.dataset import DatasetItem

    respx.get(url__startswith=STORAGE_URL).mock(**_outcome(failure))
    item = DatasetItem(uid="i", key="i.jpg", url=SIGNED_URL)
    with httpx.Client() as media_client, pytest.raises(httpx.HTTPError) as caught:
        torch_module._item_to_sample(item, media_client=media_client, decode_images=True)
    _assert_private(caught.value, logs)


def _grant() -> DatasetAccessGrant:
    fields = {"provider": "s3", "object_uid": "o", "size_bytes": 0, "sha256": _EMPTY_SHA256, "url": SIGNED_URL}
    return types.SimpleNamespace(**fields)  # type: ignore[return-value]


_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@respx.mock
def test_public_object_download_is_not_logged(logs):
    route = respx.get(url__startswith=STORAGE_URL).mock(return_value=httpx.Response(200, content=b""))
    download_object_file(io.BytesIO(), _grant())
    assert route.called
    assert not [value for value in PRIVATE if value in logs.text]


@respx.mock
async def test_async_public_object_download_is_not_logged(logs):
    route = respx.get(url__startswith=STORAGE_URL).mock(return_value=httpx.Response(200, content=b""))
    await async_download_object_file(io.BytesIO(), _grant())
    assert route.called
    assert not [value for value in PRIVATE if value in logs.text]


@pytest.mark.parametrize(
    "host",
    [
        "bucket.s3.amazonaws.com",
        "my.dotted.bucket.s3.eu-central-1.amazonaws.com",
        "s3.s3.us-east-1.amazonaws.com",
        "bucket.s3.us-gov-west-1.amazonaws.com",
        "bucket.s3.dualstack.us-west-2.amazonaws.com",
        "bucket.s3-accelerate.dualstack.amazonaws.com",
        "bucket.s3-fips.us-east-1.amazonaws.com",
        "s3-fips.dualstack.us-east-1.amazonaws.com",
        "s3-external-1.amazonaws.com",
        "BUCKET.S3.US-EAST-1.AMAZONAWS.COM",
        "b" * 63 + ".s3.us-east-1.amazonaws.com",
    ],
)
def test_storage_host_forms_are_accepted(host):
    validate_presigned_url(f"https://{host}/key")


@pytest.mark.parametrize(
    "host",
    [
        "s3.execute-api.us-east-1.amazonaws.com",
        "a.s3.lambda-url.us-east-1.amazonaws.com",
        "s3.elb.amazonaws.com",
        "bucket.s3-website-us-east-1.amazonaws.com",
        "s3-control.us-east-1.amazonaws.com",
        "s3-other.amazonaws.com",
        "s3..amazonaws.com",
        ".s3.amazonaws.com",
        "s3.us-east-1.amazonaws.com.",
        "xs3.us-east-1.amazonaws.com",
        "a." * 130 + "s3.us-east-1.amazonaws.com",
        "a" * 250 + ".storage.googleapis.com",
    ],
)
def test_other_hosts_are_refused(host):
    with pytest.raises(ValueError, match="allow-list"):
        validate_presigned_url(f"https://{host}/key")


AWS_REGIONS = """
af-south-1 ap-east-1 ap-east-2 ap-northeast-1 ap-northeast-2 ap-northeast-3 ap-south-1 ap-south-2
ap-southeast-1 ap-southeast-2 ap-southeast-3 ap-southeast-4 ap-southeast-5 ap-southeast-6 ap-southeast-7
ca-central-1 ca-west-1 eu-central-1 eu-central-2 eu-north-1 eu-south-1 eu-south-2 eu-west-1 eu-west-2 eu-west-3
il-central-1 me-central-1 me-south-1 mx-central-1 sa-east-1 us-east-1 us-east-2 us-west-1 us-west-2
us-gov-east-1 us-gov-west-1
""".split()
NOT_REGIONS = """
us-east us-east- us-east-1a us-east-123 us--east-1 -us-east-1 us_east_1 useast1 us-1 usa-east-1 u-east-1 us-east-1-2
us-a-b-c-1 us-3ast-1 execute-api lambda-url website-us-east-1 control-us-east-1 outposts-us-east-1
""".split()
REGION_FORMS = ["s3.{}", "b.s3.{}", "s3-{}", "b.s3-{}", "b.s3.dualstack.{}", "b.s3-fips.{}", "b.s3-fips.dualstack.{}"]


@pytest.mark.parametrize("form", REGION_FORMS)
@pytest.mark.parametrize("region", AWS_REGIONS)
def test_every_region_is_accepted_in_every_form(region, form):
    validate_presigned_url(f"https://{form.format(region)}.amazonaws.com/key")


@pytest.mark.parametrize("form", REGION_FORMS)
@pytest.mark.parametrize("name", NOT_REGIONS)
def test_a_name_that_is_not_a_region_is_refused(name, form):
    with pytest.raises(ValueError, match="allow-list"):
        validate_presigned_url(f"https://{form.format(name)}.amazonaws.com/key")


HOSTILE_HOSTS = {
    "dashes": "s3" + "-" * 40 + ".example",
    "dashed words": "s3" + "-a" * 100 + ".example",
    "s3 labels": "a.s3." * 40 + "example",
    "region words": "s3-us" + "-a" * 100,
}


@pytest.mark.parametrize("host", HOSTILE_HOSTS.values(), ids=HOSTILE_HOSTS)
def test_host_check_time_does_not_depend_on_the_host(host):
    started = time.perf_counter()
    with pytest.raises(ValueError, match="allow-list"):
        validate_presigned_url(f"https://{host}/key")
    assert time.perf_counter() - started < 1


LONG_INPUTS = {
    "one label": "a" * 200_000,
    "labels": "a." * 100_000,
    "s3 labels": "s3." * 70_000,
    "s3 with dashes": "s3" + "-" * 200_000,
    "s3 with words": "s3" + "-a" * 100_000,
    "region words": "s3.us" + "-a" * 100_000 + "-1",
    "long region word": "s3.us-" + "a" * 200_000 + "-1",
    "repeated regions": "s3.us-east-1." * 16_000,
    "near match": "a." * 100_000 + "s3.us-east-1.amazonaws.co",
}


@pytest.mark.parametrize("text", LONG_INPUTS.values(), ids=LONG_INPUTS)
def test_host_patterns_are_fast_without_the_length_limit(text):
    """The limit is a second protection: no pattern may rely on it to finish."""
    for pattern in (_uploads._S3_ENDPOINT_HOST, _uploads._R2_ENDPOINT_HOST, _upload_guard._PATH_STYLE_HOST):
        started = time.perf_counter()
        assert pattern.match(text) is None
        assert time.perf_counter() - started < 1
