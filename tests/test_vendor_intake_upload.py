"""``client.vendor_intake.upload_file``: one call that registers, transfers and completes a file.

The wire contract is the server's ``vendor-intakes/uploads/`` API (``server/apps/dataset/vendor_upload_api.py``).
Storage is a synthetic presigned host; the SDK's own allow-list, retry and resume code runs for real.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from avala import AsyncClient, Client
from avala.errors import AvalaError

BASE_URL = "https://api.avala.ai/api/v1"
UPLOADS = f"{BASE_URL}/vendor-intakes/uploads/"
UPLOAD_UID = "7f1f0c2e-3b0a-4c43-9d56-0f6a2b1e8c11"
INTAKE_UID = "0b2f9c52-5e0b-4d77-8a45-4f5d6e7a8b90"
R2 = "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com"
PUT_URL = f"{R2}/bucket/key/clip.mp4?sig=1"
MIB = 1024 * 1024
CLIENT_KEY = "test-key"


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    import avala._vendor_contribution as module

    monkeypatch.setattr(module, "sleep_backoff", lambda *args, **kwargs: None)


def status(**overrides: Any) -> dict[str, Any]:
    return {
        "upload_uid": UPLOAD_UID,
        "intake_uid": INTAKE_UID,
        "intake": "Field recordings",
        "path": "clip.mp4",
        "size": 5,
        "sha256": "0" * 64,
        "status": "received",
        "reason": None,
        "detail": None,
        "complete": True,
        **overrides,
    }


def grant(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "status": "awaiting_upload",
        "complete": False,
        "method": "PUT",
        "url": PUT_URL,
        "headers": {"Content-Type": "video/mp4", "If-None-Match": "*"},
        **overrides,
    }
    return status(**fields)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"hello")
    return path


@respx.mock
def test_upload_file_registers_puts_and_completes_in_one_call(clip: Path) -> None:
    register = respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=grant()))
    put = respx.put(PUT_URL).mock(return_value=httpx.Response(200))
    complete = respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_file("Field recordings", clip)
    assert (result.status, result.complete, result.upload_uid) == ("received", True, UPLOAD_UID)
    assert json.loads(register.calls[0].request.content) == {
        "intake": "Field recordings",
        "path": "clip.mp4",
        "size": 5,
        "sha256": hashlib.sha256(b"hello").hexdigest(),
        "owner": {"type": "user"},
    }
    assert put.calls[0].request.content == b"hello"
    assert complete.call_count == 1
    # No run, destination or close step exists on this path.
    assert all("/runs/" not in str(call.request.url) for call in respx.calls)


@respx.mock
def test_upload_file_can_name_the_file_and_an_organization_owner(clip: Path) -> None:
    organization = "5d1b0e0c-7a52-43f6-8c09-1d2a3b4c5d6e"
    register = respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=grant()))
    respx.put(PUT_URL).mock(return_value=httpx.Response(200))
    respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_file("Field recordings", clip, remote_path="day1/take-3.mp4", owner=organization)
    body = json.loads(register.calls[0].request.content)
    assert body["path"] == "day1/take-3.mp4"
    assert body["owner"] == {"type": "organization", "uid": organization}


@respx.mock
def test_a_known_complete_file_is_confirmed_without_sending_bytes(clip: Path) -> None:
    """Idempotency: the server answers a repeat with the same upload, already complete."""
    respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=status(status="converted")))
    complete = respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(
        return_value=httpx.Response(200, json=status(status="converted"))
    )
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_file("Field recordings", clip)
    assert result.status == "converted"
    assert complete.call_count == 1
    assert not any(call.request.method == "PUT" for call in respx.calls)


def multipart_grant(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "status": "awaiting_upload",
        "complete": False,
        "method": "MULTIPART",
        "headers": {},
        "part_size": 5 * MIB,
        "part_count": 2,
        "uploaded_parts": [],
        **overrides,
    }
    return status(**fields)


@respx.mock
def test_a_large_file_is_sent_in_signed_parts(tmp_path: Path) -> None:
    big = tmp_path / "big.mp4"
    big.write_bytes(b"a" * (5 * MIB) + b"b" * MIB)
    respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=multipart_grant(path="big.mp4")))
    signed = respx.post(f"{UPLOADS}{UPLOAD_UID}/parts/").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={
                "parts": [
                    {"part_number": n, "url": f"{R2}/bucket/key/big.mp4?partNumber={n}&sig=1", "headers": {}}
                    for n in json.loads(request.content)["part_numbers"]
                ]
            },
        )
    )
    sent: dict[int, int] = {}
    for number in (1, 2):
        respx.put(f"{R2}/bucket/key/big.mp4", params={"partNumber": str(number)}).mock(
            side_effect=lambda request, n=number: sent.setdefault(n, len(request.content)) and httpx.Response(200)
        )
    respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_file("Field recordings", big)
    assert result.status == "received"
    assert sent == {1: 5 * MIB, 2: MIB}
    assert sorted(json.loads(call.request.content)["part_numbers"][0] for call in signed.calls) == [1, 2]


@respx.mock
def test_parts_the_server_already_holds_are_not_sent_again(tmp_path: Path) -> None:
    big = tmp_path / "big.mp4"
    big.write_bytes(b"a" * (5 * MIB) + b"b" * MIB)
    respx.post(UPLOADS).mock(
        return_value=httpx.Response(
            200, json=multipart_grant(uploaded_parts=[{"part_number": 1, "etag": "e", "size": 5 * MIB}])
        )
    )
    signed = respx.post(f"{UPLOADS}{UPLOAD_UID}/parts/").mock(
        return_value=httpx.Response(
            200,
            json={"parts": [{"part_number": 2, "url": f"{R2}/bucket/key/big.mp4?partNumber=2&sig=1", "headers": {}}]},
        )
    )
    respx.put(f"{R2}/bucket/key/big.mp4").mock(return_value=httpx.Response(200))
    respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_file("Field recordings", big)
    assert [json.loads(call.request.content)["part_numbers"] for call in signed.calls] == [[2]]


@respx.mock
def test_a_transient_server_error_is_retried_and_reuses_the_same_upload(clip: Path) -> None:
    register = respx.post(UPLOADS).mock(
        side_effect=[
            httpx.Response(503, json={"code": "unavailable", "detail": "busy"}),
            httpx.Response(200, json=grant()),
        ]
    )
    respx.put(PUT_URL).mock(return_value=httpx.Response(200))
    respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    with Client(api_key=CLIENT_KEY, max_retries=0) as client:
        result = client.vendor_intake.upload_file("Field recordings", clip)
    assert result.complete is True and register.call_count == 2


@respx.mock
def test_a_refusal_is_raised_with_its_code_and_not_retried(clip: Path) -> None:
    register = respx.post(UPLOADS).mock(
        return_value=httpx.Response(409, json={"code": "source_conflict", "detail": "different bytes"})
    )
    with Client(api_key=CLIENT_KEY) as client:
        with pytest.raises(AvalaError) as raised:
            client.vendor_intake.upload_file("Field recordings", clip)
    assert raised.value.status_code == 409 and raised.value.body["code"] == "source_conflict"
    assert register.call_count == 1


@respx.mock
def test_a_grant_pointing_outside_the_storage_allow_list_is_refused_before_any_bytes_move(clip: Path) -> None:
    respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=grant(url="https://evil.example.com/steal")))
    evil = respx.put("https://evil.example.com/steal").mock(return_value=httpx.Response(200))
    with Client(api_key=CLIENT_KEY) as client:
        with pytest.raises(ValueError, match="allow-list"):
            client.vendor_intake.upload_file("Field recordings", clip)
    assert evil.call_count == 0


@respx.mock
def test_bad_input_fails_before_any_request(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    with Client(api_key=CLIENT_KEY) as client:
        with pytest.raises(ValueError, match="regular file"):
            client.vendor_intake.upload_file("Field recordings", folder)
        with pytest.raises(ValueError, match="between 1 and 100"):
            client.vendor_intake.upload_file("  ", folder)
        with pytest.raises(ValueError, match="'me'"):
            client.vendor_intake.upload_file("Field recordings", folder, owner="someone-else")
    assert respx.calls.call_count == 0


@respx.mock
def test_get_upload_reports_the_servers_status() -> None:
    respx.get(f"{UPLOADS}{UPLOAD_UID}/").mock(
        return_value=httpx.Response(
            200, json=status(status="failed", reason="no_frames", detail="The video has no decodable frames.")
        )
    )
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.get_upload(UPLOAD_UID)
    assert (result.status, result.reason) == ("failed", "no_frames")


@respx.mock
async def test_async_upload_file_matches_the_sync_contract(clip: Path) -> None:
    register = respx.post(UPLOADS).mock(return_value=httpx.Response(200, json=grant()))
    respx.put(PUT_URL).mock(return_value=httpx.Response(200))
    respx.post(f"{UPLOADS}{UPLOAD_UID}/complete/").mock(return_value=httpx.Response(200, json=status()))
    respx.get(f"{UPLOADS}{UPLOAD_UID}/").mock(return_value=httpx.Response(200, json=status(status="verified")))
    client = AsyncClient(api_key=CLIENT_KEY)
    try:
        result = await client.vendor_intake.upload_file("Field recordings", clip)
        assert (result.status, result.upload_uid) == ("received", UPLOAD_UID)
        assert json.loads(register.calls[0].request.content)["owner"] == {"type": "user"}
        assert (await client.vendor_intake.get_upload(UPLOAD_UID)).status == "verified"
    finally:
        await client.close()
