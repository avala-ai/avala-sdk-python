"""``client.vendor_intake.upload_recording``: a video with its sidecar and tables becomes one recording.

The wire contract is the server's ``vendor-intakes/recordings/`` API (``server/apps/dataset/vendor_recording_api.py``).
``FakeServer`` keeps the state that API keeps; storage is a synthetic presigned host.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import respx
from avala import AsyncClient, Client
from avala._vendor_recording import read_manifest
from avala.types import VendorSidecarInvalid, VendorSidecarUnchecked

BASE_URL = "https://api.avala.ai/api/v1"
RECORDINGS = f"{BASE_URL}/vendor-intakes/recordings/"
R2 = "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com"
CLIENT_KEY = "test-key"
RECORDING_UID = "3c1d1f0a-7a52-43f6-8c09-1d2a3b4c5d6e"

FILES = {"main.mp4": b"video", "side.mp4": b"other", "imu.csv": b"t,x\n", "frames.csv": b"t\n", "mic.wav": b"wav"}
SIDECAR = {
    "schema": "avala.capture.sidecar/1",
    "recording_id": "take-1",
    "clock": {"kind": "device_monotonic", "synchronized": "same_clock"},
    "cameras": [
        {"id": "a", "file": "main.mp4", "primary": True, "frames": {"table": {"file": "frames.csv"}}},
        {"id": "b", "file": "side.mp4"},
    ],
    "imu": {"tables": [{"file": "imu.csv"}]},
    "audio": {"file": "mic.wav", "start_ns": 0},
}


class FakeServer:
    def __init__(self) -> None:
        self.registrations: list[dict[str, Any]] = []
        self.uids: dict[str, str] = {}
        self.stored: dict[str, bytes] = {}
        self.completed: list[str] = []
        self.broken_checks: set[str] = set()
        self.always_breaks: set[str] = set()  # a check that breaks off however often the file is completed
        self.put_failures = 0
        self.sidecar_answers = ["valid"]  # one per look, the last one stays
        self.checks_take = 0  # looks at the recording before a completed file is verified
        self.closed = False
        self.recording_uid = RECORDING_UID
        self.failed_looks = 0  # looks at the recording in which a restarted check still reads as failed
        respx.post(RECORDINGS).mock(side_effect=self.register)
        respx.get(f"{RECORDINGS}{RECORDING_UID}/").mock(side_effect=lambda _r: self.answer(grants=False))
        respx.post(f"{RECORDINGS}{RECORDING_UID}/done/").mock(side_effect=lambda _r: self.answer(grants=False))
        respx.post(url__regex=rf"{BASE_URL}/vendor-intakes/uploads/[^/]+/complete/").mock(side_effect=self.complete)
        respx.put(url__startswith=R2).mock(side_effect=self.put)

    def register(self, request: httpx.Request) -> httpx.Response:
        self.registrations.append(json.loads(request.content))
        for file in self.registrations[-1]["files"]:
            self.uids.setdefault(file["path"], str(uuid4()))
        return self.answer(grants=True)

    def answer(self, *, grants: bool) -> httpx.Response:
        files = []
        for file in self.registrations[0]["files"]:
            name = file["path"]
            entry = {**file, "upload_uid": self.uids[name], "status": "verified", "reason": None}
            slow = name in self.completed and name.endswith(".json") and self.failed_looks > 0
            if slow or name in self.broken_checks or (name in self.always_breaks and name in self.completed):
                entry.update(status="failed", reason="processing_failed")
            elif name in self.completed and self.checks_take:
                entry["status"] = "received"
            elif name not in self.completed:
                entry["status"] = "awaiting_upload"
                if grants and not self.closed:
                    url = f"{R2}/bucket/{name}?grant={len(self.registrations)}"
                    entry.update(method="PUT", url=url, headers={"If-None-Match": "*"})
            files.append(entry)
        self.checks_take = max(0, self.checks_take - (not grants))
        self.failed_looks = max(0, self.failed_looks - (not grants))
        sidecar = self.sidecar_answers[0] if len(self.sidecar_answers) == 1 else self.sidecar_answers.pop(0)
        waiting = [f["path"] for f in files if f["status"] != "verified"]
        body = {
            "recording_uid": self.recording_uid,
            "intake_uid": str(uuid4()),
            "intake": "Field recordings",
            "recording": "take-1",
            "status": "awaiting_files" if waiting and not self.closed else "converting",
            "reason": None,
            "sidecar_status": sidecar,
            "sidecar_problems": [{"code": "schema", "path": "/clock", "message": "x"}] if sidecar == "invalid" else [],
            "warnings": [{"code": "low_rate", "path": "/imu", "message": "slow"}],
            "files_missing": waiting,
            "files": files,
            "a_field_added_later": 1,
        }
        return httpx.Response(200, json=body)

    def put(self, request: httpx.Request) -> httpx.Response:
        if self.put_failures:
            self.put_failures -= 1
            return httpx.Response(503)
        self.stored[request.url.path.rsplit("/", 1)[-1]] = request.content
        self.last_grant = request.url.params["grant"]
        return httpx.Response(200)

    def complete(self, request: httpx.Request) -> httpx.Response:
        uid = str(UUID(request.url.path.split("/")[-3]))
        name = next(n for n, u in self.uids.items() if u == uid)
        self.broken_checks.discard(name)
        self.completed.append(name)
        return httpx.Response(200, json={})


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    import avala._vendor_contribution as module

    monkeypatch.setattr(module, "sleep_backoff", lambda *args, **kwargs: None)
    monkeypatch.setattr("avala._vendor_recording._POLL_SECONDS", 0.0)


@pytest.fixture
def server() -> Any:
    with respx.mock:
        yield FakeServer()


def write(folder: Path, **changes: Any) -> Path:
    for name, data in FILES.items():
        (folder / name).write_bytes(data)
    path = folder / "take-1.json"
    path.write_text(json.dumps({**SIDECAR, **changes}))
    return path


def test_the_sidecar_names_everything_that_is_sent(server: FakeServer, tmp_path: Path) -> None:
    sidecar, sent = write(tmp_path), []
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_recording("Field recordings", sidecar, on_sent=sent.append)
    body = server.registrations[0]
    assert (body["intake"], body["recording"], body["owner"]) == ("Field recordings", "take-1", {"type": "user"})
    assert {f["path"]: f["role"] for f in body["files"]} == {
        "take-1.json": "sidecar",
        "imu.csv": "table",
        "frames.csv": "table",
        "mic.wav": "audio",
        "main.mp4": "video",
        "side.mp4": "video",
    }
    everything = {**FILES, "take-1.json": sidecar.read_bytes()}
    assert all(f["sha256"] == hashlib.sha256(everything[f["path"]]).hexdigest() for f in body["files"])
    assert server.stored == everything and sum(sent) == sum(map(len, everything.values()))
    # The videos are the large part, so a wrong sidecar is known before they are sent.
    assert server.completed[0] == "take-1.json" and server.completed[-2:] == ["main.mp4", "side.mp4"]
    assert len(server.registrations) == 1
    assert (result.status, result.recording_uid, result.files_missing) == ("converting", RECORDING_UID, [])
    assert result.warnings[0].code == "low_rate"


def test_a_failed_transfer_resumes_with_a_new_grant(server: FakeServer, tmp_path: Path) -> None:
    server.put_failures = 1
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert len(server.registrations) == 2 and server.registrations[0] == server.registrations[1]
    assert sorted(server.completed) == sorted([*FILES, "take-1.json"])


def test_the_primary_camera_is_listed_first(tmp_path: Path) -> None:
    path = tmp_path / "take.json"
    cameras = [{"id": "side", "file": "side.mp4"}, {"id": "main", "file": "main.mp4", "primary": True}]
    path.write_text(json.dumps({"recording_id": "take", "cameras": cameras}))
    _, files = read_manifest(str(path))
    assert [f.name for f in files if f.role == "video"] == ["main.mp4", "side.mp4"]


def test_a_retry_does_not_read_the_file_again(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import avala._vendor_recording as module

    server.put_failures, copies, snapshot = 3, [], module.hashed_snapshot
    monkeypatch.setattr(module, "hashed_snapshot", lambda path: (copies.append(path), snapshot(path))[1])
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert len(copies) == 2 * (len(FILES) + 1)  # once to register, once to send


def test_a_refused_sidecar_stops_before_any_video(server: FakeServer, tmp_path: Path) -> None:
    server.sidecar_answers = ["pending", "pending", "pending", "invalid"]
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(VendorSidecarInvalid, match="schema at /clock") as error:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert error.value.recording_uid == RECORDING_UID and error.value.problems[0]["code"] == "schema"
    assert "main.mp4" not in server.stored and "take-1.json" in server.stored


def test_no_video_is_sent_while_the_sidecar_has_no_verdict(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the videos in, a refused sidecar cannot be corrected (409 ``recording_manifest_conflict``)."""
    monkeypatch.setattr("avala._vendor_recording._SIDECAR_WAIT_SECONDS", 0.0)
    server.sidecar_answers = ["pending"]
    with Client(api_key=CLIENT_KEY) as client:
        with pytest.raises(VendorSidecarUnchecked, match="still being checked") as error:
            client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
        assert error.value.recording_uid == RECORDING_UID and not {"main.mp4", "side.mp4"} & set(server.stored)
        server.sidecar_answers = ["valid"]
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert sorted(server.completed) == sorted([*FILES, "take-1.json"])  # each file once, over both calls


def test_a_broken_check_of_the_sidecar_stops_at_once(server: FakeServer, tmp_path: Path) -> None:
    server.sidecar_answers = ["pending"]
    server.always_breaks = {"take-1.json"}
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(VendorSidecarUnchecked, match="processing_failed"):
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert not {"main.mp4", "side.mp4"} & set(server.stored)


def test_a_check_started_again_is_waited_for(server: FakeServer, tmp_path: Path) -> None:
    """The server shows the old failure until the new check is done (``vendor_intake.wake_upload``)."""
    server.broken_checks, server.failed_looks = {"take-1.json"}, 2
    server.sidecar_answers = ["pending"] * 4 + ["valid"]
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert {"main.mp4", "side.mp4"} <= set(server.stored)


def test_a_replaced_recording_gets_no_video_without_a_verdict(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first recording ran into its time limit during the wait; registering again made a new one."""
    monkeypatch.setattr("avala._vendor_recording._GRANT_SECONDS", -1.0)  # every file registers again
    put = server.put

    def put_then_replace(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("mic.wav"):  # the last file before the videos
            server.recording_uid = str(uuid4())
        return put(request)

    respx.put(url__startswith=R2).mock(side_effect=put_then_replace)
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(RuntimeError, match="replaced this recording"):
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert "mic.wav" in server.stored and not {"main.mp4", "side.mp4"} & set(server.stored)


def test_it_returns_while_the_server_still_checks_the_files(server: FakeServer, tmp_path: Path) -> None:
    server.checks_take = 1000
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert result.status == "awaiting_files" and set(server.stored) == {*FILES, "take-1.json"}


def test_a_recording_that_takes_no_more_files_says_what_is_missing(server: FakeServer, tmp_path: Path) -> None:
    server.closed = True
    with Client(api_key=CLIENT_KEY) as client:
        result = client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert result.status == "converting" and "main.mp4" in result.files_missing and server.stored == {}


def test_a_storage_refusal_never_shows_the_signed_url(server: FakeServer, tmp_path: Path) -> None:
    respx.put(url__startswith=R2).mock(return_value=httpx.Response(403))
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(httpx.HTTPStatusError) as error:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    shown = f"{error.value} {error.value.request.url} {error.value.response.request.url}"
    assert "403" in shown and "grant=" not in shown


def test_an_old_grant_is_renewed_before_it_is_used(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import avala._vendor_recording as module

    clock = iter(range(0, 100_000, 100))  # each look at the clock is 100 s after the last
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
    assert len(server.registrations) > 1 and server.last_grant == str(len(server.registrations))


def test_what_the_server_holds_is_not_sent_again(server: FakeServer, tmp_path: Path) -> None:
    sidecar = write(tmp_path)
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", sidecar)
        server.stored.clear()
        server.completed.remove("imu.csv")
        server.broken_checks.add("imu.csv")
        done = len(server.completed)
        client.vendor_intake.upload_recording("Field recordings", sidecar)
    assert server.stored == {} and server.completed[done:] == ["imu.csv"]  # only its broken check is started again


@pytest.mark.parametrize(
    "changes",
    [
        {"cameras": [{"id": "a", "file": "../secret.mp4"}]},
        {"cameras": [{"id": "a", "file": "/etc/passwd"}]},
        {"imu": {"tables": [{"file": "sub/imu.csv"}]}},
        {"imu": {"tables": [{"file": "main.mp4"}]}},
        {"cameras": []},
        {"recording_id": None},
    ],
)
def test_a_sidecar_that_names_files_elsewhere_or_none_is_refused_locally(
    server: FakeServer, tmp_path: Path, changes: dict[str, Any]
) -> None:
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(ValueError):
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path, **changes))
    assert respx.calls.call_count == 0


def test_a_named_file_that_is_not_there_is_reported_before_anything_is_sent(server: FakeServer, tmp_path: Path) -> None:
    sidecar = write(tmp_path)
    (tmp_path / "imu.csv").unlink()
    with Client(api_key=CLIENT_KEY) as client, pytest.raises(FileNotFoundError, match="imu.csv"):
        client.vendor_intake.upload_recording("Field recordings", sidecar)
    assert respx.calls.call_count == 0


def test_a_file_that_changes_after_registration_is_refused(server: FakeServer, tmp_path: Path) -> None:
    sidecar = write(tmp_path)

    def on_sent(_bytes: int) -> None:
        (tmp_path / "main.mp4").write_bytes(b"edited")

    with Client(api_key=CLIENT_KEY) as client, pytest.raises(ValueError, match="main.mp4 changed"):
        client.vendor_intake.upload_recording("Field recordings", sidecar, on_sent=on_sent)
    assert "main.mp4" not in server.stored


async def test_the_async_client_does_the_same(server: FakeServer, tmp_path: Path) -> None:
    client = AsyncClient(api_key=CLIENT_KEY)
    try:
        result = await client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
        assert result.status == "converting" and set(server.stored) == {*FILES, "take-1.json"}
        assert (await client.vendor_intake.get_recording(RECORDING_UID)).recording == "take-1"
        assert (await client.vendor_intake.finish_recording(RECORDING_UID)).recording == "take-1"
    finally:
        await client.close()


def test_state_and_finish(server: FakeServer, tmp_path: Path) -> None:
    with Client(api_key=CLIENT_KEY) as client:
        client.vendor_intake.upload_recording("Field recordings", write(tmp_path))
        assert client.vendor_intake.get_recording(RECORDING_UID).sidecar_status == "valid"
        assert client.vendor_intake.finish_recording(RECORDING_UID).recording_uid == RECORDING_UID
