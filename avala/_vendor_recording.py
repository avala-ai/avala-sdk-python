"""Send one recording (videos, sidecar JSON, CSV tables, audio) to a named vendor intake."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

from avala._managed_upload import transfer_managed_upload
from avala._paths import encode_path_segment
from avala._vendor_contribution import hashed_snapshot, retry_upload_operation

_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
#: The videos go last: they are large, and a sidecar the server refuses is found before they are sent.
_ORDER = ("sidecar", "table", "audio", "video")
#: An upload URL lives for five minutes. A file whose URL is older than this gets a new one before it is sent.
_GRANT_SECONDS = 120.0
#: How long to wait for the server's verdict on the sidecar. No video is sent without it.
_SIDECAR_WAIT_SECONDS = 600.0
_POLL_SECONDS = 2.0


class VendorSidecarInvalid(ValueError):
    """The server refused the sidecar, and no video was sent. Correct it and upload the recording again.

    ``problems`` holds one ``code``, ``path`` and ``message`` per mistake.
    """

    def __init__(self, recording_uid: str, problems: list[dict[str, Any]]) -> None:
        self.recording_uid = recording_uid
        self.problems = problems
        listed = "; ".join(f"{p.get('code')} at {p.get('path') or '/'}: {p.get('message')}" for p in problems[:5])
        super().__init__(f"The sidecar was refused, so no video was sent. {listed}")


class VendorSidecarUnchecked(RuntimeError):
    """The server has not said yet whether the sidecar is right, and no video was sent. Call the upload again later.

    The next call continues from here: files the server holds are not sent again.
    """

    def __init__(self, recording_uid: str, reason: str) -> None:
        self.recording_uid = recording_uid
        super().__init__(f"{reason} No video was sent. Upload the recording again to continue.")


@dataclass(frozen=True)
class _File:
    role: str
    name: str
    path: str


def _items(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def read_manifest(sidecar_path: str) -> tuple[str, list[_File]]:
    """The recording's id and every file the sidecar names. They must lie next to the sidecar."""
    with open(sidecar_path, "rb") as file:
        try:
            sidecar = json.load(file)
        except ValueError as exc:
            raise ValueError(f"{sidecar_path} is not valid JSON: {exc}") from None
    if not isinstance(sidecar, dict) or not isinstance(sidecar.get("recording_id"), str):
        raise ValueError("The sidecar must be a JSON object with a recording_id.")
    roles: dict[Any, str] = {os.path.basename(sidecar_path): "sidecar"}

    def add(role: str, owner: Any, where: str) -> None:
        name = owner.get("file") if isinstance(owner, dict) else None
        # Only a plain name: a path would read, and send, a file from somewhere else on this computer.
        if not isinstance(name, str) or not _FILE_NAME.fullmatch(name):
            raise ValueError(f"{where} must name a file next to the sidecar: letters, digits, dot, dash, underscore.")
        if roles.setdefault(name, role) != role:
            raise ValueError(f"The sidecar uses {name} both as {roles[name]} and as {role}.")

    if not _FILE_NAME.fullmatch(os.path.basename(sidecar_path)):
        raise ValueError("The sidecar's file name may hold only letters, digits, dot, dash and underscore.")
    cameras = _items(sidecar.get("cameras"))
    if not cameras:
        raise ValueError("The sidecar names no camera.")
    # The primary camera first: if the sensor data cannot be used, the server converts the first video only.
    order = sorted(enumerate(cameras), key=lambda item: not (isinstance(item[1], dict) and item[1].get("primary")))
    for index, camera in order:
        add("video", camera, f"cameras[{index}].file")
        frames = camera.get("frames")
        if isinstance(frames, dict) and "table" in frames:
            add("table", frames["table"], f"cameras[{index}].frames.table.file")
    imu = sidecar.get("imu")
    for index, table in enumerate(_items(imu.get("tables")) if isinstance(imu, dict) else []):
        add("table", table, f"imu.tables[{index}].file")
    if "audio" in sidecar:
        add("audio", sidecar["audio"], "audio.file")
    folder = os.path.dirname(sidecar_path)
    files = [_File(role, name, os.path.join(folder, name)) for name, role in roles.items()]
    return sidecar["recording_id"], sorted(files, key=lambda f: _ORDER.index(f.role))


def upload_recording(
    sidecar_path: str,
    *,
    intake: str,
    owner: dict[str, str],
    request: Callable[..., Any],
    timeout: httpx.Timeout,
    on_sent: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Register the recording, send each file the server does not hold yet, and return the recording's state.

    Registering the same files again returns the same recording, so every step is safe to repeat.
    """
    recording_id, files = read_manifest(sidecar_path)
    # One private copy at a time. Videos are large, and copies of all of them could fill the disk.
    digests: dict[str, tuple[int, str]] = {}
    for file in files:
        with hashed_snapshot(file.path) as (_snapshot, size, sha256):
            digests[file.name] = (size, sha256)
    payload = {
        "intake": intake,
        "owner": owner,
        "recording": recording_id,
        "files": [
            {"role": f.role, "path": f.name, "size": digests[f.name][0], "sha256": digests[f.name][1]} for f in files
        ],
    }

    def register() -> tuple[dict[str, Any], float]:
        state = request("POST", "/vendor-intakes/recordings/", json=payload)
        return state, time.monotonic()

    granted: list[tuple[dict[str, Any], float]] = [retry_upload_operation(register)]
    recording_uid = UUID(str(granted[0][0]["recording_uid"]))

    restarted: set[str] = set()  # files whose check this call started again

    def entry(file: _File) -> dict[str, Any]:
        """The server's word on this file, with an upload URL that is still fresh."""
        if not granted or time.monotonic() - granted[0][1] > _GRANT_SECONDS:
            renewed = register()
            if UUID(str(renewed[0]["recording_uid"])) != recording_uid:
                # The server closed the first one meanwhile. The new one's sidecar has no verdict yet.
                raise RuntimeError(
                    "The server replaced this recording while it was being sent. Upload it again to continue."
                )
            granted[:] = [renewed]
        found: dict[str, Any] = next(f for f in granted[0][0]["files"] if f["path"] == file.name)
        return found

    def is_wanted(found: dict[str, Any]) -> bool:
        return "method" in found and found["status"] == "awaiting_upload"

    def endpoint(found: dict[str, Any]) -> str:
        return f"/vendor-intakes/uploads/{UUID(str(found['upload_uid']))}"

    def send(file: _File) -> None:
        found = retry_upload_operation(lambda: entry(file))
        if not is_wanted(found):  # the server holds it, or takes no more files for this recording
            if found["status"] == "failed" and granted[0][0]["status"] == "awaiting_files" and found.get("upload_uid"):
                # Its check broke off: this starts it again.
                retry_upload_operation(lambda: request("POST", f"{endpoint(found)}/complete/", json={}))
                restarted.add(file.name)
            return
        with hashed_snapshot(file.path) as (snapshot, size, sha256):
            if (size, sha256) != digests[file.name]:
                raise ValueError(f"{file.name} changed while the recording was being sent. Upload it again.")

            def transfer() -> None:
                current = entry(file)
                if not is_wanted(current):
                    return
                try:
                    transfer_managed_upload(
                        snapshot,
                        current,
                        request=request,
                        timeout=timeout,
                        cancelled=lambda: False,
                        upload_endpoint=endpoint(current),
                        on_sent=on_sent,
                    )
                except Exception:
                    granted.clear()  # a retry resumes from what the server holds now
                    raise

            retry_upload_operation(transfer)

    def read_state() -> dict[str, Any]:
        state: dict[str, Any] = retry_upload_operation(
            lambda: request("GET", f"/vendor-intakes/recordings/{encode_path_segment(recording_uid, 'recording_uid')}/")
        )
        return state

    videos = [file for file in files if file.role == "video"]
    for file in files:
        if file.role != "video":
            send(file)
    if all(is_wanted(retry_upload_operation(lambda file=file: entry(file))) for file in videos):  # type: ignore[misc]
        # Nothing large was sent yet, and a refused sidecar can still be replaced under the same name.
        deadline = time.monotonic() + _SIDECAR_WAIT_SECONDS
        state = read_state()
        while state["sidecar_status"] == "pending":
            # Never send the videos without a verdict: once they are in, a refused sidecar cannot be corrected.
            check = next(f for f in state["files"] if f["role"] == "sidecar")
            # A check started again above still reads as failed until it is done.
            if check["status"] == "failed" and check["path"] not in restarted:
                raise VendorSidecarUnchecked(
                    str(recording_uid), f"The check of the sidecar broke off ({check.get('reason')})."
                )
            if time.monotonic() >= deadline:
                raise VendorSidecarUnchecked(str(recording_uid), "The sidecar is still being checked.")
            time.sleep(_POLL_SECONDS)
            state = read_state()
        if state["sidecar_status"] == "invalid":
            raise VendorSidecarInvalid(str(recording_uid), state.get("sidecar_problems") or [])
    for file in videos:
        send(file)
    return read_state()
