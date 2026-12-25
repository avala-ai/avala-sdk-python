"""Vendor intake resource: upload a file to a named intake with one call."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from functools import partial
from typing import Any
from uuid import UUID

import httpx

from avala._paths import encode_path_segment
from avala._vendor_contribution import retry_upload_operation, upload_to_intake
from avala._vendor_recording import upload_recording
from avala.resources._base import BaseAsyncResource, BaseSyncResource
from avala.resources.datasets import _UPLOAD_TIMEOUTS, _intake_owner
from avala.types.vendor_intake import VendorRecording, VendorUpload


def _intake_name(intake: str) -> str:
    name = intake.strip()
    if not 1 <= len(name) <= 100:
        raise ValueError("An intake name must be between 1 and 100 characters.")
    return name


def _prepare(
    intake: str, path: str | os.PathLike[str], remote_path: str | None, owner: str
) -> tuple[str, str, str, Any]:
    name = _intake_name(intake)
    local = os.fspath(path)
    # The intake keeps the name the file is sent under; by default that is the file's own name.
    remote = remote_path if remote_path is not None else os.path.basename(local)
    if not remote:
        raise ValueError("The file needs a name inside the intake; pass remote_path.")
    return name, local, remote, _intake_owner(owner)


class VendorIntake(BaseSyncResource):
    def upload_file(
        self,
        intake: str,
        path: str | os.PathLike[str],
        *,
        remote_path: str | None = None,
        owner: str = "me",
        on_sent: Callable[[int], None] | None = None,
    ) -> VendorUpload:
        """Upload one file to the named intake, creating the intake if it does not exist, and return its status.

        The call returns once the server has the whole file and has started checking it, so the status is usually
        ``received``; use :meth:`get_upload` to follow it through ``verified`` and ``converted``. Sending the same
        file again returns the same upload and sends only what the server does not already hold.

        ``owner`` is ``"me"`` (your own account, the default) or the uid of an organization you may edit.
        ``remote_path`` is the name the file has inside the intake; it defaults to the file's own name.
        """
        name, local, remote, owner_body = _prepare(intake, path, remote_path, owner)
        status = upload_to_intake(
            local,
            intake=name,
            remote_path=remote,
            owner=owner_body,
            request=self._transport.request,
            timeout=httpx.Timeout(_UPLOAD_TIMEOUTS),
            on_sent=on_sent,
        )
        return VendorUpload.model_validate(status)

    def get_upload(self, upload_uid: str) -> VendorUpload:
        """The current status of an upload, as the server observes it."""
        uid = UUID(str(upload_uid))
        data = retry_upload_operation(
            partial(self._transport.request, "GET", f"/vendor-intakes/uploads/{encode_path_segment(uid, 'uid')}/")
        )
        return VendorUpload.model_validate(data)

    def upload_recording(
        self,
        intake: str,
        sidecar_path: str | os.PathLike[str],
        *,
        owner: str = "me",
        on_sent: Callable[[int], None] | None = None,
    ) -> VendorRecording:
        """Upload one recording: its videos together with their IMU, frame times, calibration and audio.

        ``sidecar_path`` is the recording's sidecar JSON. It names every other file, and they must lie in the same
        folder. All of them become one capture. The sidecar is checked before any video is sent: a refused one raises
        :class:`avala.types.VendorSidecarInvalid`, and you can correct it and call this again. If there is no verdict
        within ten minutes, or the check breaks off, it raises :class:`avala.types.VendorSidecarUnchecked`: call this
        again to continue.

        The call returns when the bytes are sent. The server then checks them, so the status is usually still
        ``awaiting_files``; use :meth:`get_recording` to follow it until it is ``converted`` or ``failed``. Sending the
        same recording again sends only what is missing. A recording whose conversion has started takes no more files:
        ``files_missing`` then lists what it was made without.
        """
        state = upload_recording(
            os.fspath(sidecar_path),
            intake=_intake_name(intake),
            owner=_intake_owner(owner),
            request=self._transport.request,
            timeout=httpx.Timeout(_UPLOAD_TIMEOUTS),
            on_sent=on_sent,
        )
        return VendorRecording.model_validate(state)

    def get_recording(self, recording_uid: str) -> VendorRecording:
        """The current state of a recording, as the server observes it."""
        uid = UUID(str(recording_uid))
        data = retry_upload_operation(
            partial(self._transport.request, "GET", f"/vendor-intakes/recordings/{encode_path_segment(uid, 'uid')}/")
        )
        return VendorRecording.model_validate(data)

    def finish_recording(self, recording_uid: str) -> VendorRecording:
        """Convert a recording with the files that arrived. Needed only when a registered file will never be sent."""
        uid = UUID(str(recording_uid))
        data = retry_upload_operation(
            partial(
                self._transport.request,
                "POST",
                f"/vendor-intakes/recordings/{encode_path_segment(uid, 'uid')}/done/",
                json={},
            )
        )
        return VendorRecording.model_validate(data)


class AsyncVendorIntake(BaseAsyncResource):
    def _threadsafe_request(self) -> Callable[..., Any]:
        """The async transport for a worker thread: each call runs on the caller's loop."""
        loop = asyncio.get_running_loop()

        def request(method: str, path: str, **kwargs: Any) -> Any:
            return asyncio.run_coroutine_threadsafe(self._transport.request(method, path, **kwargs), loop).result()

        return request

    async def upload_file(
        self,
        intake: str,
        path: str | os.PathLike[str],
        *,
        remote_path: str | None = None,
        owner: str = "me",
        on_sent: Callable[[int], None] | None = None,
    ) -> VendorUpload:
        """Async form of :meth:`VendorIntake.upload_file`.

        The file is hashed and sent on a worker thread, so the event loop is never blocked by disk or by a
        multi-gigabyte transfer; each API call is made on the caller's loop through the async transport.
        """
        name, local, remote, owner_body = _prepare(intake, path, remote_path, owner)
        status = await asyncio.to_thread(
            upload_to_intake,
            local,
            intake=name,
            remote_path=remote,
            owner=owner_body,
            request=self._threadsafe_request(),
            timeout=httpx.Timeout(_UPLOAD_TIMEOUTS),
            on_sent=on_sent,
        )
        return VendorUpload.model_validate(status)

    async def get_upload(self, upload_uid: str) -> VendorUpload:
        """The current status of an upload, as the server observes it."""
        uid = UUID(str(upload_uid))
        data = await self._transport.request("GET", f"/vendor-intakes/uploads/{encode_path_segment(uid, 'uid')}/")
        return VendorUpload.model_validate(data)

    async def upload_recording(
        self,
        intake: str,
        sidecar_path: str | os.PathLike[str],
        *,
        owner: str = "me",
        on_sent: Callable[[int], None] | None = None,
    ) -> VendorRecording:
        """Async form of :meth:`VendorIntake.upload_recording`, on a worker thread like :meth:`upload_file`."""
        state = await asyncio.to_thread(
            upload_recording,
            os.fspath(sidecar_path),
            intake=_intake_name(intake),
            owner=_intake_owner(owner),
            request=self._threadsafe_request(),
            timeout=httpx.Timeout(_UPLOAD_TIMEOUTS),
            on_sent=on_sent,
        )
        return VendorRecording.model_validate(state)

    async def get_recording(self, recording_uid: str) -> VendorRecording:
        """The current state of a recording, as the server observes it."""
        uid = UUID(str(recording_uid))
        data = await self._transport.request("GET", f"/vendor-intakes/recordings/{encode_path_segment(uid, 'uid')}/")
        return VendorRecording.model_validate(data)

    async def finish_recording(self, recording_uid: str) -> VendorRecording:
        """Async form of :meth:`VendorIntake.finish_recording`."""
        uid = UUID(str(recording_uid))
        data = await self._transport.request(
            "POST", f"/vendor-intakes/recordings/{encode_path_segment(uid, 'uid')}/done/", json={}
        )
        return VendorRecording.model_validate(data)
