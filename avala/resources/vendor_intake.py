"""Vendor intake resource: upload a file to a named intake with one call."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from functools import partial
from typing import Any
from uuid import UUID

import httpx

from avala._vendor_contribution import retry_upload_operation, upload_to_intake
from avala.resources._base import BaseAsyncResource, BaseSyncResource
from avala.resources.datasets import _UPLOAD_TIMEOUTS, _intake_owner
from avala.types.vendor_intake import VendorUpload


def _prepare(
    intake: str, path: str | os.PathLike[str], remote_path: str | None, owner: str
) -> tuple[str, str, str, Any]:
    name = intake.strip()
    if not 1 <= len(name) <= 100:
        raise ValueError("An intake name must be between 1 and 100 characters.")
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
        data = retry_upload_operation(partial(self._transport.request, "GET", f"/vendor-intakes/uploads/{uid}/"))
        return VendorUpload.model_validate(data)


class AsyncVendorIntake(BaseAsyncResource):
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
        loop = asyncio.get_running_loop()

        def request(method: str, path: str, **kwargs: Any) -> Any:
            return asyncio.run_coroutine_threadsafe(self._transport.request(method, path, **kwargs), loop).result()

        status = await asyncio.to_thread(
            upload_to_intake,
            local,
            intake=name,
            remote_path=remote,
            owner=owner_body,
            request=request,
            timeout=httpx.Timeout(_UPLOAD_TIMEOUTS),
            on_sent=on_sent,
        )
        return VendorUpload.model_validate(status)

    async def get_upload(self, upload_uid: str) -> VendorUpload:
        """The current status of an upload, as the server observes it."""
        uid = UUID(str(upload_uid))
        data = await self._transport.request("GET", f"/vendor-intakes/uploads/{uid}/")
        return VendorUpload.model_validate(data)
