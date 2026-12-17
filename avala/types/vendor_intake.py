from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class VendorUpload(BaseModel):
    """One file sent to a vendor intake, as the server last observed it.

    ``status`` is one of ``awaiting_upload``, ``received``, ``verified``, ``converting``, ``converted`` or
    ``failed``. When it is ``failed``, ``reason`` is a stable code and ``detail`` says what to do about it.
    """

    upload_uid: str
    intake_uid: str
    intake: str
    path: str
    size: int
    sha256: str
    status: str
    reason: Optional[str] = None
    detail: Optional[str] = None
    complete: bool = False
