from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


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


class VendorRecordingProblem(BaseModel):
    """One thing wrong with a recording. ``code`` is stable, ``path`` points into the sidecar."""

    code: str
    path: str = ""
    message: str = ""


class VendorRecordingFile(BaseModel):
    """One file of a recording. ``status`` and ``reason`` are those of :class:`VendorUpload`."""

    role: str
    path: str
    size: int
    sha256: str
    status: str
    upload_uid: Optional[str] = None
    reason: Optional[str] = None


class VendorRecording(BaseModel):
    """A recording of several files, as the server last observed it.

    ``status`` is one of ``awaiting_files``, ``converting``, ``converted`` or ``failed``. ``sidecar_status`` is one of
    ``pending``, ``valid`` (accepted, not yet used), ``ok``, ``warnings``, ``invalid`` or ``missing``: the last two mean
    that only the first video was converted, without sensor data. ``sidecar_problems`` and ``warnings`` say why.
    """

    recording_uid: str
    intake_uid: str
    intake: str
    recording: str
    status: str
    sidecar_status: str
    reason: Optional[str] = None
    detail: Optional[str] = None
    message: Optional[str] = None
    sidecar_problems: List[VendorRecordingProblem] = Field(default_factory=list)
    warnings: List[VendorRecordingProblem] = Field(default_factory=list)
    cameras: List[str] = Field(default_factory=list)
    imu_samples: Dict[str, int] = Field(default_factory=dict)
    frame_timing: Dict[str, str] = Field(default_factory=dict)
    time_sync: Optional[str] = None
    files_missing: List[str] = Field(default_factory=list)
    files: List[VendorRecordingFile] = Field(default_factory=list)
