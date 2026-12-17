"""Bridge between LeRobot frames and Avala MCAP episodes (one LeRobot episode = one ``.mcap``).

Topic layout written for every frame, all with the frame's timestamp as ``log_time``:

==========================================  ==========================  ==========================
LeRobot feature                             MCAP topic                  message
==========================================  ==========================  ==========================
camera (``image``/``video``) ``a.b.c``      ``/a/b/c``                  ``foxglove.CompressedImage``
``video`` camera, ``video_mode="passthrough"``  ``/a/b/c``                  ``foxglove.CompressedVideo``
numeric ``a.b`` (vector or scalar)          ``/a/b``                    ``Struct {"data": [x, ...]}``
string ``a.b``                              ``/a/b``                    ``Struct {"data": "text"}``
``control_source`` / ``*.control_source``   ``/lerobot/control_source``  ``Struct {"data": "policy"}``
per-frame task text                         ``/lerobot/task``           ``Struct {"data": "text"}``
==========================================  ==========================  ==========================

``observation.state`` and ``action`` therefore keep the ``/observation/state`` and
``/action`` topics and the ``{"data": [floats]}`` Struct layout the importer has always
written. Every other non-image per-frame column — numeric or categorical, e.g.
``annotation.vendor.control_source``, ``episode_uuid``, ``failure_type`` — gets its
own topic, so nothing in the source is dropped.

``control_source`` (who was driving each frame: ``policy`` / ``teleop`` /
``intervention`` / ``hold``) lands on the stable topic :data:`CONTROL_SOURCE_TOPIC`
whatever the source column was called (``annotation.<vendor>.control_source`` is common),
so consumers need not know the vendor prefix. Only the first such column moves; any
further one keeps its own path-derived topic. Values are copied verbatim, never mapped
onto the vocabulary above.

By default every camera frame is JPEG-encoded. With ``video_mode="passthrough"``
(:func:`lerobot_to_mcap`) each ``video`` feature is instead carried as H.264
``foxglove.CompressedVideo`` (Annex-B, one access unit per frame, no B-frames, ``format``
``"h264"``, ``frame_id`` the feature key), copied from the source mp4 when it already
qualifies and re-encoded otherwise (see ``_video_passthrough``). Its messages use the same
per-frame timestamps as every other topic. ``image`` features stay JPEG.

Each file also carries one MCAP metadata record, :data:`METADATA_NAME`, holding the
source ``fps``, ``robot_type``, ``episode_index``, ``codebase_version`` and the exact
feature specs plus feature→topic map (JSON strings), so an export back to LeRobot
restores the original column names, dtypes, shapes and names.

Precision: ``Struct`` numbers are IEEE doubles. float16/32/64 and integers up to 2**53
round-trip exactly; larger 64-bit integers do not.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Union

from avala.converters.lerobot_v3 import _layout as L
from avala.converters.lerobot_v3._values import as_python_scalar, flat_numbers, to_hwc_uint8

__all__ = [
    "VIDEO_MODES",
    "CONTROL_SOURCE_TOPIC",
    "CONTROL_SOURCE_VALUES",
    "DEFAULT_CONTROL_SOURCE_COLUMN",
    "METADATA_NAME",
    "TASK_TOPIC",
    "TopicPlan",
    "build_frame",
    "feature_topic",
    "lerobot_to_mcap",
    "mcap_to_lerobot",
    "plan_topics",
    "write_episode_mcap",
]

CONTROL_SOURCE_TOPIC = "/lerobot/control_source"
TASK_TOPIC = "/lerobot/task"
METADATA_NAME = "avala.lerobot"
METADATA_SCHEMA = "avala.lerobot.mcap/1"
# The vocabulary seen in third-party v3 recordings; documentation only — values are
# carried verbatim and never validated against it.
CONTROL_SOURCE_VALUES = ("policy", "teleop", "intervention", "hold")
# Column name used when exporting a control source that has no recorded original name.
DEFAULT_CONTROL_SOURCE_COLUMN = "annotation.avala.control_source"
# How ``video`` features are written: per-frame JPEG (default) or H.264 CompressedVideo.
VIDEO_MODES = ("jpeg", "passthrough")


def feature_topic(key: str) -> str:
    """``observation.images.laptop`` -> ``/observation/images/laptop``."""
    return "/" + key.replace(".", "/")


def is_control_source(key: str) -> bool:
    return key == "control_source" or key.endswith(".control_source")


def _spec(features: Mapping[str, Any], key: str) -> Dict[str, Any]:
    spec = features.get(key)
    if not isinstance(spec, Mapping) or "dtype" not in spec:
        raise ValueError(f"feature {key!r} has no dtype in the dataset's features: {spec!r}")
    return dict(spec)


@dataclass
class TopicPlan:
    """Which feature goes to which topic, and how it is encoded."""

    cameras: Dict[str, str] = field(default_factory=dict)  # feature -> topic (CompressedImage)
    numeric: Dict[str, str] = field(default_factory=dict)  # feature -> topic (Struct list)
    strings: Dict[str, str] = field(default_factory=dict)  # feature -> topic (Struct str)
    specs: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # carried feature specs

    @property
    def topics(self) -> Dict[str, str]:
        return {**self.cameras, **self.numeric, **self.strings}

    @property
    def keys(self) -> List[str]:
        return list(self.topics)


def plan_topics(
    features: Mapping[str, Any],
    camera_keys: Sequence[str],
    state_keys: Sequence[str] = (),
) -> TopicPlan:
    """Map every carried feature to a topic.

    ``camera_keys`` are the selected cameras (unselected visual features are not
    carried). ``state_keys`` must exist and be numeric; every other non-visual,
    non-bookkeeping feature is carried as well.
    """
    plan = TopicPlan()
    for key in camera_keys:
        plan.cameras[key] = feature_topic(key)
        plan.specs[key] = _spec(features, key)
    control_assigned = False
    ordered = list(dict.fromkeys([*state_keys, *features]))
    for key in ordered:
        if key in L.BOOKKEEPING_KEYS or key == L.TASK_KEY:
            continue
        spec = _spec(features, key)
        dtype = str(spec["dtype"])
        if dtype in L.VISUAL_DTYPES or key in plan.cameras:
            if key in state_keys:  # checked first, so a selected camera never satisfies it
                raise ValueError(f"state key {key!r} is a {dtype} feature, not a numeric vector")
            continue
        if dtype == "string":
            if key in state_keys:
                raise ValueError(f"state key {key!r} is a string feature, not a numeric vector")
            if is_control_source(key) and not control_assigned:
                plan.strings[key] = CONTROL_SOURCE_TOPIC
                control_assigned = True
            else:
                plan.strings[key] = feature_topic(key)
        else:
            plan.numeric[key] = feature_topic(key)
        plan.specs[key] = spec
    # Keep the source column order (an export restores it).
    plan.specs = {k: plan.specs[k] for k in features if k in plan.specs}
    seen: Dict[str, str] = {TASK_TOPIC: "<task>"}
    for key, topic in plan.topics.items():
        if topic in seen:
            raise ValueError(f"features {seen[topic]!r} and {key!r} would both be written to topic {topic!r}")
        seen[topic] = key
    return plan


def build_frame(sample: Mapping[str, Any], plan: TopicPlan, fps: float) -> Dict[str, Any]:
    """Convert one LeRobot sample (library or core reader) into a writer frame dict."""
    images = {topic: to_hwc_uint8(sample[key]) for key, topic in plan.cameras.items() if key in sample}
    structs: Dict[str, Any] = {}
    for key, topic in plan.numeric.items():
        if key in sample:
            structs[topic] = {"data": [float(x) if not isinstance(x, bool) else x for x in flat_numbers(sample[key])]}
    for key, topic in plan.strings.items():
        if key in sample:
            value = as_python_scalar(sample[key])
            if not isinstance(value, str):
                raise ValueError(f"string feature {key!r} has a non-string value {value!r}")
            structs[topic] = {"data": value}
    task = sample.get(L.TASK_KEY)
    if isinstance(task, str) and task:
        structs[TASK_TOPIC] = {"data": task}

    ts = sample.get("timestamp")
    if ts is not None:
        timestamp_ns = int(float(as_python_scalar(ts)) * 1_000_000_000)
    else:
        frame_index = float(as_python_scalar(sample.get("frame_index", 0)))
        timestamp_ns = int(frame_index / fps * 1_000_000_000)
    return {"timestamp_ns": timestamp_ns, "images": images, "structs": structs}


def _jsonable_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(dict(spec), default=lambda o: list(o) if isinstance(o, tuple) else str(o)))
    out["shape"] = [int(x) for x in spec.get("shape", [])]
    return dict(out)


def episode_metadata(
    plan: TopicPlan,
    *,
    fps: float,
    episode_index: int,
    robot_type: Optional[str],
    codebase_version: Optional[str],
    video_modes: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """The :data:`METADATA_NAME` record for one episode (all values are strings, per MCAP).

    ``video_modes`` (camera key -> ``passthrough`` / ``transcoded``) is recorded only when
    cameras were written as ``CompressedVideo``.
    """
    record = {
        "schema": METADATA_SCHEMA,
        "codebase_version": str(codebase_version or ""),
        "fps": repr(float(fps)),
        "robot_type": robot_type or "",
        "episode_index": str(int(episode_index)),
        "features": json.dumps({k: _jsonable_spec(v) for k, v in plan.specs.items()}),
        "topics": json.dumps({k: plan.topics[k] for k in plan.specs}),
        "task_topic": TASK_TOPIC,
    }
    if video_modes:
        record["video_modes"] = json.dumps(dict(video_modes))
    return record


def write_episode_mcap(
    out_path: Union[str, Path],
    frames: Iterable[Dict[str, Any]],
    *,
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    """Write ``frames`` to an MCAP file at ``out_path``; return the frame count.

    Each frame is a self-describing dict::

        {
            "timestamp_ns": int,                       # nanoseconds, monotonic
            "images":  {topic: np.ndarray HWC uint8},  # one entry per camera
            "videos":  {topic: bytes},                 # optional: H.264 Annex-B access unit
            "structs": {topic: dict},                  # e.g. {"data": [floats]} / {"data": "teleop"}
        }

    Camera arrays are JPEG-encoded into ``foxglove.CompressedImage``; ``videos`` entries
    are written as-is into ``foxglove.CompressedVideo`` (``format="h264"``); struct payloads
    become ``google.protobuf.Struct`` messages. ``mcap_protobuf`` auto-registers the
    protobuf schemas (with the FileDescriptorSet the viewer needs) and writes the summary
    section the server parser requires. ``metadata`` is stored as one
    :data:`METADATA_NAME` metadata record.
    """
    from io import BytesIO

    from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
    from google.protobuf.struct_pb2 import Struct
    from mcap_protobuf.writer import Writer
    from PIL import Image

    count = 0
    with open(out_path, "wb") as fh, Writer(fh) as writer:
        for frame in frames:
            t_ns = int(frame["timestamp_ns"])
            sec, nsec = divmod(t_ns, 1_000_000_000)

            for topic, arr in (frame.get("images") or {}).items():
                buf = BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG", quality=95)
                msg = CompressedImage()
                msg.timestamp.seconds = sec
                msg.timestamp.nanos = nsec
                msg.frame_id = topic.strip("/").replace("/", ".")
                msg.format = "jpeg"
                msg.data = buf.getvalue()
                writer.write_message(topic=topic, message=msg, log_time=t_ns, publish_time=t_ns)

            for topic, access_unit in (frame.get("videos") or {}).items():
                from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo

                video = CompressedVideo()
                video.timestamp.seconds = sec
                video.timestamp.nanos = nsec
                video.frame_id = topic.strip("/").replace("/", ".")
                video.format = "h264"
                video.data = bytes(access_unit)
                writer.write_message(topic=topic, message=video, log_time=t_ns, publish_time=t_ns)

            for topic, payload in (frame.get("structs") or {}).items():
                struct = Struct()
                struct.update(payload)
                writer.write_message(topic=topic, message=struct, log_time=t_ns, publish_time=t_ns)

            count += 1
        if metadata is not None and count:
            # mcap_protobuf's Writer wraps mcap's Writer; metadata records go on the inner one.
            writer._writer.add_metadata(METADATA_NAME, metadata)
    return count


def _with_videos(frames: Iterable[Dict[str, Any]], tracks: Mapping[str, Sequence[bytes]]) -> Iterator[Dict[str, Any]]:
    """Attach access unit ``i`` of every video track to writer frame ``i``."""
    count = 0
    for i, frame in enumerate(frames):
        if tracks:
            short = [topic for topic, packets in tracks.items() if i >= len(packets)]
            if short:
                raise ValueError(f"{short[0]}: fewer video access units than frames")
            frame["videos"] = {topic: packets[i] for topic, packets in tracks.items()}
        count += 1
        yield frame
    for topic, packets in tracks.items():
        if len(packets) != count:
            raise ValueError(f"{topic}: {len(packets)} video access units for {count} frames")


def lerobot_to_mcap(
    root: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    episodes: Optional[Sequence[int]] = None,
    camera_keys: Optional[Sequence[str]] = None,
    state_keys: Optional[Sequence[str]] = None,
    fps: Optional[float] = None,
    video_mode: str = "jpeg",
) -> List[Path]:
    """Convert a local LeRobot v3 dataset to one ``episode_XXXXXX.mcap`` per episode.

    Torch-free (uses :class:`~avala.converters.lerobot_v3.reader.LeRobotV3Dataset`).
    Returns the written paths, in episode order. Empty episodes are skipped.

    ``video_mode="jpeg"`` (default) writes every camera frame as a JPEG
    ``CompressedImage``. ``"passthrough"`` writes each ``video`` feature as H.264
    ``CompressedVideo`` instead — copied from the source mp4 when it is H.264 without
    B-frames and the episode starts on a keyframe, re-encoded with ffmpeg otherwise — which
    is typically an order of magnitude smaller. ``image`` features stay JPEG either way.
    """
    from avala.converters.lerobot_v3._video_passthrough import episode_video_track
    from avala.converters.lerobot_v3.reader import LeRobotV3Dataset

    if video_mode not in VIDEO_MODES:
        raise ValueError(f"video_mode must be one of {VIDEO_MODES}, got {video_mode!r}")
    if fps is not None and not (math.isfinite(float(fps)) and float(fps) > 0):
        raise ValueError(f"fps must be a finite positive number, got {fps!r}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with LeRobotV3Dataset(root) as ds:
        cameras = list(camera_keys) if camera_keys is not None else ds.camera_keys
        unknown = [k for k in cameras if k not in ds.camera_keys]
        if unknown:
            raise ValueError(f"unknown camera keys {unknown}; available cameras: {sorted(ds.camera_keys)}")
        states = list(state_keys) if state_keys is not None else []
        missing = [k for k in states if k not in ds.features]
        if missing:
            raise ValueError(f"unknown state keys {missing}; available features: {sorted(ds.features)}")
        plan = plan_topics(ds.features, cameras, states)
        rate = float(fps if fps is not None else ds.fps)
        video_cams = (
            [k for k in plan.cameras if ds.features[k]["dtype"] == "video"] if video_mode == "passthrough" else []
        )
        read_keys = [k for k in plan.keys if k not in video_cams]
        selected = list(episodes) if episodes is not None else [int(e["episode_index"]) for e in ds.episodes]
        paths: List[Path] = []
        for ep in selected:
            path = out / f"episode_{ep:06d}.mcap"
            tracks: Dict[str, Any] = {}
            modes: Dict[str, str] = {}
            opened: List[Any] = []
            try:
                if video_cams:
                    stamps = [float(as_python_scalar(r["timestamp"])) for r in ds.iter_frames(ep, keys=[])]
                    for key in video_cams:
                        track = episode_video_track(ds, ep, key, stamps)
                        opened.append(track)
                        tracks[plan.cameras[key]] = track.packets
                        modes[key] = track.mode
                meta = episode_metadata(
                    plan,
                    fps=rate,
                    episode_index=ep,
                    robot_type=ds.robot_type,
                    codebase_version=str(ds.info.get("codebase_version")),
                    video_modes=modes,
                )
                frames = _with_videos((build_frame(s, plan, rate) for s in ds.iter_frames(ep, keys=read_keys)), tracks)
                # Write in a private directory beside the target (same filesystem, unique to
                # this call) and rename only a complete, non-empty episode, so a failed or
                # empty run never clobbers an existing file and nobody reads a half-written one.
                staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=out))
                partial = staging / path.name
                try:
                    written = write_episode_mcap(partial, frames, metadata=meta)
                    if written > 0:
                        if path.exists():  # a rerun keeps the existing file's permissions
                            shutil.copymode(path, partial)
                        os.replace(partial, path)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
            finally:
                for track in opened:
                    track.close()
            if written > 0:
                paths.append(path)
        return paths


# MCAP -> LeRobot v3 lives in ``_mcap_export`` (it needs the constants above).
from avala.converters.lerobot_v3._mcap_export import mcap_to_lerobot  # noqa: E402
