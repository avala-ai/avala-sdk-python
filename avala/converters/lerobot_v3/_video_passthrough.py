"""Carry a LeRobot ``video`` feature into MCAP as H.264 ``foxglove.CompressedVideo``.

Used by :func:`avala.converters.lerobot_v3.mcap.lerobot_to_mcap` with
``video_mode="passthrough"``. For one episode and one camera this returns one H.264
Annex-B access unit per LeRobot frame, in frame order, so the writer can emit one
``CompressedVideo`` message at each frame's own timestamp.

* **Copied** when the source stream is H.264 without B-frames, the episode's frames map
  one-to-one onto a contiguous run of packets (matched by presentation time, within half a
  frame, exactly as the frame reader matches decoded pictures), and that run starts on an
  IDR picture. Episodes that share one mp4 are selected by their
  ``from_timestamp`` offset; packets outside the episode are never written.
* **Transcoded** otherwise (another codec, B-frames, an episode that starts mid-GOP, or a
  frame/packet mismatch): the frames the reader decodes for this episode are re-encoded by
  ``ffmpeg`` to H.264 with no B-frames, one output picture per input frame (checked).

MP4 packets are length-prefixed (AVCC); they are rewritten to Annex-B start codes, and the
SPS/PPS from the stream's ``avcC`` record are put in front of every IDR access unit so each
keyframe is decodable on its own, as Avala capture recordings are.
"""

from __future__ import annotations

import bisect
import itertools
import shutil
import subprocess
import tempfile
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "EpisodeSpanError",
    "PacketSpool",
    "VideoTrack",
    "episode_video_track",
    "has_b_slice",
    "has_idr",
    "VIDEO_FORMAT",
]

VIDEO_FORMAT = "h264"
_START = b"\x00\x00\x00\x01"
# x264 settings for the transcode fallback: no B-frames (one packet decodes to one picture
# immediately, which the viewer's fast path needs) and a keyframe about every second so
# seeking stays cheap.
_TRANSCODE_CRF = "18"


class _NeedsTranscode(Exception):
    """The source cannot be copied as-is; the message says why."""


class PacketSpool:
    """Access units appended to an anonymous temporary file and read back by index.

    Keeps an episode's video out of memory: only offsets are held, so a long multi-camera
    episode costs disk, not RAM. Close it (or use it as a context manager) when done.
    """

    def __init__(self) -> None:
        self._file = tempfile.TemporaryFile(prefix="avala-lerobot-video-")
        self._index: List[Tuple[int, int]] = []
        self._end = 0

    def append(self, data: bytes) -> None:
        self._file.seek(self._end)
        self._file.write(data)
        self._index.append((self._end, len(data)))
        self._end += len(data)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> bytes:
        offset, size = self._index[i]
        self._file.seek(offset)
        data = self._file.read(size)
        if len(data) != size:
            raise OSError("short read from the video spool")
        return data

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "PacketSpool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@dataclass
class VideoTrack:
    """One camera of one episode: an Annex-B access unit per frame, spooled to disk."""

    packets: PacketSpool
    mode: str  # "passthrough" or "transcoded"
    reason: Optional[str] = None  # why it was transcoded

    def close(self) -> None:
        self.packets.close()


def _nal_units(data: bytes) -> List[bytes]:
    """Split an Annex-B byte string into NAL units (without start codes)."""
    units: List[bytes] = []
    i, n, start = 0, len(data), -1
    while i < n - 2:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            if start >= 0:
                units.append(data[start:i].rstrip(b"\x00"))
            i += 3
            start = i
        else:
            i += 1
    if start >= 0:
        units.append(data[start:])
    return [u for u in units if u]


def has_idr(access_unit: bytes) -> bool:
    return any(u[0] & 0x1F == 5 for u in _nal_units(access_unit))


def _ue_values(nal: bytes, count: int, skip_bytes: int = 1) -> Optional[List[int]]:
    """The first ``count`` ue(v) fields of a NAL after ``skip_bytes`` bytes, or None."""
    raw = bytearray()
    zeros = 0
    for b in nal[skip_bytes : skip_bytes + 32]:  # drop emulation-prevention bytes
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        raw.append(b)
        zeros = zeros + 1 if b == 0 else 0
    bits = "".join(f"{b:08b}" for b in raw)
    pos = 0
    values: List[int] = []
    for _ in range(count):
        lead = bits.find("1", pos) - pos
        if lead < 0 or pos + 2 * lead + 1 > len(bits):
            return None
        values.append(int(bits[pos + lead : pos + 2 * lead + 1], 2) - 1)
        pos += 2 * lead + 1
    return values


def _slice_type(nal: bytes) -> Optional[int]:
    """``slice_type % 5`` of a coded slice NAL (0=P, 1=B, 2=I, 3=SP, 4=SI), or None."""
    values = _ue_values(nal, 2)
    if values is None or values[1] > 9:  # H.264 slice_type is 0..9; anything else is damage
        return None
    return values[1] % 5


def has_b_slice(access_unit: bytes) -> bool:
    return any(u[0] & 0x1F in (1, 5) and _slice_type(u) == 1 for u in _nal_units(access_unit))


class _AnnexB:
    """Rewrite MP4 (AVCC) H.264 packets to Annex-B, with SPS/PPS before each IDR."""

    def __init__(self, extradata: Optional[bytes]) -> None:
        self.length_size = 0  # 0 = packets are already Annex-B
        self.parameter_sets = b""
        if extradata and extradata[0] == 1:
            if len(extradata) < 7:
                raise _NeedsTranscode("truncated avcC record")
            self.length_size = (extradata[4] & 0x03) + 1
            pos = 5
            sets: List[bytes] = []
            for count_mask in (0x1F, 0xFF):
                if pos >= len(extradata):
                    raise _NeedsTranscode("truncated avcC record")
                count = extradata[pos] & count_mask
                pos += 1
                for _ in range(count):
                    if pos + 2 > len(extradata):
                        raise _NeedsTranscode("truncated avcC record")
                    size = int.from_bytes(extradata[pos : pos + 2], "big")
                    pos += 2
                    if size == 0 or pos + size > len(extradata):
                        raise _NeedsTranscode("truncated avcC record")
                    sets.append(extradata[pos : pos + size])
                    pos += size
            self.parameter_sets = b"".join(_START + s for s in sets)
        elif extradata and extradata[:3] in (b"\x00\x00\x01", b"\x00\x00\x00"):
            self.parameter_sets = extradata
        # Parameter sets by id: in-band ones replace the stored entry with the same id.
        self.sps: Dict[int, bytes] = {}
        self.pps: Dict[int, Tuple[int, bytes]] = {}  # pps id -> (sps id, nal)
        for unit in _nal_units(self.parameter_sets):
            self._remember(unit)

    def _remember(self, unit: bytes) -> None:
        kind = unit[0] & 0x1F
        if kind == 7:
            ids = _ue_values(unit, 1, skip_bytes=4)  # after profile, constraints, level
            if ids is None:
                raise _NeedsTranscode("unreadable SPS")
            self.sps[ids[0]] = unit
        elif kind == 8:
            ids = _ue_values(unit, 2)
            if ids is None:
                raise _NeedsTranscode("unreadable PPS")
            self.pps[ids[0]] = (ids[1], unit)

    def convert(self, packet: bytes) -> bytes:
        if self.length_size == 0:
            units = _nal_units(packet)
        else:
            units = []
            pos, n = 0, len(packet)
            while pos < n:
                if pos + self.length_size > n:
                    raise _NeedsTranscode("malformed length-prefixed H.264 packet")
                size = int.from_bytes(packet[pos : pos + self.length_size], "big")
                pos += self.length_size
                if size == 0 or pos + size > n:
                    raise _NeedsTranscode("malformed length-prefixed H.264 packet")
                units.append(packet[pos : pos + size])
                pos += size
        kinds = [u[0] & 0x1F for u in units]
        for unit in units:
            self._remember(unit)
        if 5 in kinds:
            # Make every IDR decodable on its own: access-unit delimiter (if any) first, then
            # every SPS and PPS currently in force (later pictures may use another PPS id),
            # then the rest of the access unit.
            refs = _ue_values(units[kinds.index(5)], 3)
            if refs is None or refs[2] not in self.pps or self.pps[refs[2]][0] not in self.sps:
                raise _NeedsTranscode("an IDR picture references an SPS/PPS that is not available")
            lead = units[:1] if kinds[0] == 9 else []
            rest = [u for u, k in zip(units[len(lead) :], kinds[len(lead) :]) if k not in (7, 8)]
            sets = [self.sps[i] for i in sorted(self.sps)] + [self.pps[i][1] for i in sorted(self.pps)]
            units = lead + sets + rest
        return b"".join(_START + u for u in units)


def _video_path(ds: Any, ep: Any, key: str) -> Tuple[Path, float, Optional[float]]:
    from avala.converters.lerobot_v3.reader import video_file

    path = video_file(Path(ds.root), ds.info, ep, key)
    end = ep.get(f"videos/{key}/to_timestamp")
    return path, float(ep[f"videos/{key}/from_timestamp"]), None if end is None else float(end)


class EpisodeSpanError(ValueError):
    """A frame's nearest picture lies outside its episode's span of a shared video file."""


def _copy_packets(path: Path, targets: Sequence[float], fps: float, start: float, end: Optional[float]) -> PacketSpool:
    """Annex-B access units for ``targets`` (seconds in the file), or raise ``_NeedsTranscode``.

    Only packets inside the episode's ``[start, end)`` span of the file are eligible (with a
    small allowance for timestamp rounding). A row whose only nearby picture lies outside
    that span raises :class:`EpisodeSpanError`: re-encoding would borrow the neighbouring
    episode's picture, so the episode fails instead.
    """
    import av
    import av.error

    tolerance = 0.5 / fps
    slack = min(1e-3, 0.1 / fps)  # container timestamp rounding, far below a frame period
    low = start - slack
    high = (end - slack) if end is not None else float("inf")
    with av.open(str(path), format="mp4") as container, PacketSpool() as raw:  # never probe a playlist
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        if codec != VIDEO_FORMAT:
            raise _NeedsTranscode(f"source codec is {codec}, not h264")
        tb = stream.time_base
        if tb is None:
            raise _NeedsTranscode("video stream has no time base")
        if getattr(stream.codec_context, "has_b_frames", 0):
            raise _NeedsTranscode("the stream needs decoder reordering (has_b_frames)")
        converter = _AnnexB(bytes(stream.codec_context.extradata or b""))
        last = targets[-1] + tolerance
        try:
            container.seek(max(0, int((targets[0] - tolerance) / tb)), stream=stream, backward=True, any_frame=False)
        except (av.error.FFmpegError, OSError) as exc:
            raise _NeedsTranscode(f"cannot seek in the video ({exc})") from exc
        times: List[float] = []
        flagged: List[bool] = []
        for packet in container.demux(stream):
            if packet.size == 0:  # flush packet
                continue
            if packet.pts is None:
                # Skipping it could drop a reference picture a later copied packet needs.
                raise _NeedsTranscode("a video packet has no presentation time")
            t = float(packet.pts * tb)
            if times and t <= times[-1]:
                raise _NeedsTranscode("packets are reordered (the stream has B-frames)")
            if t > last + 1.0:  # a second past the episode: no reordered packet can still belong to it
                break
            times.append(t)
            # A corrupt packet would be written as an undecodable message; a discard-marked one
            # (edit list) is a reference the source decoder never presents. Only packets up to
            # the last selected one are judged (below), not the lookahead past the episode.
            flagged.append(bool(packet.is_corrupt or getattr(packet, "is_discard", False)))
            raw.append(bytes(packet))
        picked: List[int] = []
        for t in targets:
            i = bisect.bisect_left(times, t)
            near = [j for j in (i - 1, i) if 0 <= j < len(times)]
            if not near:
                raise _NeedsTranscode(f"no packet near t={t:.4f}s")
            best = min(near, key=lambda j: abs(times[j] - t))  # same rule as the frame reader
            if abs(times[best] - t) > tolerance:
                raise _NeedsTranscode(f"no packet within half a frame of t={t:.4f}s")
            if not low <= times[best] < high:
                raise EpisodeSpanError(
                    f"{path.name}: the picture nearest t={t:.4f}s lies outside the episode's span "
                    f"[{start:.4f}, {end if end is not None else float('inf'):.4f})"
                )
            picked.append(best)
        if any(b != a + 1 for a, b in zip(picked, picked[1:])):
            raise _NeedsTranscode("frames do not map one-to-one onto consecutive packets")
        if any(flagged[: picked[-1] + 1]):
            raise _NeedsTranscode("a video packet is marked corrupt or discard")
        out = PacketSpool()
        try:
            # Convert every packet from the seek keyframe on, in order, so in-band parameter
            # sets sent before the episode's first picture are known; keep only the picked.
            chosen = set(picked)
            for j in range(picked[-1] + 1):
                unit = converter.convert(raw[j])
                if j not in chosen:
                    continue
                if j == picked[0] and not has_idr(unit):
                    raise _NeedsTranscode("the episode does not start on an IDR picture")
                if not any(u[0] & 0x1F in (1, 5) for u in _nal_units(unit)):
                    raise _NeedsTranscode("a packet carries no coded picture")
                slices = [_slice_type(u) for u in _nal_units(unit) if u[0] & 0x1F in (1, 5)]
                if None in slices:
                    raise _NeedsTranscode("a slice header cannot be read (truncated packet?)")
                if 1 in slices:
                    raise _NeedsTranscode("the stream has B-slices")
                out.append(unit)
        except BaseException:
            out.close()
            raise
    return out


def _frame_time(frame: Any) -> float:
    return float(frame.time) if frame.time is not None else float(frame.pts * frame.time_base)


def _decode_from_before(stack: ExitStack, path: Path, first: float) -> Iterator[Any]:
    """Decoded pictures of ``path`` from a point at or before ``first`` (seconds), in order.

    Seeks to the keyframe before ``first`` instead of decoding from the top of the file, so
    converting every episode of a shared mp4 is not quadratic in the episode count. A seek
    can land late (with B-frames a keyframe's decode time can precede its presentation
    time) or fail outright; either way the file is reopened and decoded from the start.
    Pictures before ``first`` only ever become ``prev`` candidates, which the caller's span
    check still refuses. Always the MP4 demuxer: never probe a playlist.
    """
    import av
    import av.error

    container = stack.enter_context(av.open(str(path), format="mp4"))
    stream = container.streams.video[0]
    if first > 0 and stream.time_base is not None:
        try:
            container.seek(max(0, int(first / stream.time_base)), stream=stream, backward=True, any_frame=False)
            decoded = container.decode(stream)
            head = next(decoded, None)
            if head is not None and _frame_time(head) <= first:
                return itertools.chain([head], decoded)
        except (av.error.FFmpegError, OSError):
            pass
        container = stack.enter_context(av.open(str(path), format="mp4"))
        stream = container.streams.video[0]
    frames: Iterator[Any] = container.decode(stream)
    return frames


def _decoded_frames(
    path: Path, targets: Sequence[float], fps: float, start: float, end: Optional[float]
) -> Iterator[Any]:
    """Decoded RGB pictures for ``targets``, chosen like the frame reader (nearest within half
    a frame), but refusing any picture outside the episode's ``[start, end)`` span."""
    tolerance = 0.5 / fps
    slack = min(1e-3, 0.1 / fps)
    low, high = start - slack, (end - slack) if end is not None else float("inf")
    with ExitStack() as stack:
        decoded = _decode_from_before(stack, path, targets[0] - tolerance if targets else 0.0)
        prev: Optional[Tuple[float, Any]] = None
        nxt: Optional[Tuple[float, Any]] = None

        def pull() -> Optional[Tuple[float, Any]]:
            frame = next(decoded, None)
            if frame is None:
                return None
            return (_frame_time(frame), frame)

        for t in targets:
            if nxt is None:
                nxt = pull()
            while nxt is not None and nxt[0] < t:
                prev, nxt = nxt, pull()
            candidates = [c for c in (prev, nxt) if c is not None]
            if not candidates:
                raise ValueError(f"{path.name}: no decodable frames")
            best = min(candidates, key=lambda c: abs(c[0] - t))
            if abs(best[0] - t) > tolerance:
                raise ValueError(f"{path.name}: no frame within {tolerance:.4f}s of t={t:.4f}s")
            if not low <= best[0] < high:
                raise EpisodeSpanError(
                    f"{path.name}: the picture nearest t={t:.4f}s lies outside the episode's span "
                    f"[{start:.4f}, {end if end is not None else float('inf'):.4f})"
                )
            if getattr(best[1], "is_corrupt", False):  # never re-encode a damaged picture as a valid one
                raise ValueError(f"{path.name}: the decoded picture at t={best[0]:.4f}s is corrupt")
            yield best[1].to_ndarray(format="rgb24")


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("transcoding a LeRobot video to H.264 needs ffmpeg on PATH (with libx264)")
    return exe


def _transcode(frames: Iterator[Any], fps: float) -> PacketSpool:
    """Encode HWC uint8 RGB frames to H.264 (no B-frames); one access unit per frame.

    Frames are streamed into ffmpeg, never held together in memory. 4:2:0 H.264 needs even
    dimensions; odd ones are refused rather than padded, so the picture keeps the size its
    feature declares.
    """
    import av

    first = next(frames, None)
    if first is None:
        return PacketSpool()
    height, width = int(first.shape[0]), int(first.shape[1])
    if height % 2 or width % 2:
        raise ValueError(
            f"cannot re-encode {width}x{height} video to 4:2:0 H.264 (odd dimensions); use video_mode='jpeg'"
        )
    written = 0
    gop = str(max(1, int(round(fps))))
    with tempfile.TemporaryDirectory(prefix="avala-lerobot-video-") as tmp:
        out = Path(tmp) / "episode.mp4"
        log = Path(tmp) / "ffmpeg.log"
        cmd = [
            _ffmpeg(),
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            repr(float(fps)),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            _TRANSCODE_CRF,
            "-bf",
            "0",
            "-g",
            gop,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(out),
        ]
        with log.open("wb") as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
            assert proc.stdin is not None
            try:
                for frame in itertools.chain([first], frames):
                    if frame.shape[:2] != (height, width):
                        raise ValueError("video frames change size within the episode")
                    proc.stdin.write(frame.tobytes())
                    written += 1
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                code = proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed ({code}): {log.read_text(errors='replace').strip()[-2000:]}")
        packets = PacketSpool()
        try:
            with av.open(str(out)) as container:
                stream = container.streams.video[0]
                converter = _AnnexB(bytes(stream.codec_context.extradata or b""))
                for packet in container.demux(stream):
                    if packet.size:
                        packets.append(converter.convert(bytes(packet)))
            if len(packets) != written:
                raise RuntimeError(f"ffmpeg wrote {len(packets)} pictures for {written} frames")
            if not has_idr(packets[0]):
                raise RuntimeError("transcoded stream does not start on an IDR picture")
        except BaseException:
            packets.close()
            raise
    return packets


def episode_video_track(ds: Any, episode_index: int, key: str, timestamps: Sequence[float]) -> VideoTrack:
    """H.264 access units for video feature ``key`` of one episode, one per row timestamp.

    ``timestamps`` are the episode's row ``timestamp`` values (seconds from the episode
    start), in frame order.
    """
    if not timestamps:
        return VideoTrack(packets=PacketSpool(), mode="passthrough")
    back = next((i for i in range(1, len(timestamps)) if float(timestamps[i]) < float(timestamps[i - 1])), None)
    if back is not None:
        # Pictures are selected in one forward pass, and messages are written in row order.
        raise ValueError(
            f"episode {episode_index}: row timestamps go backwards at row {back} "
            f"({float(timestamps[back - 1]):.4f}s -> {float(timestamps[back]):.4f}s)"
        )
    ep = ds.episode(episode_index)
    path, offset, end = _video_path(ds, ep, key)
    if end is not None and offset + float(timestamps[-1]) >= end:
        # A row at or past the end of its own video span is inconsistent metadata. Rows just
        # before the end are fine: both paths refuse the picture they select if it lies
        # outside the span, so a row near the end can never take the next episode's picture.
        raise EpisodeSpanError(
            f"episode {episode_index} {key}: frame at t={float(timestamps[-1]):.4f}s is past the episode's "
            f"video span [{offset:.4f}, {end:.4f}) in {path.name}"
        )
    try:
        packets = _copy_packets(path, [offset + float(t) for t in timestamps], ds.fps, offset, end)
        return VideoTrack(packets=packets, mode="passthrough")
    except _NeedsTranscode as exc:
        reason = str(exc)
    warnings.warn(f"episode {episode_index} {key}: re-encoding to H.264 ({reason})", stacklevel=2)
    frames = _decoded_frames(path, [offset + float(t) for t in timestamps], ds.fps, offset, end)
    packets = _transcode(frames, ds.fps)
    if len(packets) != len(timestamps):
        packets.close()
        raise RuntimeError(f"episode {episode_index} {key}: {len(packets)} pictures for {len(timestamps)} frames")
    return VideoTrack(packets=packets, mode="transcoded", reason=reason)
