"""LeRobot v3 -> MCAP with ``video_mode="passthrough"``: video as H.264 ``foxglove.CompressedVideo``.

Contract (``avala.converters.lerobot_v3.mcap`` module docstring, ``_video_passthrough``):
one ``CompressedVideo`` message per LeRobot frame, ``format="h264"``, Annex-B, the first
one an IDR, at the same timestamps as the state topics, no B-frames, and only the
episode's own frames when several episodes share one mp4. The default ``"jpeg"`` mode is
unchanged.

The video fixtures are generated with ffmpeg (testsrc) into a copy of the reference
dataset, whose two episodes (4 + 3 frames at 10 fps) share one mp4.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("mcap_protobuf")
av = pytest.importorskip("av")

if shutil.which("ffmpeg") is None:  # pragma: no cover - depends on the host
    pytest.skip("ffmpeg is not installed; it generates the H.264 fixtures", allow_module_level=True)

from avala.converters.lerobot_v3._video_passthrough import _nal_units, _transcode, has_b_slice, has_idr  # noqa: E402
from avala.converters.lerobot_v3.mcap import METADATA_NAME, lerobot_to_mcap  # noqa: E402

REF = Path(__file__).parent / "fixtures" / "lerobot_v3" / "ref_dataset"
VIDEO = Path("videos/observation.images.top/chunk-000/file-000.mp4")
CAMERA = "/observation/images/top"
STATE = "/observation/state"


def _dataset(tmp_path: Path, *encoder_args: str) -> Path:
    """The reference dataset with its mp4 replaced by a 7-frame testsrc H.264 clip."""
    root = tmp_path / "ds"
    shutil.copytree(REF, root)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10"]
    cmd += ["-frames:v", "7", "-c:v", "libx264", "-pix_fmt", "yuv420p", *encoder_args, str(root / VIDEO)]
    subprocess.run(cmd, check=True)
    return root


def _read(path: Path) -> Tuple[Dict[str, List[Tuple[int, Any, str]]], Dict[str, str]]:
    from mcap_protobuf.decoder import DecoderFactory
    from mcap.reader import make_reader

    topics: Dict[str, List[Tuple[int, Any, str]]] = {}
    with path.open("rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for schema, channel, message, decoded in reader.iter_decoded_messages():
            topics.setdefault(channel.topic, []).append((message.log_time, decoded, schema.name))
        fh.seek(0)
        meta = {r.name: dict(r.metadata) for r in make_reader(fh).iter_metadata()}
    return topics, meta[METADATA_NAME]


def _avcc_units(packet: bytes) -> List[bytes]:
    units, pos = [], 0
    while pos < len(packet):
        size = int.from_bytes(packet[pos : pos + 4], "big")
        units.append(packet[pos + 4 : pos + 4 + size])
        pos += 4 + size
    return units


def _decoded_count(packets: List[bytes]) -> int:
    ctx = av.CodecContext.create("h264", "r")
    count = 0
    for data in packets:
        frames = ctx.decode(av.Packet(data))
        assert len(frames) == 1, "each access unit must decode to one picture at once (no B-frame delay)"
        count += 1
    assert not ctx.decode(None)
    return count


def _check_video(topics: Dict[str, List[Tuple[int, Any, str]]], frames: int) -> List[bytes]:
    video = topics[CAMERA]
    assert {schema for _, _, schema in video} == {"foxglove.CompressedVideo"}
    assert len(video) == frames
    assert [t for t, _, _ in video] == [t for t, _, _ in topics[STATE]]
    msgs = [m for _, m, _ in video]
    assert all(m.format == "h264" and m.frame_id == "observation.images.top" for m in msgs)
    assert [m.timestamp.seconds * 1_000_000_000 + m.timestamp.nanos for m in msgs] == [t for t, _, _ in video]
    packets = [bytes(m.data) for m in msgs]
    assert all(p.startswith(b"\x00\x00\x00\x01") or p.startswith(b"\x00\x00\x01") for p in packets)
    assert has_idr(packets[0])
    assert not any(has_b_slice(p) for p in packets)
    assert _decoded_count(packets) == frames
    for packet in packets:  # every keyframe decodes on its own (SPS/PPS travel with it)
        if has_idr(packet):
            assert len(av.CodecContext.create("h264", "r").decode(av.Packet(packet))) == 1
    return packets


def test_copies_h264_without_b_frames_and_selects_each_episode_from_the_shared_file(tmp_path, recwarn):
    # Keyframes at frames 0 and 4: episode 1 (from_timestamp 0.4) starts on an IDR.
    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough")
    assert [p.name for p in paths] == ["episode_000000.mcap", "episode_000001.mcap"]

    with av.open(str(root / VIDEO)) as container:
        stream = container.streams.video[0]
        source = [bytes(p) for p in container.demux(stream) if p.size]

    copied: List[bytes] = []
    for path, frames in zip(paths, (4, 3)):
        topics, meta = _read(path)
        assert "/observation/images/top" in json.loads(meta["topics"]).values()
        assert json.loads(meta["video_modes"]) == {"observation.images.top": "passthrough"}
        copied += _check_video(topics, frames)
    # Copied, not re-encoded: every NAL unit of each source packet is in its access unit,
    # in order, after any SPS/PPS put in front of an IDR.
    for src, out in zip(source, copied):
        units = _avcc_units(src)
        assert _nal_units(out)[-len(units) :] == units
    assert not [w for w in recwarn if "re-encoding" in str(w.message)]


def test_b_frame_source_is_transcoded_to_one_picture_per_frame(tmp_path):
    root = _dataset(tmp_path, "-bf", "2", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0", "-b_strategy", "0")
    with pytest.warns(UserWarning, match="re-encoding"):
        paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])
    topics, meta = _read(paths[0])
    assert json.loads(meta["video_modes"]) == {"observation.images.top": "transcoded"}
    _check_video(topics, 4)


def test_episode_starting_mid_gop_is_transcoded(tmp_path):
    # One keyframe only: episode 1 starts on a P-frame and cannot be copied on its own.
    root = _dataset(tmp_path, "-bf", "0", "-g", "100", "-sc_threshold", "0")
    with pytest.warns(UserWarning, match="IDR"):
        paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough")
    modes = [json.loads(_read(p)[1]["video_modes"])["observation.images.top"] for p in paths]
    assert modes == ["passthrough", "transcoded"]
    _check_video(_read(paths[1])[0], 3)


def test_default_mode_still_writes_jpeg_compressed_images(tmp_path):
    paths = lerobot_to_mcap(REF, tmp_path / "out")
    topics, meta = _read(paths[0])
    assert {schema for _, _, schema in topics[CAMERA]} == {"foxglove.CompressedImage"}
    assert {m.format for _, m, _ in topics[CAMERA]} == {"jpeg"}
    assert "video_modes" not in meta


def test_passthrough_mcap_exports_back_to_lerobot(tmp_path):
    from avala.converters.lerobot_v3.mcap import mcap_to_lerobot
    from avala.converters.lerobot_v3.reader import LeRobotV3Dataset

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    paths = lerobot_to_mcap(root, tmp_path / "mcap", video_mode="passthrough")
    out = tmp_path / "back"
    mcap_to_lerobot(paths, out, repo_id="local/back")
    with LeRobotV3Dataset(out) as ds:
        assert [int(e["length"]) for e in ds.episodes] == [4, 3]
        frame = next(ds.iter_frames(1, keys=["observation.images.top"]))
        assert frame["observation.images.top"].shape[:2] == (64, 64)


def test_rejects_an_unknown_video_mode(tmp_path):
    with pytest.raises(ValueError, match="video_mode"):
        lerobot_to_mcap(REF, tmp_path / "out", video_mode="h265")


def test_cli_to_mcap_expands_state_key_patterns(tmp_path):
    from avala.cli import main
    from click.testing import CliRunner

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    out = tmp_path / "cli"
    result = CliRunner().invoke(
        main,
        ["lerobot", "to-mcap", str(root), "--out-dir", str(out), "--episodes", "1", "--video-mode", "passthrough"]
        + ["--state-keys", "observation.stat*"],
    )
    assert result.exit_code == 0, result.output
    topics, _ = _read(out / "episode_000001.mcap")
    _check_video(topics, 3)
    bad = CliRunner().invoke(main, ["lerobot", "to-mcap", str(root), "--out-dir", str(out), "--state-keys", "nope.*"])
    assert bad.exit_code != 0 and "no feature matches" in bad.output


def _demux(path: Path) -> List[bytes]:
    with av.open(str(path)) as container:
        return [bytes(p) for p in container.demux(container.streams.video[0]) if p.size]


def test_b_slice_detection_reads_the_slice_headers(tmp_path):
    from avala.converters.lerobot_v3._video_passthrough import _AnnexB

    def units(root: Path) -> List[bytes]:
        with av.open(str(root / VIDEO)) as container:
            converter = _AnnexB(bytes(container.streams.video[0].codec_context.extradata))
        return [converter.convert(p) for p in _demux(root / VIDEO)]

    with_b = units(_dataset(tmp_path / "b", "-bf", "2", "-b_strategy", "0", "-g", "7"))
    without_b = units(_dataset(tmp_path / "p", "-bf", "0", "-g", "7"))
    assert any(has_b_slice(u) for u in with_b)
    assert not any(has_b_slice(u) for u in without_b)


def test_access_unit_delimiter_stays_first_before_injected_parameter_sets(tmp_path):
    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0", "-x264-params", "aud=1")
    paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough")
    packets = _check_video(_read(paths[1])[0], 3)
    kinds = [u[0] & 0x1F for u in _nal_units(packets[0])]
    assert kinds[:3] == [9, 7, 8] and 5 in kinds


def _set_episode_bounds(root: Path, episode: int, **values: float) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = next((root / "meta" / "episodes").glob("*/*.parquet"))
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["episode_index"] == episode:
            for name, value in values.items():
                row[f"videos/observation.images.top/{name}"] = value
    pq.write_table(pa.Table.from_pylist(rows, schema=pq.read_schema(path)), path)


def test_never_takes_a_picture_from_outside_the_episode_span(tmp_path):
    # Episode 0's video span ends before its last row: the picture at 0.3 s belongs to the
    # next span. Neither copying nor re-encoding may borrow it, so the episode fails and no
    # file is left behind.
    from avala.converters.lerobot_v3._video_passthrough import EpisodeSpanError

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    _set_episode_bounds(root, 0, to_timestamp=0.25)
    with pytest.raises(EpisodeSpanError, match="video span"):
        lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])
    assert not list((tmp_path / "out").iterdir())


def test_span_is_enforced_on_the_re_encoding_path_too(tmp_path):
    from avala.converters.lerobot_v3._video_passthrough import EpisodeSpanError

    root = _dataset(tmp_path, "-bf", "2", "-b_strategy", "0", "-g", "4")  # B-frames: would re-encode
    # The last row (0.30 s) takes the picture at 0.30 s, outside a span ending at 0.25 s.
    _set_episode_bounds(root, 0, to_timestamp=0.25)
    with pytest.raises(EpisodeSpanError):
        lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])


def test_decoded_picture_past_the_span_end_is_refused(tmp_path):
    # The row at 0.29 s is inside the span [0, 0.295) but its nearest picture (0.30 s) is
    # not: the decoded path's own check on the selected picture must refuse it.
    from avala.converters.lerobot_v3._video_passthrough import EpisodeSpanError, _decoded_frames

    root = _dataset(tmp_path, "-bf", "2", "-b_strategy", "0", "-g", "4")
    with pytest.raises(EpisodeSpanError):
        list(_decoded_frames(root / VIDEO, [0.0, 0.1, 0.2, 0.29], 10.0, 0.0, 0.295))


def test_a_playlist_named_like_the_video_is_not_followed(tmp_path):
    # An ffconcat list is auto-probed and followed by FFmpeg; the real pictures sit in
    # another file, so following it would silently convert media the path did not name.
    root = _dataset(tmp_path, "-bf", "0", "-g", "4")
    (root / VIDEO).rename(root / VIDEO.parent / "other.mp4")
    (root / VIDEO).write_text("ffconcat version 1.0\nfile 'other.mp4'\n")
    with pytest.raises(av.error.InvalidDataError):
        lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])
    with pytest.raises(av.error.InvalidDataError):
        lerobot_to_mcap(root, tmp_path / "out", episodes=[0])


def test_backwards_row_timestamps_are_refused():
    from avala.converters.lerobot_v3._video_passthrough import episode_video_track

    with pytest.raises(ValueError, match="go backwards at row 2"):
        episode_video_track(object(), 0, "observation.images.top", [0.0, 0.2, 0.1])


@pytest.mark.parametrize("encoder", [("-bf", "0", "-g", "4"), ("-bf", "2", "-b_strategy", "0", "-g", "4")])
def test_a_last_row_less_than_half_a_frame_before_the_span_end_is_kept(tmp_path, encoder):
    # The row at 0.30 s has its own picture at 0.30 s, inside the span [0, 0.33): copy and
    # re-encode both keep it (only the selected picture decides, not the row's distance).
    root = _dataset(tmp_path, *encoder, "-keyint_min", "4", "-sc_threshold", "0")
    _set_episode_bounds(root, 0, to_timestamp=0.33)
    (path,) = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])
    _check_video(_read(path)[0], 4)


def _gray_levels(packets: List[bytes]) -> List[float]:
    ctx = av.CodecContext.create("h264", "r")
    return [float(f.to_ndarray(format="gray").mean()) for p in packets for f in ctx.decode(av.Packet(p))]


def test_re_encoding_attaches_each_rows_own_picture_in_a_shared_file(tmp_path):
    # Seven flat frames of distinct brightness, B-frames (so re-encoded), two episodes in one
    # file: every MCAP picture must be the source picture of its own row, in order, which
    # catches reordering and a wrong episode offset or seek.
    root = tmp_path / "ds"
    shutil.copytree(REF, root)
    src = "color=c=black:size=64x64:rate=10,geq=lum='16+32*N':cb=128:cr=128"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, "-frames:v", "7"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2", "-b_strategy", "0", "-g", "7", str(root / VIDEO)]
    subprocess.run(cmd, check=True)
    with pytest.warns(UserWarning, match="re-encoding"):
        paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough")
    got = []
    for path, frames in zip(paths, (4, 3)):
        got += _gray_levels(_check_video(_read(path)[0], frames))
    assert len(got) == 7
    with av.open(str(root / VIDEO)) as container:  # the source pictures in presentation order
        levels = [float(f.to_ndarray(format="gray").mean()) for f in container.decode(video=0)]
    assert len(levels) == 7 and levels == sorted(levels) and levels[1] - levels[0] > 20
    for value, expected in zip(got, levels):
        assert abs(value - expected) < 4, (got, levels)


@pytest.mark.parametrize("template", ["/etc/{video_key}.mp4", "../{video_key}/file-{file_index:03d}.mp4"])
def test_a_video_path_outside_the_dataset_is_refused(tmp_path, template):
    root = _dataset(tmp_path, "-bf", "0", "-g", "4")
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["video_path"] = template
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="not inside the dataset"):
        lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[0])
    with pytest.raises(ValueError, match="not inside the dataset"):
        lerobot_to_mcap(root, tmp_path / "out2", episodes=[0])


def test_re_encoding_never_takes_the_previous_episodes_picture(tmp_path):
    # Episode 1's span starts at 0.42 s; its first row (0.42 s) is nearest the picture at
    # 0.40 s, which belongs to episode 0. The B-frame source takes the re-encoding path.
    from avala.converters.lerobot_v3._video_passthrough import EpisodeSpanError

    root = _dataset(tmp_path, "-bf", "2", "-b_strategy", "0", "-g", "4")
    _set_episode_bounds(root, 1, from_timestamp=0.42, to_timestamp=0.8)
    with pytest.raises(EpisodeSpanError, match="outside the episode's span"):
        lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough", episodes=[1])


def test_picture_nearest_a_row_outside_the_span_is_an_error_not_a_neighbour(tmp_path):
    # The row at 0.29 s is nearest the picture at 0.30 s, which is past the span's end
    # (0.28 s). The farther in-span picture at 0.20 s must not be substituted for it.
    from avala.converters.lerobot_v3._video_passthrough import _copy_packets, EpisodeSpanError

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    with pytest.raises(EpisodeSpanError):
        _copy_packets(root / VIDEO, [0.0, 0.1, 0.2, 0.29], 10.0, 0.0, 0.28)


def test_a_failed_rerun_keeps_the_existing_episode_file(tmp_path):
    from avala.converters.lerobot_v3._video_passthrough import EpisodeSpanError

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    out = tmp_path / "out"
    (path,) = lerobot_to_mcap(root, out, video_mode="passthrough", episodes=[0])
    before = path.read_bytes()
    _set_episode_bounds(root, 0, to_timestamp=0.25)
    with pytest.raises(EpisodeSpanError):
        lerobot_to_mcap(root, out, video_mode="passthrough", episodes=[0])
    assert path.read_bytes() == before and sorted(p.name for p in out.iterdir()) == [path.name]


def test_transcode_refuses_odd_dimensions_instead_of_padding():
    import numpy as np

    with pytest.raises(ValueError, match="odd dimensions"):
        _transcode(iter([np.zeros((63, 64, 3), dtype=np.uint8)]), 10.0)


@pytest.mark.parametrize("episodes", [",", "1,x"])
def test_cli_rejects_a_malformed_episode_list(tmp_path, episodes):
    from avala.cli import main
    from click.testing import CliRunner

    result = CliRunner().invoke(
        main, ["lerobot", "to-mcap", str(REF), "--out-dir", str(tmp_path), "--episodes", episodes]
    )
    assert result.exit_code != 0 and "--episodes" in result.output
    assert not list(tmp_path.glob("*.mcap"))


def test_idr_carrying_only_its_sps_gets_the_pps_from_the_avcc_record(tmp_path):
    from avala.converters.lerobot_v3._video_passthrough import _AnnexB

    root = _dataset(tmp_path, "-bf", "0", "-g", "7")
    with av.open(str(root / VIDEO)) as container:
        extradata = bytes(container.streams.video[0].codec_context.extradata)
    converter = _AnnexB(extradata)
    sps = next(u for u in _nal_units(converter.parameter_sets) if u[0] & 0x1F == 7)
    idr = next(u for u in _avcc_units(_demux(root / VIDEO)[0]) if u[0] & 0x1F == 5)
    packet = b"".join(len(u).to_bytes(4, "big") + u for u in (sps, idr))
    unit = converter.convert(packet)
    assert [u[0] & 0x1F for u in _nal_units(unit)].count(8) == 1
    assert len(av.CodecContext.create("h264", "r").decode(av.Packet(unit))) == 1


def test_in_band_parameter_sets_replace_the_avcc_ones_for_later_idrs(tmp_path):
    from avala.converters.lerobot_v3._video_passthrough import _AnnexB

    root = _dataset(tmp_path, "-bf", "0", "-g", "7")
    with av.open(str(root / VIDEO)) as container:
        converter = _AnnexB(bytes(container.streams.video[0].codec_context.extradata))
    pps = next(u for u in _nal_units(converter.parameter_sets) if u[0] & 0x1F == 8)
    updated = pps + b"\x80"  # stands in for a redefined PPS sent in-band
    idr = next(u for u in _avcc_units(_demux(root / VIDEO)[0]) if u[0] & 0x1F == 5)
    converter.convert(len(updated).to_bytes(4, "big") + updated)
    unit = converter.convert(len(idr).to_bytes(4, "big") + idr)
    assert [u for u in _nal_units(unit) if u[0] & 0x1F == 8] == [updated]


def test_written_files_get_ordinary_permissions(tmp_path):
    import os

    (path,) = lerobot_to_mcap(REF, tmp_path / "out", episodes=[0])
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask
    path.chmod(0o600)
    lerobot_to_mcap(REF, tmp_path / "out", episodes=[0])  # rerun over a restricted file
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_failed_write_keeps_the_existing_episode_file(tmp_path, monkeypatch):
    # The writer fails after writing part of its output: the existing MCAP stays byte for
    # byte and the staging directory is gone, so the writer never wrote to the target.
    from avala.converters.lerobot_v3 import mcap as mcap_module

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    out = tmp_path / "out"
    (path,) = lerobot_to_mcap(root, out, video_mode="passthrough", episodes=[0])
    before = path.read_bytes()

    def broken_writer(target: Path, frames: Any, metadata: Any = None) -> int:
        Path(target).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(mcap_module, "write_episode_mcap", broken_writer)
    with pytest.raises(OSError, match="disk full"):
        lerobot_to_mcap(root, out, video_mode="passthrough", episodes=[0])
    assert path.read_bytes() == before and sorted(p.name for p in out.iterdir()) == [path.name]


class _LateSeekContainer:
    """An input container whose seek lands a second past the requested point."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __enter__(self) -> "_LateSeekContainer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._inner.close()

    def seek(self, offset: int, **kwargs: Any) -> None:
        stream = kwargs["stream"]
        self._inner.seek(offset + int(1 / stream.time_base), **kwargs)


class _FailingSeekContainer(_LateSeekContainer):
    def seek(self, offset: int, **kwargs: Any) -> None:
        raise av.error.InvalidDataError(22, "seek not supported")


@pytest.mark.parametrize("wrapper", [_LateSeekContainer, _FailingSeekContainer])
def test_a_late_or_failed_seek_decodes_from_the_start(tmp_path, monkeypatch, wrapper):
    from avala.converters.lerobot_v3._video_passthrough import _decoded_frames

    root = _dataset(tmp_path, "-bf", "2", "-b_strategy", "0", "-g", "4")
    expected = [f.to_ndarray(format="rgb24") for f in av.open(str(root / VIDEO)).decode(video=0)][1:3]
    real_open = av.open
    monkeypatch.setattr(av, "open", lambda *a, **k: wrapper(real_open(*a, **k)))
    got = list(_decoded_frames(root / VIDEO, [0.1, 0.2], 10.0, 0.0, 0.4))
    assert [g.tobytes() for g in got] == [e.tobytes() for e in expected]


def test_an_unreadable_slice_header_is_not_copied(tmp_path, monkeypatch):
    from avala.converters.lerobot_v3 import _video_passthrough as vp

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")
    monkeypatch.setattr(vp, "_slice_type", lambda nal: None)
    with pytest.raises(vp._NeedsTranscode, match="slice header"):
        vp._copy_packets(root / VIDEO, [0.0, 0.1], 10.0, 0.0, 0.4)


def test_slice_type_out_of_the_h264_range_is_unreadable():
    from avala.converters.lerobot_v3._video_passthrough import _slice_type

    # nal header (P slice), first_mb_in_slice ue(0) = "1", slice_type ue(v) then padding.
    assert _slice_type(bytes([0x41, 0b10011010])) == 0  # slice_type 5 (P, all slices)
    assert _slice_type(bytes([0x41, 0b10001011, 0x80])) is None  # slice_type 10: damage


@pytest.mark.parametrize("fps", [0.0, -10.0, float("inf"), float("nan")])
def test_rejects_a_non_positive_or_non_finite_fps(tmp_path, fps):
    with pytest.raises(ValueError, match="fps"):
        lerobot_to_mcap(REF, tmp_path / "out", fps=fps)


def test_a_selected_camera_does_not_satisfy_a_state_key(tmp_path):
    with pytest.raises(ValueError, match="not a numeric vector"):
        lerobot_to_mcap(REF, tmp_path / "out", state_keys=["observation.images.top"])


def test_an_eligible_stream_is_copied_without_ffmpeg(tmp_path, monkeypatch):
    from avala.converters.lerobot_v3 import _video_passthrough as vp

    root = _dataset(tmp_path, "-bf", "0", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0")

    def no_ffmpeg() -> str:
        raise AssertionError("copying an eligible stream must not need ffmpeg")

    monkeypatch.setattr(vp, "_ffmpeg", no_ffmpeg)
    monkeypatch.setattr(vp.shutil, "which", lambda name: None)
    paths = lerobot_to_mcap(root, tmp_path / "out", video_mode="passthrough")
    for path, frames in zip(paths, (4, 3)):
        _check_video(_read(path)[0], frames)
