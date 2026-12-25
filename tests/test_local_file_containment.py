"""Local readers and uploaders use only the files they were given.

Folder uploads and the Inspect Robots log importer resolve links and stay inside their folder.
The LeRobot v3 reader checks the paths a dataset names and follows links, because a Hugging Face
cache is made of links. The ``avala view`` loopback server serves one file at one address.
"""

from __future__ import annotations

import http.client
import importlib
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, Optional

import pytest
import respx

from avala import Client
from avala.importers import import_folder
from avala.importers import inspect_robots as ir
from avala.resources import datasets as datasets_mod

pytestmark = pytest.mark.usefixtures("no_outside_network")

FIXTURES = Path(__file__).parent / "fixtures"


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not permitted here")


# ── folder uploads ──
@pytest.fixture
def folder(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "sub" / "a.jpg").write_bytes(b"a")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "b.jpg").write_bytes(b"b")
    return source


def _names(source: Path, **options: Any) -> list[str]:
    return sorted(name for _local, name in datasets_mod.gather_local_files(str(source), **options))


@pytest.mark.parametrize("target", ["elsewhere/b.jpg", "elsewhere", "elsewhere/missing.jpg"])
def test_a_link_that_leaves_the_folder_is_refused(folder: Path, target: str) -> None:
    _link(folder / "link", folder.parent / target)
    with pytest.raises(ValueError, match="leaves the source folder"):
        _names(folder)


def test_a_link_to_a_sibling_with_the_same_prefix_is_refused(folder: Path) -> None:
    sibling = folder.parent / "source-2"
    sibling.mkdir()
    (sibling / "c.jpg").write_bytes(b"c")
    _link(folder / "link.jpg", sibling / "c.jpg")
    with pytest.raises(ValueError, match="leaves the source folder"):
        _names(folder)


def test_links_are_followed_when_asked(folder: Path) -> None:
    _link(folder / "link.jpg", folder.parent / "elsewhere" / "b.jpg")
    _link(folder / "linked", folder.parent / "elsewhere")
    assert _names(folder, follow_symlinks=True) == ["link.jpg", "linked/b.jpg", "sub/a.jpg"]


def test_following_links_ends_when_a_link_points_back_up(folder: Path) -> None:
    _link(folder / "sub" / "up", folder)
    assert _names(folder, follow_symlinks=True) == ["sub/a.jpg"]


def test_following_links_still_skips_upload_state(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = folder.parent / "state" / "uploads"
    (state / "datasets").mkdir(parents=True)
    (state / "datasets" / "ds.json").write_text("{}")
    monkeypatch.setattr(datasets_mod, "_STATE_DIR", state / "datasets")
    _link(folder / "linked", state / "datasets")
    assert _names(folder, follow_symlinks=True) == ["sub/a.jpg"]


def test_links_inside_the_folder_are_allowed(folder: Path) -> None:
    _link(folder / "link.jpg", folder / "sub" / "a.jpg")
    _link(folder / "again", folder / "sub")
    assert _names(folder) == ["link.jpg", "sub/a.jpg"]


def test_the_source_itself_may_be_a_link(folder: Path) -> None:
    _link(folder.parent / "alias", folder)
    _link(folder.parent / "one.jpg", folder / "sub" / "a.jpg")
    assert _names(folder.parent / "alias") == ["sub/a.jpg"]
    assert _names(folder.parent / "one.jpg") == ["one.jpg"]


@pytest.mark.parametrize("follow", [False, True])
@pytest.mark.parametrize("target", ["missing.jpg", "sub/missing/deeper.jpg"])
def test_a_link_to_nothing_is_refused(folder: Path, target: str, follow: bool) -> None:
    _link(folder / "sub" / "link.jpg", folder / target)
    with pytest.raises(ValueError, match="'sub/link.jpg' is a link that does not lead to a file or folder"):
        _names(folder, follow_symlinks=follow)


def test_following_links_refuses_a_link_to_nothing_outside(folder: Path) -> None:
    _link(folder / "link.jpg", folder.parent / "elsewhere" / "missing.jpg")
    with pytest.raises(ValueError, match="does not lead to a file or folder"):
        _names(folder, follow_symlinks=True)


@pytest.mark.parametrize("follow", [False, True])
@pytest.mark.parametrize("length", [1, 2, 3])
def test_links_that_lead_back_to_themselves_are_refused(folder: Path, length: int, follow: bool) -> None:
    for number in range(length):
        _link(folder / f"link{number}", folder / f"link{(number + 1) % length}")
    with pytest.raises(ValueError, match="'link0' is a link that does not lead to a file or folder"):
        _names(folder, follow_symlinks=follow)


@pytest.mark.parametrize("follow", [False, True])
def test_folders_that_link_to_each_other_end(folder: Path, follow: bool) -> None:
    (folder / "other").mkdir()
    (folder / "other" / "c.jpg").write_bytes(b"c")
    _link(folder / "sub" / "to-other", folder / "other")
    _link(folder / "other" / "to-sub", folder / "sub")
    names = _names(folder, follow_symlinks=follow)
    assert names == (
        ["other/c.jpg", "other/to-sub/a.jpg", "sub/a.jpg", "sub/to-other/c.jpg"]
        if follow
        else ["other/c.jpg", "sub/a.jpg"]
    )


@pytest.mark.parametrize("follow", [False, True])
@pytest.mark.parametrize("target", ["missing", "source-link"])
def test_a_source_link_that_leads_nowhere_is_refused(tmp_path: Path, target: str, follow: bool) -> None:
    source = tmp_path / "source-link"
    _link(source, tmp_path / target)
    message = "is a link that does not lead to a file or folder"
    with pytest.raises(ValueError, match=message):
        _names(source, follow_symlinks=follow)
    client = Client(api_key="k")
    with respx.mock as router:  # no routes: any request fails here and never leaves the machine
        with pytest.raises(ValueError, match=message):
            import_folder(client, source=str(source), name="N", slug="n", follow_symlinks=follow)
        with pytest.raises(ValueError, match=message):
            client.datasets.create_from_local(
                source=str(source), name="N", slug="n", data_type="image", follow_symlinks=follow
            )
    assert not router.calls


def test_a_source_that_does_not_exist_has_no_files(tmp_path: Path) -> None:
    source = tmp_path / "missing"
    assert _names(source) == []
    with pytest.raises(ValueError, match="no files found"):
        import_folder(Client(api_key="k"), source=str(source), name="N", slug="n")


def test_folder_import_refuses_before_any_request(folder: Path) -> None:
    _link(folder / "link.jpg", folder.parent / "elsewhere" / "b.jpg")
    with respx.mock as router:  # no routes: any request fails here and never leaves the machine
        with pytest.raises(ValueError, match="leaves the source folder"):
            import_folder(Client(api_key="k"), source=str(folder), name="N", slug="n")
    assert not router.calls


def test_folder_import_passes_the_option_on(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _link(folder / "link.jpg", folder.parent / "elsewhere" / "b.jpg")
    client = Client(api_key="k")
    seen: Dict[str, Any] = {}
    monkeypatch.setattr(client.datasets, "create_from_local", lambda **kwargs: seen.update(kwargs))
    import_folder(client, source=str(folder), name="N", slug="n", follow_symlinks=True)
    assert seen["follow_symlinks"] is True


def test_create_from_local_passes_the_option_on(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Stop(Exception):
        pass

    seen: Dict[str, Any] = {}

    def gather(source: str, **options: Any) -> list[tuple[str, str]]:
        seen.update(options)
        raise Stop

    monkeypatch.setattr(datasets_mod, "gather_local_files", gather)
    with pytest.raises(Stop):
        Client(api_key="k").datasets.create_from_local(
            source=str(folder), name="N", slug="n", data_type="image", follow_symlinks=True
        )
    assert seen == {"follow_symlinks": True}


def test_upload_command_has_the_option(folder: Path) -> None:
    pytest.importorskip("click")
    from click.testing import CliRunner

    from avala.cli import main

    _link(folder / "link.jpg", folder.parent / "elsewhere" / "b.jpg")
    args = ["--api-key", "k", "datasets", "upload", "--source", str(folder), "--name", "N", "--slug", "n"]
    args += ["--data-type", "image", "--dry-run"]
    refused = CliRunner().invoke(main, args)
    assert refused.exit_code != 0
    assert "leaves the source folder" in refused.output
    allowed = CliRunner().invoke(main, [*args, "--follow-symlinks"])
    assert allowed.exit_code == 0, allowed.output
    assert "Found 2 files" in allowed.output


@pytest.mark.parametrize("flags, expected", [([], False), (["--follow-symlinks"], True)])
def test_folder_command_passes_the_option_on(
    folder: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: bool
) -> None:
    pytest.importorskip("click")
    from click.testing import CliRunner

    from avala.cli import main

    seen: Dict[str, Any] = {}

    def fake_import(_client: Any, **kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace(uid="u", name="N", data_type="image", item_count=1)

    monkeypatch.setattr("avala.importers.import_folder", fake_import)
    args = ["--api-key", "k", "import", "folder", "--source", str(folder), "--name", "N", "--slug", "n", *flags]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert seen["follow_symlinks"] is expected


# ── LeRobot v3 reader ──
@pytest.fixture
def lerobot_root(tmp_path: Path) -> Path:
    pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    root = tmp_path / "dataset"
    shutil.copytree(FIXTURES / "lerobot_v3" / "ref_dataset", root)
    return root


def _set_data_path(root: Path, template: str) -> None:
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = template
    info_path.write_text(json.dumps(info))


@pytest.mark.parametrize("form", ["absolute", "parent", "inner parent"])
def test_a_data_path_outside_the_dataset_is_refused(lerobot_root: Path, form: str) -> None:
    from avala.converters.lerobot_v3.reader import LeRobotV3Dataset

    outside = lerobot_root.parent / "outside.parquet"
    shutil.copy(lerobot_root / "data" / "chunk-000" / "file-000.parquet", outside)
    template = {
        "absolute": str(outside),
        "parent": "../outside.parquet",
        "inner parent": "data/../../outside.parquet",
    }[form]
    _set_data_path(lerobot_root, template)
    with LeRobotV3Dataset(lerobot_root) as dataset:
        with pytest.raises(ValueError, match="not inside the dataset"):
            list(dataset.iter_frames(0, decode_visual=False))


@pytest.mark.parametrize("linked", ["data/chunk-000/file-000.parquet", "data/chunk-000"])
def test_linked_data_is_read(lerobot_root: Path, linked: str) -> None:
    """A Hugging Face cache stores every dataset file as a link into a sibling folder."""
    from avala.converters.lerobot_v3.reader import LeRobotV3Dataset

    blob = lerobot_root.parent / "blob"
    shutil.move(str(lerobot_root / linked), blob)
    _link(lerobot_root / linked, blob)
    with LeRobotV3Dataset(lerobot_root) as dataset:
        assert list(dataset.iter_frames(0, decode_visual=False))


# ── Inspect Robots logs ──
@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    shutil.copytree(FIXTURES / "inspect_robots" / "run_frames", tmp_path / "run")
    return tmp_path / "run"


def _load(run: Path) -> Dict[str, Any]:
    return json.loads((run / "eval_log.json").read_text())


@pytest.mark.parametrize("form", ["absolute", "parent", "link"])
def test_an_actions_file_outside_the_log_folder_is_refused(run_dir: Path, form: str) -> None:
    data = _load(run_dir)
    meta = data["samples"][0]["trial_metadata"][0]
    outside = run_dir.parent / "outside.jsonl"
    shutil.copy(run_dir / meta["actions"], outside)
    if form == "link":
        _link(run_dir / "link.jsonl", outside)
    meta["actions"] = {"absolute": str(outside), "parent": "../outside.jsonl", "link": "link.jsonl"}[form]
    with pytest.raises(ValueError, match="outside the log folder"):
        ir.map_eval_log(data, log_path=str(run_dir / "eval_log.json"))


@pytest.mark.parametrize("form", ["absolute", "parent", "link"])
def test_a_frames_folder_outside_the_log_folder_is_refused(run_dir: Path, form: str) -> None:
    data = _load(run_dir)
    outside = run_dir.parent / "outside"
    outside.mkdir()
    if form == "link":
        _link(run_dir / "link", outside)
    data["stats"]["frames_dir"] = {"absolute": str(outside), "parent": "../outside", "link": "link"}[form]
    with pytest.raises(ValueError, match="outside the log folder"):
        ir._frames_dir(data, run_dir / "eval_log.json")


def test_a_frame_that_links_outside_the_log_folder_is_refused(run_dir: Path) -> None:
    log = run_dir / "eval_log.json"
    frames = ir._frames_dir(_load(run_dir), log)
    assert frames is not None
    frame = sorted(frames.glob("*.npy"))[0]
    outside = run_dir.parent / "outside.npy"
    shutil.move(str(frame), outside)
    _link(frame, outside)
    with pytest.raises(ValueError, match="outside the log folder"):
        ir._trial_frames(frames, "reach-fast", 0, run_dir)


def test_links_in_a_log_folder_that_lead_nowhere(run_dir: Path) -> None:
    """Such a link counts as a missing file, unless it points outside the folder."""
    data = _load(run_dir)
    log = run_dir / "eval_log.json"
    _link(run_dir / "loop", run_dir / "loop")
    _link(run_dir / "gone", run_dir / "missing.jsonl")
    _link(run_dir / "gone-outside", run_dir.parent / "missing.jsonl")
    meta = data["samples"][0]["trial_metadata"][0]
    meta["actions"] = "gone-outside"
    with pytest.raises(ValueError, match="outside the log folder"):
        ir.map_eval_log(data, log_path=str(log))
    for name in ("loop", "gone"):
        meta["actions"] = name
        assert ir.map_eval_log(data, log_path=str(log))
    data["stats"]["frames_dir"] = "loop"
    assert ir._frames_dir(data, log) is None


def test_recorded_folders_are_found_in_a_moved_log_folder(run_dir: Path) -> None:
    """The recorded frames path names the machine that ran the evaluation."""
    data = _load(run_dir)
    log = run_dir / "eval_log.json"
    name = Path(data["stats"]["frames_dir"]).name
    for recorded in (data["stats"]["frames_dir"], f"/no/such/place/{name}", str(run_dir / "frames" / name)):
        data["stats"]["frames_dir"] = recorded
        assert ir._frames_dir(data, log) == run_dir / "frames" / name
    assert ir.map_eval_log(data, log_path=str(log))[0].metadata["steps"]


def test_a_linked_log_folder_is_read(run_dir: Path) -> None:
    alias = run_dir.parent / "alias"
    _link(alias, run_dir)
    log = alias / "eval_log.json"
    assert ir.map_eval_log(_load(run_dir), log_path=str(log))[0].metadata["steps"]
    assert ir._frames_dir(_load(run_dir), log) is not None


# ── local viewer server ──
@pytest.fixture
def viewer(tmp_path: Path) -> Iterator[Any]:
    pytest.importorskip("click")
    view = importlib.import_module("avala.cli.view")
    path = tmp_path / "sample.mcap"
    path.write_bytes(b"\x89MCAP0\r\nbody")
    server = view.serve_file(path, allowed_origin="https://avala.ai")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _ask(server: Any, method: str = "GET", path: Optional[str] = None, hosts: Any = None) -> tuple[int, bytes, Any]:
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.putrequest(method, path or f"/{getattr(server, 'served_path', '')}", skip_host=True)
        for host in [f"127.0.0.1:{port}"] if hosts is None else hosts:
            connection.putheader("Host", host.format(port=port))
        connection.putheader("Origin", "https://avala.ai")
        connection.endheaders()
        response = connection.getresponse()
        return response.status, response.read(), response.headers
    finally:
        connection.close()


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "LOCALHOST:{port}", "[::1]:{port}"])
def test_viewer_answers_loopback_names(viewer: Any, host: str) -> None:
    assert _ask(viewer, hosts=[host])[0] == 200


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
@pytest.mark.parametrize(
    "hosts",
    [
        ["viewer.example:{port}"],
        ["localhost.viewer.example:{port}"],
        ["127.0.0.1"],
        ["127.0.0.1:1"],
        ["user@127.0.0.1:{port}"],
        [""],
        [],
        ["127.0.0.1:{port}", "viewer.example:{port}"],
    ],
)
def test_viewer_refuses_other_hosts(viewer: Any, method: str, hosts: list[str]) -> None:
    status, body, headers = _ask(viewer, method, hosts=hosts)
    assert (status, body) == (421, b"")
    assert "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
@pytest.mark.parametrize("path", ["/", "/recording.mcap", "/wrong/recording.mcap", "/%ff/recording.mcap"])
def test_viewer_serves_only_its_own_path(viewer: Any, method: str, path: str) -> None:
    status, body, headers = _ask(viewer, method, path)
    assert (status, body) == (404, b"")
    assert "Access-Control-Allow-Origin" not in headers


def test_viewer_path_is_random_and_in_the_printed_link(tmp_path: Path) -> None:
    pytest.importorskip("click")
    view = importlib.import_module("avala.cli.view")
    path = tmp_path / "customer-route.mcap"
    path.write_bytes(b"\x89MCAP0\r\n")
    servers = [view.serve_file(path) for _ in range(2)]
    try:
        first, second = (server.served_path for server in servers)
    finally:
        for server in servers:
            server.server_close()
    assert first != second
    token, name = first.split("/")
    assert len(token) >= 22 and name == "recording.mcap"
    assert token in view.build_viewer_url("https://avala.ai", 8731, path=first)


def test_viewer_on_the_default_port_accepts_a_host_without_a_port() -> None:
    pytest.importorskip("click")
    view = importlib.import_module("avala.cli.view")
    assert view._is_loopback_host("localhost", 80)
    assert not view._is_loopback_host("localhost", 8080)
    assert not view._is_loopback_host("viewer.example", 80)
