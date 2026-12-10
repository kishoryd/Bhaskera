"""Previewing a picture, sound or video of a dataset row: what the row reader marks, what it extracts, and the /api/media route."""
from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from bhaskera.launcher import peek

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32


def _jsonl(folder: Path, rows: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def test_rows_mark_the_cells_that_can_be_previewed(tmp_path):
    ds = _jsonl(tmp_path / "ds", [{"image": "imgs/a.png", "audio": "clip.wav", "video": ["v.mp4"], "text": "a cat.png in words is text"},
                                  {"image": None, "text": "plain"}])
    got = peek.page(str(ds), 0, 10)
    assert got["rows"][0]["_media"] == {"image": "image", "audio": "audio", "video": "video"}
    assert "_media" not in got["rows"][1] and "_media" not in got["columns"]


def test_a_picture_next_to_the_data_is_extracted(tmp_path):
    ds = _jsonl(tmp_path / "ds", [{"image": "imgs/a.png", "text": "x"}])
    (ds / "imgs").mkdir()
    (ds / "imgs" / "a.png").write_bytes(PNG)
    out = tmp_path / "out"
    got = peek.extract(str(ds), 1, "image", str(out))
    assert got["mime"] == "image/png" and got["kind"] == "image" and out.read_bytes() == PNG


def test_embedded_bytes_are_extracted_and_typed_from_their_content(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    ds = tmp_path / "ds"
    ds.mkdir()
    table = pa.table({"audio": [{"bytes": WAV, "path": None}], "text": ["hi"]})
    pq.write_table(table, ds / "train.parquet")
    out = tmp_path / "out"
    got = peek.extract(str(ds), 1, "audio", str(out))
    assert got["mime"] == "audio/wav" and out.read_bytes() == WAV


def test_non_media_missing_and_too_large_files_are_refused(tmp_path, monkeypatch):
    ds = _jsonl(tmp_path / "ds", [{"image": "fake.png", "doc": "notes.txt", "gone": "nowhere.jpg", "big": "big.mp4"}])
    (ds / "fake.png").write_text("this is not a picture")
    (ds / "big.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)
    out = str(tmp_path / "out")
    assert "does not look like a picture" in peek.extract(str(ds), 1, "image", out)["error"]
    assert "no picture" in peek.extract(str(ds), 1, "doc", out)["error"]
    assert "not found" in peek.extract(str(ds), 1, "gone", out)["error"]
    monkeypatch.setattr(peek, "MEDIA_MAX", 10)
    assert "too large" in peek.extract(str(ds), 1, "big", out)["error"]
    assert not Path(out).exists()


def test_api_media_sends_the_file_and_cleans_up(tmp_path, monkeypatch):
    import subprocess
    import tempfile
    from bhaskera import dataversions as dv
    from bhaskera.launcher import launch, ray_hub
    ds = _jsonl(tmp_path / "ds", [{"image": "a.png"}])
    (ds / "a.png").write_bytes(PNG)
    monkeypatch.setattr(dv, "get", lambda name, version=None: {"name": name, "version": 1, "path": str(ds)})
    made = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kw: made.append(real(dir=tmp_path, **kw)) or made[-1])
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.launcher = launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"},
                                   run=lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    srv = ray_hub.serve(hub, ray_hub.free_port())
    head = {"Host": "localhost:8265"}
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
        c.request("GET", "/api/media?name=demo&version=1&row=1&col=image", headers=head)
        r = c.getresponse()
        body = r.read()
        assert r.status == 200 and r.getheader("Content-Type") == "image/png" and body == PNG
        assert r.getheader("X-Content-Type-Options") == "nosniff"
        c.request("GET", "/api/media?name=demo&version=1&row=1&col=missing", headers=head)
        r = c.getresponse()
        assert r.status == 404 and b"no picture" in r.read()
        assert made and not any(Path(d).exists() for d in made)       # the temporary copies are gone
    finally:
        srv.shutdown()


def test_embedded_bytes_without_pyarrow(tmp_path, monkeypatch):
    """The same path as a Parquet image column, with the row handed in directly."""
    from bhaskera.launcher import rows_io
    monkeypatch.setattr(rows_io, "iter_rows", lambda path: iter([(1, {"img": {"bytes": PNG, "path": None}, "snd": {"bytes": WAV}}, "")]))
    assert peek._media_ref({"bytes": PNG, "path": None})[0] == "image"
    out = tmp_path / "out"
    assert peek.extract("unused", 1, "img", str(out))["mime"] == "image/png" and out.read_bytes() == PNG
    assert peek.extract("unused", 1, "snd", str(out))["mime"] == "audio/wav"


def test_chat_messages_media_and_moved_folder(tmp_path):
    """Media inside chat messages is found, and a stale absolute path is found again next to the data after the folder moved."""
    from bhaskera.launcher import peek
    root = tmp_path / "samples"
    (root / "pics" / "images").mkdir(parents=True)
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
    (root / "pics" / "images" / "a.png").write_bytes(png)
    (root / "mixed").mkdir()
    old = "/gone/samples/pics/images/a.png"
    row = {"messages": [{"role": "user", "content": [{"type": "image", "image": old}, {"type": "text", "text": "Describe"}]},
                        {"role": "assistant", "content": [{"type": "text", "text": "A picture"}]}]}
    for d in ("pics", "mixed"):
        (root / d / "train.jsonl").write_text(json.dumps(row) + "\n")
        got = peek.page(str(root / d), 0, 5)
        assert got["rows"][0]["_media"] == {"messages": "image"}
        out = tmp_path / f"{d}.bin"
        res = peek.extract(str(root / d), 1, "messages", str(out))
        assert res.get("kind") == "image", res
        assert out.read_bytes() == png
    assert peek._media_ref([{"type": "audio", "audio": "x/clip"}]) == ("audio", None, "x/clip")
    assert peek._media_ref({"messages": "plain text"}) is None
