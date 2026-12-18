"""Uploads from the user's computer: pieces are written to disk as they come, a lost piece is sent again from where the
file ends, bad names and oversized pieces are refused with a message, and the page's server keeps answering throughout."""
from __future__ import annotations

import http.client
import io
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from bhaskera.launcher import launch, ray_hub, uploads
from bhaskera.launcher.uploads import Behind, UploadError, Uploads

HEAD = {"Origin": "http://localhost:8265", "X-Requested-With": "bhaskera", "Host": "localhost:8265"}


def send(u, uid, index, data: bytes, offset: int = 0, piece: int = 5):
    while offset < len(data):
        chunk = data[offset:offset + piece]
        r = u.write(uid, index, offset, len(chunk), io.BytesIO(chunk))
        offset = r["have"]
    return offset


def test_a_dataset_arrives_in_pieces_and_lands_in_data(tmp_path):
    u = Uploads(tmp_path)
    body = b'{"text": "hello"}\n' * 7
    b = u.begin("data", "notes", [{"path": "train.jsonl", "size": len(body)}, {"path": "empty.txt", "size": 0}], "mine")
    assert b["have"] == [0, 0] and b["target"] == str(tmp_path / "data" / "notes")
    send(u, b["id"], 0, body)
    assert u.status(b["id"])["have"] == [len(body), 0]
    man = u.finish(b["id"])
    assert (tmp_path / "data" / "notes" / "train.jsonl").read_bytes() == body
    assert (tmp_path / "data" / "notes" / "empty.txt").read_bytes() == b""
    assert man["note"] == "mine" and not (tmp_path / ".uploads" / b["id"]).exists()


def test_a_piece_that_does_not_start_where_the_file_ends_says_where_to_go_on(tmp_path):
    u = Uploads(tmp_path)
    b = u.begin("data", "d", [{"path": "a.csv", "size": 10}])
    u.write(b["id"], 0, 0, 4, io.BytesIO(b"abcd"))
    with pytest.raises(Behind) as e:
        u.write(b["id"], 0, 0, 4, io.BytesIO(b"abcd"))        # sent twice: the page goes on from byte 4
    assert e.value.size == 4
    with pytest.raises(Behind):
        u.write(b["id"], 0, 8, 2, io.BytesIO(b"ij"))          # a gap is never written


def test_a_piece_cut_off_by_a_lost_connection_is_not_kept(tmp_path):
    u = Uploads(tmp_path)
    b = u.begin("data", "d", [{"path": "a.csv", "size": 10}])
    u.write(b["id"], 0, 0, 4, io.BytesIO(b"abcd"))
    with pytest.raises(UploadError, match="connection broke"):
        u.write(b["id"], 0, 4, 6, io.BytesIO(b"ef"))          # only 2 of 6 bytes arrived
    assert u.status(b["id"])["have"] == [4]
    send(u, b["id"], 0, b"abcdefghij", offset=4)
    assert u.finish(b["id"])["path"].endswith("/data/d")


@pytest.mark.parametrize("path", ["../x.jsonl", "/etc/passwd", "a/../../b.jsonl", "a\\b.jsonl", "", ".hidden/x.jsonl", "a//b.jsonl"])
def test_file_names_cannot_leave_the_upload(tmp_path, path):
    with pytest.raises(UploadError):
        Uploads(tmp_path).begin("data", "d", [{"path": path, "size": 1}])


def test_what_is_sent_is_checked_before_anything_is_written(tmp_path):
    u = Uploads(tmp_path)
    with pytest.raises(UploadError, match="config.json"):
        u.begin("model", "m", [{"path": "model.safetensors", "size": 1}])
    with pytest.raises(UploadError, match="weight files"):
        u.begin("model", "m", [{"path": "config.json", "size": 1}])
    with pytest.raises(UploadError, match="no data files"):
        u.begin("data", "d", [{"path": "run.sh", "size": 1}])
    with pytest.raises(UploadError, match="name is"):
        u.begin("data", "../d", [{"path": "a.jsonl", "size": 1}])
    with pytest.raises(UploadError, match="twice"):
        u.begin("data", "d", [{"path": "a.jsonl", "size": 1}, {"path": "a.jsonl", "size": 1}])
    (tmp_path / "data" / "taken").mkdir(parents=True)
    with pytest.raises(UploadError, match="already exists"):
        u.begin("data", "taken", [{"path": "a.jsonl", "size": 1}])
    with pytest.raises(UploadError, match="rsync"):
        u.begin("model", "huge", [{"path": "config.json", "size": 1}, {"path": "w.safetensors", "size": uploads.MAX_TOTAL}])
    assert not (tmp_path / ".uploads").exists() or not any((tmp_path / ".uploads").iterdir())


def test_not_enough_disk_is_refused_up_front(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads.diskguard, "free_bytes", lambda p: 100)
    with pytest.raises(UploadError, match="not enough space"):
        Uploads(tmp_path).begin("data", "d", [{"path": "a.jsonl", "size": 1000}])


def test_pieces_past_the_end_or_too_large_are_refused(tmp_path):
    u = Uploads(tmp_path)
    b = u.begin("data", "d", [{"path": "a.jsonl", "size": 4}])
    with pytest.raises(UploadError, match="past the end"):
        u.write(b["id"], 0, 0, 5, io.BytesIO(b"abcde"))
    with pytest.raises(UploadError, match="at most"):
        u.write(b["id"], 0, 0, uploads.CHUNK_MAX + 1, io.BytesIO(b""))
    with pytest.raises(UploadError, match="could not be placed"):
        u.write(b["id"], 3, 0, 1, io.BytesIO(b"a"))
    with pytest.raises(UploadError, match="unknown upload"):
        u.write("../../x", 0, 0, 1, io.BytesIO(b"a"))


def test_cancel_and_stale_uploads_remove_only_their_staging_folder(tmp_path):
    u = Uploads(tmp_path)
    (tmp_path / "keep.txt").write_text("x")
    a = u.begin("data", "a", [{"path": "a.jsonl", "size": 3}])
    u.write(a["id"], 0, 0, 1, io.BytesIO(b"x"))
    assert u.cancel(a["id"]) == {"cancelled": True}
    assert not (tmp_path / ".uploads" / a["id"]).exists() and (tmp_path / "keep.txt").exists()
    b = u.begin("data", "b", [{"path": "a.jsonl", "size": 3}])
    old = time.time() - uploads.STALE_S - 10
    os.utime(tmp_path / ".uploads" / b["id"], (old, old))
    u.sweep()
    assert not (tmp_path / ".uploads" / b["id"]).exists()
    with pytest.raises(UploadError, match="start it again"):
        u.status(b["id"])


# ---- through the page's server ---------------------------------------------------------------------------------
@pytest.fixture
def server(tmp_path):
    (tmp_path / "recipes").mkdir()
    (tmp_path / "submit.sh").write_text("")
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.launcher = launch.Launcher(tmp_path, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"},
                                   run=lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    srv = ray_hub.serve(hub, ray_hub.free_port())
    yield srv, hub, tmp_path
    srv.shutdown()


def _req(srv, path, data: bytes, headers=None, ctype="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("POST", path, data, {**HEAD, "Content-Type": ctype, "Content-Length": str(len(data)), **(headers or {})})
    r = c.getresponse()
    out = r.status, json.loads(r.read() or b"{}")
    c.close()
    return out


def _form(srv, body):
    return _req(srv, "/api/launch", json.dumps(body).encode())


def test_a_model_folder_uploaded_through_the_page_is_on_the_models_page(server, monkeypatch):
    srv, hub, run = server
    monkeypatch.setattr(launch.paths, "state_dir", lambda *a, **k: run / ".state")
    files = {"config.json": b"{}", "model.safetensors": b"w" * 37}
    st, b = _form(srv, {"kind": "upload", "action": "begin", "what": "model", "name": "tiny", "files": [{"path": k, "size": len(v)} for k, v in files.items()]})
    assert st == 200 and b["ok"], b
    for i, (k, v) in enumerate(files.items()):
        off = 0
        while off < len(v):
            st, r = _req(srv, f"/api/upload?id={b['id']}&file={i}&offset={off}", v[off:off + 10], ctype="application/octet-stream")
            assert st == 200, r
            off = r["have"]
    st, f = _form(srv, {"kind": "upload", "action": "finish", "id": b["id"]})
    assert st == 200 and f["kind"] == "model" and (run / "models" / "tiny" / "model.safetensors").stat().st_size == 37
    assert str(run / "models" / "tiny") in {d["path"] for d in hub.launcher._added_dirs()}


def test_bad_pieces_get_an_answer_and_the_server_keeps_going(server):
    srv, hub, run = server
    st, b = _form(srv, {"kind": "upload", "action": "begin", "what": "data", "name": "d", "files": [{"path": "a.jsonl", "size": 4}]})
    assert st == 200
    assert _req(srv, f"/api/upload?id={b['id']}&file=0&offset=0", b"ab", headers={"X-Requested-With": "x"})[0] == 403
    assert _req(srv, "/api/upload?id=nope&file=0&offset=0", b"ab")[0] == 400
    st, r = _req(srv, f"/api/upload?id={b['id']}&file=0&offset=0", b"ab")
    assert st == 200 and r["have"] == 2
    st, r = _req(srv, f"/api/upload?id={b['id']}&file=0&offset=0", b"ab")
    assert st == 409 and r["have"] == 2                         # sent twice: go on from byte 2
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)   # a piece larger than allowed is not read
    c.putrequest("POST", f"/api/upload?id={b['id']}&file=0&offset=2")
    for k, v in {**HEAD, "Content-Length": str(uploads.CHUNK_MAX + 1)}.items():
        c.putheader(k, v)
    c.endheaders()
    assert c.getresponse().status == 413
    c.close()
    st, r = _req(srv, f"/api/upload?id={b['id']}&file=0&offset=2", b"cd")
    assert st == 200 and r["done"]
    st, f = _form(srv, {"kind": "upload", "action": "finish", "id": b["id"]})
    assert st == 200 and f["kind"] == "data" and (run / "data" / "d" / "a.jsonl").read_bytes() == b"abcd"
    assert _form(srv, {"kind": "upload", "action": "status", "id": b["id"]})[0] == 400   # finished: gone from staging


def test_a_zip_of_picture_folders_is_unpacked_split_and_registered(server, monkeypatch):
    import io
    import time as _t
    import zipfile
    srv, hub, run = server
    monkeypatch.setattr(launch.paths, "state_dir", lambda *a, **k: run / ".state")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for c in ("Forest", "River"):
            for i in range(50):
                z.writestr(f"EuroSAT/{c}/{c}_{i}.jpg", b"\xff\xd8\xff" + bytes([i]))
    data = buf.getvalue()
    st, b = _form(srv, {"kind": "upload", "action": "begin", "what": "data", "name": "eurosat", "files": [{"path": "EuroSAT.zip", "size": len(data)}]})
    assert st == 200 and b["ok"], b
    off = 0
    while off < len(data):
        st, r = _req(srv, f"/api/upload?id={b['id']}&file=0&offset={off}", data[off:off + 4096], ctype="application/octet-stream")
        assert st == 200, r
        off = r["have"]
    st, f = _form(srv, {"kind": "upload", "action": "finish", "id": b["id"], "hold_val": 10, "hold_test": 10})
    d = run / "data" / "eurosat"
    assert st == 200 and f["kind"] == "data", f
    assert (d / "Forest" / "Forest_0.jpg").is_file() and not (d / "EuroSAT.zip").exists() and "Unpacked EuroSAT.zip" in f["warning"]
    assert f["parts"]["rows"] == {"train": 80, "validation": 10, "test": 10}
    for _ in range(100):                                       # the fingerprint runs in the background
        got = [v for x in hub.launcher._datasets() if x["name"] == "eurosat" for v in x["versions"]]
        if got:
            break
        _t.sleep(.05)
    assert got and got[0]["parts"]["test"].endswith("test.jsonl") and got[0]["layout"] == "image_folder"
