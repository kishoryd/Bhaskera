"""Download from the page: one-time tickets, the folders that may be sent, the .tar stream, and "Add tokenized data"."""
from __future__ import annotations

import http.client
import io
import json
import subprocess
import tarfile

import pytest

from bhaskera.launcher import file_download, launch, ray_hub


def test_a_ticket_works_once_and_runs_out():
    now = [0.0]
    tickets = file_download.Tickets(clock=lambda: now[0])
    token = tickets.issue("/data/x", "x")
    assert tickets.take(token) == ("/data/x", "x")
    assert tickets.take(token) is None                              # used up
    late = tickets.issue("/data/y", "y")
    now[0] = file_download.TICKET_S + 1
    assert tickets.take(late) is None
    assert tickets.take("made-up") is None


def test_the_tar_holds_the_folder_without_hidden_files(tmp_path):
    folder = tmp_path / "mymodel"
    (folder / "sub").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "sub" / "w.safetensors").write_bytes(b"x" * 10)
    (folder / ".cache").mkdir()
    (folder / ".cache" / "lock").write_text("")
    out = io.BytesIO()
    file_download.write_tar(str(folder), out)
    names = tarfile.open(fileobj=io.BytesIO(out.getvalue())).getnames()
    assert "mymodel/config.json" in names and "mymodel/sub/w.safetensors" in names
    assert not any(".cache" in n for n in names)
    assert file_download.file_name("my model", str(folder)) == "my_model.tar"


def make_launcher(tmp_path):
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    return launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_DIR": "/x", "SLURM_ACCOUNT": "a"},
                           run=lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))


def test_only_listed_folders_can_be_downloaded(tmp_path, monkeypatch):
    data = tmp_path / "ds"
    data.mkdir()
    model = tmp_path / "m1"
    model.mkdir()
    m = make_launcher(tmp_path)
    monkeypatch.setattr(m, "_datasets", lambda: [{"name": "ds", "versions": [{"version": 2, "path": str(data)}]}])
    monkeypatch.setattr(m, "_model_dirs", lambda: [{"name": "m1", "path": str(model)}])
    assert m.download_target({"what": "data", "name": "ds", "version": "2"}) == {"path": str(data), "name": "ds-v2"}
    assert m.download_target({"what": "model", "path": str(model)})["name"] == "m1"
    for form in ({"what": "data", "name": "ds", "version": "9"}, {"what": "model", "path": "/etc"}, {"what": "x"}):
        with pytest.raises(launch.LaunchError):
            m.download_target(form)


def test_the_route_needs_a_ticket_from_the_page(tmp_path, monkeypatch):
    model = tmp_path / "m1"
    model.mkdir()
    (model / "config.json").write_text('{"a": 1}')
    hub = ray_hub.Hub(lambda: [], lambda n: n, lambda h, r, g: [h], spawn=lambda c: None, peer_check=lambda c, s: True)
    hub.launcher = make_launcher(tmp_path)
    monkeypatch.setattr(hub.launcher, "_model_dirs", lambda: [{"name": "m1", "path": str(model)}])
    srv = ray_hub.serve(hub, ray_hub.free_port())
    head = {"Host": "localhost:8265", "Content-Type": "application/json"}
    body = json.dumps({"what": "model", "path": str(model)})
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
        c.request("POST", "/api/files", body=body, headers=head)                       # no page header: refused
        r = c.getresponse()
        assert r.status == 403 and r.read()
        c.request("POST", "/api/files", body=body, headers={**head, "X-Requested-With": "bhaskera"})
        url = json.loads(c.getresponse().read())["url"]
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
        c.request("GET", "/" + url, headers={"Host": "localhost:8265"})
        r = c.getresponse()
        tar = r.read()
        assert r.status == 200 and 'filename="m1.tar"' in r.getheader("Content-Disposition")
        assert "m1/config.json" in tarfile.open(fileobj=io.BytesIO(tar)).getnames()
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
        c.request("GET", "/" + url, headers={"Host": "localhost:8265"})                # the same link again
        r = c.getresponse()
        assert r.status == 404 and b"run out" in r.read()
    finally:
        srv.shutdown()


def test_add_tokenized_data_refuses_a_raw_folder(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "train.jsonl").write_text('{"text": "hi"}\n')
    with pytest.raises(launch.LaunchError, match="not a tokenized cache"):
        launch._check_tokenized_cache(str(raw))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "metadata.json").write_text(json.dumps({"num_rows": 3, "seq_len": 128, "model_name": "/m/qwen"}))
    (cache / "part-0.parquet").write_bytes(b"PAR1")
    launch._check_tokenized_cache(str(cache))                       # no error
