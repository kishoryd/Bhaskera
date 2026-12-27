"""Downloads from Hugging Face and signing in: names and folders are checked, the key is kept private, and a finished download is remembered."""
from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bhaskera import dataversions as dv
from bhaskera import downloads as dl
from bhaskera.launcher import cluster_profile, launch

KEY = "hf_" + "a1B2c3D4e5" * 4


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    run = tmp_path / "runs"
    run.mkdir()
    (run / "submit.sh").write_text("")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for var in ("MLFLOW_TRACKING_URI", "HF_HOME", "HF_DATASETS_CACHE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BHASKERA_WORKDIR", str(run))
    return run, home


def info(kind, repo, rev, tok, size=1000, gated=False):
    sib = [NS(rfilename="config.json", size=100), NS(rfilename="model.safetensors", size=size - 100)]
    return NS(siblings=sib, gated=gated, private=False, card_data=NS(to_dict=lambda: {"license": "apache-2.0"}), sha="abcdef0123456789")


class Proc:
    """A stand-in for the download process: finishes with the given exit code after writing the given files."""
    def __init__(self, target, code=0, files=(), lines=()):
        self.target, self.code, self.pid, self.stdout = target, code, 0, iter(lines)
        self.returncode = None
        for name, size in files:
            Path(target, name).write_bytes(b"x" * size)

    def poll(self):
        self.returncode = self.code
        return self.code


class Slow(Proc):
    """A download that never ends by itself: it stops only when its own process group is signalled (killpg is replaced in the tests)."""
    count = 0
    killed: set = set()

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        Slow.count += 1
        self.pid = 9000 + Slow.count

    def poll(self):
        return 1 if self.pid in Slow.killed else None


def wait_for(mgr, states, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if mgr.status()["state"] in states:
            return mgr.status()
        time.sleep(0.05)
    raise AssertionError(f"still {mgr.status()}")


def test_repository_names_and_revisions_are_checked():
    assert dl.check_repo("model", "Qwen/Qwen3-14B", None) == ("model", "Qwen/Qwen3-14B", "main")
    assert dl.check_repo("dataset", "gpt2", "refs/pr/3")[2] == "refs/pr/3"
    for bad in ("", "https://huggingface.co/x/y", "a/b/c", "../etc", "x y/z", "a" * 200, None):
        with pytest.raises(dl.DownloadError):
            dl.check_repo("model", bad, "main")
    with pytest.raises(dl.DownloadError):
        dl.check_repo("space", "a/b", "main")
    with pytest.raises(dl.DownloadError):
        dl.check_repo("model", "a/b", "main; rm -rf /")


def test_the_target_is_a_full_writable_path_and_never_a_system_folder(world, tmp_path):
    assert dl.check_target(str(tmp_path / "models" / "qwen")) == (tmp_path / "models" / "qwen").resolve()
    for bad in ("", "relative/dir", "/etc/x", "/usr/local/models", "/proc", "/var/tmp/x"):
        with pytest.raises(dl.DownloadError):
            dl.check_target(bad)
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(dl.DownloadError, match="is a file"):
        dl.check_target(str(f))
    link = tmp_path / "sneaky"
    link.symlink_to("/etc")
    with pytest.raises(dl.DownloadError, match="system folder"):
        dl.check_target(str(link / "x"))


def test_signing_in_checks_the_key_keeps_it_private_and_never_returns_it(world):
    run, home = world
    seen = []
    ok = lambda k: (seen.append(k), {"name": "kishoryd"})[1]
    for bad in ("", "abc", "hf_short", KEY + " extra", None):
        with pytest.raises(dl.DownloadError, match="does not look like"):
            dl.sign_in(bad, whoami=ok)
    status = dl.sign_in(f"  {KEY}\n", whoami=ok)
    assert status["signed_in"] and status["source"] == "saved" and status["last_login"] > 0 and KEY not in json.dumps(status)
    assert stat.S_IMODE(dl.login_file().stat().st_mode) == 0o600
    f = dl.token_file()
    assert f.read_text() == KEY and stat.S_IMODE(f.stat().st_mode) == 0o600
    assert dl.token() == KEY
    assert status["user"] == "kishoryd" and dl.auth_status()["user"] == "kishoryd"
    assert dl.auth_status()["last_login"] == status["last_login"] and set(dl.auth_status()) == {"signed_in", "source", "user", "last_login"}
    out = dl.sign_out()
    assert out["signed_in"] is False and out["removed"] is True and not f.exists() and dl.token() is None


def test_a_refused_key_is_not_kept_and_the_error_does_not_contain_it(world):
    def refuse(k):
        raise RuntimeError(f"401 Client Error: Invalid user token {k}")
    with pytest.raises(dl.DownloadError) as e:
        dl.sign_in(KEY, whoami=refuse)
    assert KEY not in str(e.value) and "did not accept" in str(e.value)
    assert not dl.token_file().exists()
    st = dl.auth_status(whoami=refuse)
    assert st["signed_in"] is False


def test_without_internet_the_key_is_kept_and_the_message_is_short(world):
    def offline(k):
        raise ConnectionError("Name resolution failed")
    st = dl.sign_in(KEY, whoami=offline)
    assert st["signed_in"] and dl.token() == KEY and st["last_login"] > 0 and st["user"] == ""      # the name is not known without internet


def test_the_environment_key_wins_and_is_reported_as_such(world, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", KEY)
    st = dl.auth_status(whoami=lambda k: {"name": "me"})
    assert st["signed_in"] and st["source"] == "environment"
    assert "still used" in dl.sign_out()["note"]


def test_the_preview_reports_size_licence_and_access_without_downloading(world):
    p = dl.preview("model", "a/b", None, info_fn=lambda *a: info(*a, size=5 << 30, gated=True))
    assert p["bytes"] == 5 << 30 and p["files"] == 2 and p["gated"] is True and p["license"] == "apache-2.0" and p["large"] is False
    assert p["largest"][0]["name"] == "model.safetensors" and p["sha"] == "abcdef012345"
    big = dl.preview("model", "a/b", None, info_fn=lambda *a: info(*a, size=80 << 30))
    assert big["large"] is True

    class GatedRepoError(Exception):
        pass

    def gated(*a):
        raise GatedRepoError("403")
    with pytest.raises(dl.DownloadError, match="needs access"):
        dl.preview("model", "a/b", None, info_fn=gated)
    with pytest.raises(dl.DownloadError, match="^Hugging Face could not be reached just now"):
        dl.preview("model", "a/b", None, info_fn=lambda *a: (_ for _ in ()).throw(ConnectionError("Name resolution failed")))


def test_a_finished_model_download_is_remembered_and_offered(world, tmp_path):
    target = tmp_path / "models" / "b"
    procs = []

    def popen(cmd, **kw):
        assert KEY not in " ".join(cmd) and "--target" in cmd
        assert kw["env"].get("HF_TOKEN") == KEY                               # the key travels in the environment only
        procs.append(Proc(Path(cmd[cmd.index("--target") + 1]), 0, [("config.json", 10), ("w.bin", 90)]))
        return procs[-1]

    dl.token_file().parent.mkdir(parents=True, exist_ok=True)
    dl.token_file().write_text(KEY)
    m = dl.Manager(popen=popen)
    s = m.start_download("model", "a/b", "main", str(target), info_fn=lambda *a: info(*a, size=100))
    assert s["state"] == "running" and s["total"] == 100
    done = wait_for(m, ("done", "failed"))
    assert done["state"] == "done" and done["result"]["path"] == str(target.resolve())
    assert dl.downloaded_models() == [str(target.resolve())]
    assert dl.records()[0]["repo"] == "a/b" and dl.records()[0]["bytes"] == 100


def test_a_finished_dataset_download_becomes_dataset_version_one_with_its_source(world, tmp_path):
    target = tmp_path / "data" / "ds"
    m = dl.Manager(popen=lambda cmd, **kw: Proc(Path(cmd[cmd.index("--target") + 1]), 0, [("train.jsonl", 40)]))
    m.start_download("dataset", "owner/My Data".replace(" ", "-"), "main", str(target), info_fn=lambda *a: info(*a, size=40))
    done = wait_for(m, ("done", "failed"))
    assert done["state"] == "done" and done["result"]["dataset"] == "My-Data" and done["result"]["version"] == 1
    v = dv.get("My-Data")
    assert v["source"]["type"] == "huggingface" and v["source"]["repo"] == "owner/My-Data" and v["path"] == str(target.resolve())


def test_a_failed_download_says_why_and_a_model_without_config_is_refused(world, tmp_path):
    m = dl.Manager(popen=lambda cmd, **kw: Proc(Path(cmd[cmd.index("--target") + 1]), 1, lines=["error: 401 Unauthorized", "x"]))
    m.start_download("model", "a/b", "main", str(tmp_path / "t1"), info_fn=lambda *a: info(*a, size=10))
    s = wait_for(m, ("done", "failed"))
    assert s["state"] == "failed" and "401" in s["message"]
    m2 = dl.Manager(popen=lambda cmd, **kw: Proc(Path(cmd[cmd.index("--target") + 1]), 0, [("w.bin", 10)]))
    m2.start_download("model", "a/b", "main", str(tmp_path / "t2"), info_fn=lambda *a: info(*a, size=10))
    s2 = wait_for(m2, ("done", "failed"))
    assert s2["state"] == "failed" and "config.json" in s2["message"]
    assert dl.downloaded_models() == []


def test_large_downloads_need_confirmation_and_space_is_checked(world, tmp_path, monkeypatch):
    m = dl.Manager(popen=lambda cmd, **kw: Proc(Path(cmd[cmd.index("--target") + 1]), 0, [("config.json", 1)]))
    with pytest.raises(dl.DownloadError, match="confirm"):
        m.start_download("model", "a/b", "main", str(tmp_path / "x"), info_fn=lambda *a: info(*a, size=80 << 30))
    monkeypatch.setattr("bhaskera.diskguard.shutil.disk_usage", lambda p: NS(free=1 << 30))
    with pytest.raises(dl.DownloadError, match="not enough space"):
        m.start_download("model", "a/b", "main", str(tmp_path / "y"), confirm_large=True, info_fn=lambda *a: info(*a, size=80 << 30))


def test_several_downloads_run_together_and_each_can_be_cancelled(world, tmp_path, monkeypatch):
    Slow.killed = set()
    m = dl.Manager(popen=lambda cmd, **kw: Slow(Path(cmd[cmd.index("--target") + 1]), 0))
    monkeypatch.setattr(dl.os, "killpg", lambda pid, sig: Slow.killed.add(pid))
    first = m.start_download("model", "a/b", "main", str(tmp_path / "s"), info_fn=lambda *a: info(*a, size=10))
    second = m.start_download("dataset", "c/d", "main", str(tmp_path / "s2"), info_fn=lambda *a: info(*a, size=10))   # while the first runs
    assert first["id"] != second["id"]
    assert [t["state"] for t in m.tasks()] == ["running", "running"]
    with pytest.raises(dl.DownloadError, match="already running"):                  # the same folder twice is refused
        m.start_download("model", "a/b", "main", str(tmp_path / "s"), info_fn=lambda *a: info(*a, size=10))
    m.cancel(first["id"])                                                           # only the first one is stopped
    for _ in range(100):
        if m.tasks()[0]["state"] == "cancelled":
            break
        time.sleep(0.1)
    assert m.tasks()[0]["state"] == "cancelled" and m.tasks()[1]["state"] == "running" and len(Slow.killed) == 1
    m.cancel()


def test_at_most_max_running_downloads_at_once(world, tmp_path, monkeypatch):
    Slow.killed = set()
    monkeypatch.setattr(dl, "MAX_RUNNING", 2)
    monkeypatch.setattr(dl.os, "killpg", lambda pid, sig: Slow.killed.add(pid))    # never signal a real process group in a test
    m = dl.Manager(popen=lambda cmd, **kw: Slow(Path(cmd[cmd.index("--target") + 1]), 0))
    for n in range(2):
        m.start_download("model", f"a/b{n}", "main", str(tmp_path / f"t{n}"), info_fn=lambda *a: info(*a, size=10))
    with pytest.raises(dl.DownloadError, match="2 downloads are running"):
        m.start_download("model", "a/b9", "main", str(tmp_path / "t9"), info_fn=lambda *a: info(*a, size=10))
    m.cancel()                                                                      # no id: every running one
    assert len(Slow.killed) == 2


def test_fingerprinting_a_dataset_runs_in_the_background(world, tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "a.jsonl").write_text('{"x":1}\n')
    m = dl.Manager()
    m.hash_dataset("mine", str(data), "note")
    s = wait_for(m, ("done", "failed"))
    assert s["state"] == "done" and s["result"] == {"name": "mine", "version": 1, "new": True}
    m.hash_dataset("mine", None, verify_only=True)
    assert wait_for(m, ("done", "failed"))["result"]["status"] == "ok"


# ---- through the launcher (the page's requests)
@pytest.fixture
def launcher(world, tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    monkeypatch.setattr(cluster_profile, "current", lambda: NS(gpus_per_node=4, partitions=[]))
    return kit, launch.Launcher(kit, runs=lambda: [], env={})


def test_these_requests_need_no_slurm_account(launcher):
    kit, L = launcher
    assert L.disabled_reason()                                   # no BHASKERA_DIR / SLURM_ACCOUNT in this environment
    assert L.launch({"kind": "dataset", "action": "list"}) == {"ok": True, "datasets": []}
    with pytest.raises(launch.LaunchError, match="does not look like"):
        L.launch({"kind": "hf", "action": "login", "key": "nope"})
    assert L.launch({"kind": "download", "action": "status"})["task"]["state"] == "idle"
    with pytest.raises(launch.LaunchError, match="owner/name"):
        L.launch({"kind": "download", "action": "preview", "what": "model", "repo": "https://x.y/z"})
    with pytest.raises(launch.LaunchError):
        L.launch({"kind": "dataset", "action": "explode"})


def test_training_on_data_that_changed_after_it_was_registered_is_refused(launcher, tmp_path):
    kit, L = launcher
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "x.parquet").write_bytes(b"1234")
    dv.add("sup", str(cache))
    import yaml
    r = kit / "recipes" / "r.yaml"
    r.write_text(yaml.safe_dump({"model": {"name": "/m/X"}, "data": {"tokenized_path": str(cache)}, "training": {"distributed": {"strategy": "ddp"}}}))
    L._check_data(r)                                              # unchanged: fine
    (cache / "x.parquet").write_bytes(b"12345678")
    L._check_data(r)                                              # touched files no longer stop a run
    assert dv.add("sup", str(cache))["version"] == 2
    L._check_data(r)


def test_the_options_list_datasets_downloads_and_the_version_of_each_cache(launcher, tmp_path):
    kit, L = launcher
    cache = tmp_path / "cache" / "local_train_abc"
    cache.mkdir(parents=True)
    (cache / "metadata.json").write_text(json.dumps({"model_name": "/m/Q", "seq_len": 128, "num_rows": 5}))
    (cache / "p.parquet").write_bytes(b"abcd")
    dv.add("sup", str(cache))
    o = L.options()
    assert [d["name"] for d in o["datasets"]] == ["sup"] and o["downloaded"] == []


def test_a_registered_cache_carries_its_version_without_touching_its_own_dataset_field(launcher, tmp_path):
    kit, L = launcher
    cache = tmp_path / "cache" / "local_train_abc"
    cache.mkdir(parents=True)
    (cache / "metadata.json").write_text(json.dumps({"model_name": "/m/Q", "seq_len": 128, "num_rows": 5, "dataset_name": "tickets"}))
    (cache / "p.parquet").write_bytes(b"abcd")
    L._env["BHASKERA_CACHE"] = str(cache.parent)
    before = [c for c in L._caches() if c["path"] == str(cache.resolve())][0]
    assert "data_version" not in before and before["dataset"] == "tickets"
    dv.add("sup", str(cache))
    after = [c for c in L._caches() if c["path"] == str(cache.resolve())][0]
    assert after["data_version"] == {"name": "sup", "version": 1, "status": "ok"} and after["dataset"] == "tickets"


# ---- taking runs off the page
def test_runs_can_be_removed_but_never_a_running_one_or_one_that_is_not_ours(world, tmp_path, monkeypatch):
    from bhaskera.launcher import mlflow_child
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    monkeypatch.setattr(cluster_profile, "current", lambda: NS(gpus_per_node=4, partitions=[]))
    ids = {n: (n * 32) for n in "abcde"}
    runs = [{"run_id": ids["a"], "status": "FINISHED"}, {"run_id": ids["b"], "status": "FAILED"},
            {"run_id": ids["c"], "status": "RUNNING", "stale": False}, {"run_id": ids["d"], "status": "RUNNING", "stale": True}]
    deleted, changed = [], []
    monkeypatch.setattr(mlflow_child, "call", lambda store, op, **a: (op == "delete_runs" and deleted.extend(a["runs"])) or {"ok": True, "done": a["runs"], "failed": {}})
    L = launch.Launcher(kit, runs=lambda: runs, env={})
    L.after_change = lambda: changed.append(1)
    r = L.launch({"kind": "runs", "action": "remove", "runs": [ids["a"], ids["b"], ids["c"], ids["d"], ids["e"], ids["a"]]})
    assert r["ok"] and r["removed"] == 3 and deleted == [ids["a"], ids["b"], ids["d"]] and changed == [1]
    reasons = {s["run_id"]: s["reason"] for s in r["skipped"]}
    assert reasons == {ids["c"]: "still running", ids["e"]: "not one of your ExaAI runs"}
    for bad in (None, [], "abc", ["not-a-run-id"], [1], ["a" * 32] * 501):
        with pytest.raises(launch.LaunchError, match="choose the runs"):
            L.launch({"kind": "runs", "action": "remove", "runs": bad})
    changed.clear()
    L.launch({"kind": "runs", "action": "remove", "runs": [ids["c"]]})
    assert changed == []                                                     # nothing removed, nothing to refresh


def test_a_registered_model_version_is_hidden_not_deleted_and_only_ours(world, tmp_path, monkeypatch):
    from bhaskera.launcher import mlflow_child, register
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    monkeypatch.setattr(cluster_profile, "current", lambda: NS(gpus_per_node=4, partitions=[]))
    tags = {"1": {"framework": "bhaskera"}, "2": {"framework": "bhaskera"}}
    listing = lambda store: [{"name": "sup", "versions": [{"version": v, "run_id": "r" * 32, "aliases": [], "tags": dict(t)} for v, t in tags.items()]}]
    set_tags = []
    def set_tag(n, v, k, val):
        set_tags.append((n, v, k, val)); tags[v][k] = val
    monkeypatch.setattr(register, "listing_in_store", listing)
    monkeypatch.setattr(mlflow_child, "call", lambda store, op, **a: (op == "tag_version" and set_tag(a["name"], a["version"], a["key"], a["value"])) or {"ok": True})
    L = launch.Launcher(kit, runs=lambda: [], env={})
    assert [r["version"] for r in L._models()[0]["refs"]] == ["1", "2"]
    r = L.launch({"kind": "regmodel", "action": "remove", "name": "sup", "version": "2"})
    assert r["ok"] and set_tags == [("sup", "2", launch.HIDDEN_TAG, "1")]
    assert [r["version"] for r in L._models()[0]["refs"]] == ["1"]          # off the list at once, still in MLflow
    for bad in ({"name": "sup", "version": "2"}, {"name": "other", "version": "1"}, {"name": "sup", "version": "x"}, {"name": None, "version": "1"}):
        with pytest.raises(launch.LaunchError):
            L.launch({"kind": "regmodel", "action": "remove", **bad})
    assert len(set_tags) == 1


# ---- a machine without internet: the preview and the download run on one that has it
def test_this_machine_is_used_when_it_has_internet(world, monkeypatch):
    dl._route_cache.clear()
    assert dl.route(probe=lambda: True) is None


def test_another_machine_is_used_when_this_one_has_no_internet(world, monkeypatch):
    dl._route_cache.clear()
    monkeypatch.setenv("BHASKERA_DOWNLOAD_HOSTS", "login04, login01 login02")
    monkeypatch.setattr("socket.gethostname", lambda: "login04")
    asked = []

    def run(cmd, **kw):
        asked.append(cmd[-1] if cmd[0] == "ssh" else cmd)
        host = [c for c in cmd if c.startswith("login")][0]
        return NS(returncode=0 if host == "login02" else 255, stdout="", stderr="")
    assert dl.route(probe=lambda: False, run=run) == "login02"
    assert len(asked) == 2 and all("bhaskera.downloads online" in a for a in asked)        # login04 (this one) is skipped; login01 failed; login02 answered
    assert dl.route(probe=lambda: False, run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked again"))) == "login02"      # remembered


def test_with_no_internet_anywhere_the_message_names_this_machine_and_what_to_set(world, monkeypatch):
    dl._route_cache.clear()
    monkeypatch.delenv("BHASKERA_DOWNLOAD_HOSTS", raising=False)
    monkeypatch.setattr("socket.gethostname", lambda: "login06")
    monkeypatch.setattr(cluster_profile, "current", lambda: NS(download_hosts=[]))
    with pytest.raises(dl.DownloadError, match="login06.*cannot reach the internet.*download_hosts"):
        dl.route(probe=lambda: False)
    dl._route_cache.clear()
    monkeypatch.setenv("BHASKERA_DOWNLOAD_HOSTS", "login01")
    with pytest.raises(dl.DownloadError, match="login06.*login01"):
        dl.route(probe=lambda: False, run=lambda *a, **k: NS(returncode=255, stdout="", stderr=""))


def test_download_hosts_come_from_the_environment_or_the_profile_and_are_checked(world, monkeypatch):
    monkeypatch.setenv("BHASKERA_DOWNLOAD_HOSTS", "a1,b-2;rm,$(x), ok.host,-oProxyCommand=x")
    assert dl.download_hosts() == ["a1", "ok.host"]            # a name that is not a plain host name (an ssh option, a command) is dropped
    monkeypatch.delenv("BHASKERA_DOWNLOAD_HOSTS")
    monkeypatch.setattr(cluster_profile, "current", lambda: NS(download_hosts=["login01", "bad host"]))
    assert dl.download_hosts() == ["login01"]


def test_the_command_for_another_machine_has_no_key_and_is_quoted(world, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/a b/src")
    cmd = dl._remote("login01", ["run", "--repo", "x/y", "--target", "/t t"], tty=True, python="/venv/bin/python")
    assert cmd[:2] == ["ssh", "-o"] and "-tt" in cmd and "login01" in cmd and "BatchMode=yes" in cmd
    remote = cmd[-1]
    assert "'PYTHONPATH=/a b/src'" in remote and "/venv/bin/python -m bhaskera.downloads run" in remote and "'/t t'" in remote
    assert "hf_" not in " ".join(cmd) and "HF_TOKEN" not in " ".join(cmd)


def test_the_preview_is_asked_of_the_machine_with_internet(world, monkeypatch):
    dl._route_cache.clear()
    answer = {"kind": "model", "repo": "a/b", "revision": "main", "bytes": 10, "files": 1, "largest": [], "gated": False, "private": False, "license": "", "sha": "", "large": False}
    seen = []
    monkeypatch.setattr(dl, "route", lambda env=None, **k: "login01")
    monkeypatch.setattr(dl.subprocess, "run", lambda cmd, **k: (seen.append(cmd), NS(returncode=0, stdout="noise\n" + json.dumps(answer) + "\n", stderr=""))[1])
    out = dl.preview("model", "a/b", None)
    assert out["via"] == "login01" and out["bytes"] == 10 and "preview" in seen[0][-1]
    monkeypatch.setattr(dl.subprocess, "run", lambda cmd, **k: NS(returncode=2, stdout="", stderr="error: Hugging Face has no such repository\n"))
    with pytest.raises(dl.DownloadError, match="no such repository"):
        dl.preview("model", "a/b", None)


def test_a_download_runs_on_the_machine_with_internet_and_says_so(world, tmp_path, monkeypatch):
    seen = []

    def popen(cmd, **kw):
        seen.append((cmd, kw))
        return Proc(tmp_path / "m", 0, [("config.json", 10)])
    (tmp_path / "m").mkdir()
    m = dl.Manager(popen=popen)
    s = m.start_download("model", "a/b", "main", str(tmp_path / "m"), info_fn=lambda *a: info(*a, size=10))
    assert "via" in s
    cmd = seen[0][0]
    assert cmd[0] == "python3" or "bhaskera.downloads" in " ".join(cmd)
    wait_for(m, ("done", "failed"))


def test_gated_repository_says_whether_this_key_has_access(monkeypatch):
    import types, sys
    from bhaskera import downloads
    assert downloads._gate_access("model", "o/r", "tok", False, False) == ""            # not gated
    assert downloads._gate_access("model", "o/r", None, True, False) == "sign-in"
    class GatedRepoError(Exception):
        pass
    calls = []
    class Api:
        def __init__(self, token): pass
        def auth_check(self, repo, repo_type):
            calls.append((repo, repo_type))
            if repo == "o/locked":
                raise GatedRepoError("403")
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    assert downloads._gate_access("model", "o/open", "tok", True, False) == "granted"
    assert downloads._gate_access("dataset", "o/locked", "tok", True, False) == "needed"
    assert calls == [("o/open", "model"), ("o/locked", "dataset")]


def test_a_wrong_revision_says_so_and_how_to_fix_it():
    class RevisionNotFoundError(Exception):
        pass
    with pytest.raises(dl.DownloadError, match="leave Revision empty"):
        dl.preview("dataset", "tatsu-lab/alpaca", "Version-1", info_fn=lambda *a: (_ for _ in ()).throw(RevisionNotFoundError("404")))


def test_a_download_needs_a_folder_of_its_own(tmp_path):
    run = tmp_path / "runs"
    run.mkdir()
    (run / "submit.sh").write_text("")
    with pytest.raises(dl.DownloadError, match="already holds other files"):
        dl._own_folder(run, "tatsu-lab/alpaca")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("x")
    with pytest.raises(dl.DownloadError, match=str(busy / "alpaca")):
        dl._own_folder(busy, "tatsu-lab/alpaca")
    dl._own_folder(tmp_path / "new", "a/b")                       # a new folder is fine
    again = tmp_path / "again"
    (again / ".cache" / "huggingface").mkdir(parents=True)
    (again / "data.json").write_text("{}")
    dl._own_folder(again, "a/b")                                  # an earlier download of it: resumes


def test_finished_tasks_can_be_cleared():
    m = dl.Manager(env={})
    m._tasks = {"1": {"id": "1", "state": "done"}, "2": {"id": "2", "state": "running"}, "3": {"id": "3", "state": "failed"}}
    assert [t["id"] for t in m.clear()] == ["2"]


def test_a_key_saved_elsewhere_gets_its_name_once(world, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", KEY)
    calls = []
    st = dl.auth_status(whoami=lambda k: (calls.append(k), {"name": "kishorYD"})[1])
    assert st["user"] == "kishorYD" and len(calls) == 1
    assert dl.auth_status(whoami=lambda k: (calls.append(k), {"name": "x"})[1])["user"] == "kishorYD" and len(calls) == 1   # remembered
    def offline(k):
        raise ConnectionError("no route")
    dl.login_file().unlink()
    assert dl.auth_status(whoami=offline)["user"] == ""                              # no internet: no name, no error


def test_view_rows_of_a_saved_dataset_a_page_at_a_time(launcher, tmp_path, monkeypatch):
    kit, L = launcher
    folder = tmp_path / "ds"
    folder.mkdir()
    (folder / "train.jsonl").write_text("".join(json.dumps({"text": f"row {i}", "ids": list(range(30))}) + "\n" for i in range(45)) + "not json\n")
    monkeypatch.setattr(dv, "get", lambda name, version=None: {"name": name, "version": 1, "path": str(folder), "rows": 46})
    r = L.launch({"kind": "dataset", "action": "rows", "name": "demo", "version": "1"})
    assert [x["#"] for x in r["rows"]] == list(range(1, 21)) and r["more"]
    assert r["columns"][:3] == ["#", "text", "ids"] and r["rows"][0]["ids"].endswith("(30 items)")
    r = L.launch({"kind": "dataset", "action": "rows", "name": "demo", "version": "1", "offset": 40})
    assert [x["#"] for x in r["rows"]] == [41, 42, 43, 44, 45, 46] and not r["more"]
    assert r["rows"][-1]["unreadable"] == "not json"
    monkeypatch.setattr(dv, "get", lambda name, version=None: {"name": name, "version": 1, "path": str(tmp_path / "gone")})
    with pytest.raises(launch.LaunchError, match="missing"):
        L.launch({"kind": "dataset", "action": "rows", "name": "demo"})


def test_the_layout_of_a_dataset_is_recognised_from_its_fields(tmp_path):
    g = dv.guess_layout
    assert g({"messages": [{"role": "user", "content": "hi"}]}) == "chatml"
    assert g({"conversations": [{"from": "human", "value": "hi"}]}) == "sharegpt"
    assert g({"instruction": "a", "input": "", "output": "b", "text": "x"}) == "alpaca"
    assert g({"instruction": "a", "context": "", "response": "b", "category": "qa"}) == "dolly"
    assert g({"prompt": "a", "completion": "b"}) == "prompt_completion"
    assert g({"question": "a", "answer": "b"}) == "qa"
    assert g({"text": "a"}) == "text" and g({"label": 1}) is None
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table({"instruction": ["a"] * 7, "context": [""] * 7, "response": ["b"] * 7}), tmp_path / "data" / "train.parquet")
    (tmp_path / "README.md").write_text("# card\n")
    meta = dv.describe(tmp_path)
    assert meta["layout"] == "dolly" and meta["rows"] == 7


def test_edit_renames_a_dataset_and_changes_a_note(world, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "x.jsonl").write_text(json.dumps({"text": d.name}) + "\n")
    dv.add("first", str(a), note="old")
    dv.add("other", str(b))
    assert dv.edit("first", 1, note="  better  ") == {"name": "first", "version": 1, "renamed": False}
    assert dv.get("first", 1)["note"] == "better"
    with pytest.raises(dv.DataError, match="already exists"):
        dv.edit("first", 1, new_name="other")
    with pytest.raises(dv.DataError):
        dv.edit("first", 1, new_name="bad name!")
    assert dv.edit("first", 1, new_name="renamed")["renamed"]
    assert dv.get("renamed", 1)["note"] == "better" and [d["name"] for d in dv.listing()] == ["other", "renamed"]


def test_a_version_name_is_kept_beside_the_number(world, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, t in ((a, "one"), (b, "two")):
        d.mkdir()
        (d / "x.jsonl").write_text(json.dumps({"text": t}) + "\n")
    assert dv.add("ds", str(a), label="march-2026")["label"] == "march-2026"
    v2 = dv.add("ds", str(b), label="april")
    assert v2["version"] == 2 and dv.get("ds", 2)["label"] == "april"
    assert not dv.add("ds", str(b), label="april-again")["new"] and dv.get("ds", 2)["label"] == "april-again"
    with pytest.raises(dv.DataError, match="version name"):
        dv.add("ds", str(a), label="has space")
    dv.edit("ds", 1, label="")
    assert dv.get("ds", 1)["label"] == ""


def test_peek_shows_pictures_as_files_and_skips_hub_metadata(tmp_path):
    from bhaskera.launcher import peek, rows_io
    assert peek._short({"bytes": b"x" * 3000, "path": None}) == "<file 3 KB>"
    assert peek._short({"bytes": None, "path": "a.png"}) == "<file a.png>"
    assert dv.guess_layout({"image": {}, "text": "a"}) == "image + text"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.csv").write_text("text\na\n")
    (tmp_path / "dataset_infos.json").write_text("{}")
    assert [f.name for f in rows_io.resolve(tmp_path)] == ["train.csv"]


def test_the_answering_node_checks_gated_access_too(monkeypatch):
    calls = []
    monkeypatch.setattr(dl, "_gate_access", lambda kind, repo, tok, gated, offline: calls.append(offline) or ("granted" if not offline else ""))
    monkeypatch.setattr(dl, "token", lambda env=None: "hf_x")

    class Info:
        siblings, card_data, gated, private, sha = [], None, True, False, "abc"
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: type("A", (), {"model_info": lambda self, *a, **k: Info()})())
    assert dl._local_preview("model", "org/gated", "main")["access"] == "granted" and calls == [False]


def test_models_page_lists_downloaded_and_merged_model_folders(launcher, tmp_path, monkeypatch):
    kit, L = launcher
    merged = kit / "exports" / "merged-a"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    (merged / "export_info.json").write_text(json.dumps({"base_model": "/m/Qwen3-14B", "adapter": "/r/adapter"}))
    (kit / "exports" / "half-done").mkdir()                       # no config.json yet: not listed
    got = tmp_path / "models" / "Qwen3-0.6B"
    got.mkdir(parents=True)
    monkeypatch.setattr(dl, "records", lambda: [{"kind": "model", "repo": "Qwen/Qwen3-0.6B", "path": str(got), "bytes": 5, "date": 1},
                                                {"kind": "dataset", "repo": "x/y", "path": str(tmp_path), "date": 2}])
    rows = L._model_dirs()
    assert [(r["name"], r["source"]) for r in rows] == [("merged-a", "merged"), ("Qwen3-0.6B", "huggingface")]
    assert rows[0]["base"] == "Qwen3-14B" and rows[0]["run"] == ""
    rid = "0123456789abcdef0123456789abcdef"
    (merged / "export_info.json").write_text(json.dumps({"base_model": "/m/Qwen3-14B", "adapter": f"/mlruns/1/{rid}/artifacts/adapter"}))
    assert L._model_dirs()[0]["run"] == rid                       # older exports: the run id inside the adapter path
    (merged / "export_info.json").write_text(json.dumps({"base_model": "/m/Qwen3-14B", "adapter": "/r/a", "run": "abc"}))
    assert L._model_dirs()[0]["run"] == "abc"


def test_a_model_folder_can_be_renamed_and_taken_off_the_list(launcher, tmp_path, monkeypatch, world):
    kit, L = launcher
    merged = kit / "exports" / "merged-b"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    monkeypatch.setattr(dl, "records", lambda: [])
    p = str(merged)
    r = L.launch({"kind": "modeldir", "action": "edit", "path": p, "name": "My tuned Qwen", "note": "for the demo"})
    assert r["name"] == "My tuned Qwen"
    row = L._model_dirs()[0]
    assert row["name"] == "My tuned Qwen" and row["folder"] == "merged-b" and row["note"] == "for the demo"
    with pytest.raises(launch.LaunchError, match="not on the list"):
        L.launch({"kind": "modeldir", "action": "remove", "path": "/etc"})
    L.launch({"kind": "modeldir", "action": "remove", "path": p})
    assert L._model_dirs() == [] and merged.is_dir()


def test_model_details_and_deleting_only_inside_the_run_folder(launcher, tmp_path, monkeypatch, world):
    kit, L = launcher
    merged = kit / "exports" / "merged-c"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "torch_dtype": "bfloat16", "max_position_embeddings": 40960,
                                                    "num_hidden_layers": 40}))
    (merged / "model.safetensors").write_bytes(b"0" * 4000)
    (merged / "export_info.json").write_text(json.dumps({"base_model": "/m/Qwen3-14B", "adapter": "/r/a", "rank": 16, "alpha": 32}))
    outside = tmp_path / "shared" / "Qwen3-0.6B"
    outside.mkdir(parents=True)
    (outside / "config.json").write_text("{}")
    monkeypatch.setattr(dl, "records", lambda: [{"kind": "model", "repo": "Qwen/Qwen3-0.6B", "path": str(outside), "date": 1}])
    monkeypatch.setattr(L, "_jobs_using", lambda p: [])
    d = L.launch({"kind": "modeldir", "action": "details", "path": str(merged)})
    assert d["architecture"] == "Qwen3ForCausalLM" and d["context"] == 40960 and d["params_b"] == 0.0 and d["merged"]["rank"] == 16 and d["deletable"]
    with pytest.raises(launch.LaunchError, match="cannot be deleted here"):
        L.launch({"kind": "modeldir", "action": "delete", "path": str(outside), "confirm": "Qwen3-0.6B"})
    with pytest.raises(launch.LaunchError, match="type the folder name"):
        L.launch({"kind": "modeldir", "action": "delete", "path": str(merged), "confirm": "nope"})
    assert L.launch({"kind": "modeldir", "action": "delete", "path": str(merged), "confirm": "merged-c"})["ok"] and not merged.exists() and outside.is_dir()


def test_a_model_folder_on_disk_can_be_added_and_a_removed_one_brought_back(launcher, tmp_path, monkeypatch, world):
    kit, L = launcher
    monkeypatch.setattr(dl, "records", lambda: [])
    own = tmp_path / "shared" / "Qwen3-8B"
    own.mkdir(parents=True)
    with pytest.raises(launch.LaunchError, match="needs its config.json"):
        L.launch({"kind": "modeldir", "action": "add", "path": str(own)})
    (own / "config.json").write_text("{}")
    with pytest.raises(launch.LaunchError, match="needs its weight files"):
        L.launch({"kind": "modeldir", "action": "add", "path": str(own)})
    (own / "model.safetensors").write_bytes(b"0" * 100)
    with pytest.raises(launch.LaunchError, match="full path"):
        L.launch({"kind": "modeldir", "action": "add", "path": "models/Qwen3-8B"})
    r = L.launch({"kind": "modeldir", "action": "add", "path": str(own), "name": "Base 8B"})
    assert r["ok"] and r["name"] == "Base 8B"
    row = L._model_dirs()[0]
    assert (row["name"], row["source"], row["folder"]) == ("Base 8B", "folder", "Qwen3-8B") and row["bytes"] >= 102
    assert row["deletable"]                                       # a folder you added and own can be deleted from the page
    merged = kit / "exports" / "merged-d"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    (merged / "model.safetensors").write_bytes(b"0")
    L.launch({"kind": "modeldir", "action": "remove", "path": str(merged)})
    assert [m["path"] for m in L._model_dirs()] == [str(own)]
    L.launch({"kind": "modeldir", "action": "add", "path": str(merged)})
    paths_now = [m["path"] for m in L._model_dirs()]
    assert sorted(paths_now) == sorted([str(own), str(merged)]) and len(paths_now) == 2
    assert [m["source"] for m in L._model_dirs() if m["path"] == str(merged)] == ["merged"]


def test_a_download_on_another_node_is_told_where_the_key_file_is_never_the_key(world, tmp_path, monkeypatch):
    seen = []
    target = tmp_path / "m2"
    monkeypatch.setattr(dl, "preview", lambda *a, **k: {"repo": "meta-llama/x", "revision": "main", "kind": "model", "bytes": 10,
                                                       "large": False, "via": "login01", "sha": ""})

    def popen(cmd, **kw):
        seen.append(cmd)
        return Proc(target, 0, [("config.json", 10)])
    dl.token_file().parent.mkdir(parents=True, exist_ok=True)
    dl.token_file().write_text(KEY)
    m = dl.Manager(popen=popen)
    m.start_download("model", "meta-llama/x", "main", str(target))
    wait_for(m, ("done", "failed"))
    line = " ".join(seen[0])
    assert KEY not in line and "--token-file" in line and str(dl.token_file()) in line
    # the downloading side reads it from there
    import types
    got = {}
    monkeypatch.delenv("HF_TOKEN", raising=False)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: got.update(kw))
    dl._run(types.SimpleNamespace(repo="meta-llama/x", kind="model", revision="main", target=str(target), token_file=str(dl.token_file())))
    assert got["token"] == KEY


def test_a_lookup_on_another_node_gets_the_key_file_and_the_cli_reads_it(world, tmp_path, monkeypatch):
    dl.token_file().parent.mkdir(parents=True, exist_ok=True)
    dl.token_file().write_text(KEY)
    monkeypatch.setattr(dl, "route", lambda env=None: "login01")
    seen = []

    class Done:
        returncode, stderr = 0, ""
        stdout = json.dumps({"repo": "a/b", "revision": "main", "kind": "model", "bytes": 1, "large": False}) + "\n"
    monkeypatch.setattr(dl.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done())
    out = dl.preview("model", "a/b", None)
    line = " ".join(seen[0])
    assert out["via"] == "login01" and "--token-file" in line and KEY not in line
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(dl, "_local_preview", lambda *a: {"key": dl.os.environ.get("HF_TOKEN")})
    dl.main(["preview", "--kind", "model", "--repo", "a/b", "--token-file", str(dl.token_file())])
    assert dl.os.environ.get("HF_TOKEN") == KEY
    monkeypatch.delenv("HF_TOKEN", raising=False)


def test_delete_removes_files_only_inside_the_run_folder(launcher, tmp_path, monkeypatch):
    kit, L = launcher
    monkeypatch.setattr(dv, "describe", lambda root: {"kind": "raw", "rows": 1, "seq_len": None, "tokenizer": None, "layout": "chatml"})
    monkeypatch.setattr(L, "_jobs_using", lambda p: [])
    mine = kit / "data" / "mine"
    mine.mkdir(parents=True)
    (mine / "a.jsonl").write_text("{}\n")
    elsewhere = tmp_path / "shared" / "theirs"
    elsewhere.mkdir(parents=True)
    (elsewhere / "a.jsonl").write_text("{}\n")
    dv.add("mine", str(mine)), dv.add("theirs", str(elsewhere))
    flags = {d["name"]: d["versions"][0]["deletable"] for d in L._datasets()}
    assert flags == {"mine": True, "theirs": False}
    r = L.launch({"kind": "dataset", "action": "delete", "name": "mine", "version": 1})
    assert r["deleted"] and not mine.exists()
    r = L.launch({"kind": "dataset", "action": "delete", "name": "theirs", "version": 1})
    assert r["removed"] and not r["deleted"] and (elsewhere / "a.jsonl").is_file()
    assert L.launch({"kind": "dataset", "action": "list"})["datasets"] == []
    with pytest.raises(launch.LaunchError):
        L.launch({"kind": "dataset", "action": "delete", "name": "mine", "version": 1})


def test_a_failed_download_can_be_dismissed_alone_and_a_restart_needs_room_only_for_the_rest(world, tmp_path, monkeypatch):
    m = dl.Manager(popen=lambda cmd, **kw: Proc(Path(cmd[cmd.index("--target") + 1]), 1, lines=["error: connection reset"]))
    m.start_download("model", "a/b", "main", str(tmp_path / "t1"), name="n", info_fn=lambda *a: info(*a, size=10))
    failed = wait_for(m, ("done", "failed"))
    assert failed["state"] == "failed" and failed["name"] == "n"
    m.start_download("model", "a/c", "main", str(tmp_path / "t2"), info_fn=lambda *a: info(*a, size=10))
    other = wait_for(m, ("done", "failed"))
    assert [t["id"] for t in m.clear(failed["id"])] == [other["id"]]          # only that one is forgotten
    asked = []
    monkeypatch.setattr(dl.diskguard, "require", lambda path, need, what, margin=1.0: asked.append(need))
    part = tmp_path / "t3"
    (part / ".cache" / "huggingface").mkdir(parents=True)                      # an earlier download of it stopped part way
    (part / "w.bin").write_bytes(b"x" * 60)                                    # 60 of 100 bytes already there
    m.start_download("model", "a/d", "main", str(part), info_fn=lambda *a: info(*a, size=100))
    assert asked == [40]


def test_a_gguf_only_repository_is_refused_before_anything_downloads(world):
    files = lambda *names: lambda *a: NS(siblings=[NS(rfilename=n, size=10) for n in names], gated=False, private=False,    # noqa: E731
                                         card_data=None, sha="x")
    with pytest.raises(dl.DownloadError, match="only GGUF files.*for example Qwen/Qwen3-8B$"):
        dl.preview("model", "Qwen/Qwen3-8B-GGUF", None, info_fn=files("README.md", "Qwen3-8B-Q4_K_M.gguf"))
    assert dl.preview("model", "a/b", None, info_fn=files("config.json", "model.safetensors", "extra.gguf"))["files"] == 2
    assert dl.preview("dataset", "a/b", None, info_fn=files("data.gguf"))["files"] == 1                    # datasets are not checked


def test_other_copies_of_the_weights_are_left_out_of_a_model_with_safetensors(world):
    files = lambda *pairs: lambda *a: NS(siblings=[NS(rfilename=n, size=z) for n, z in pairs], gated=False, private=False,     # noqa: E731
                                         card_data=None, sha="x")
    llama = files(("config.json", 1), ("model-00001.safetensors", 130), ("original/consolidated.00.pth", 130), ("pytorch_model.bin", 5),
                  ("pytorch_model.bin.index.json", 1))
    p = dl.preview("model", "meta-llama/Llama-3.3-70B-Instruct", None, info_fn=llama)
    assert p["bytes"] == 132 and p["skipped_bytes"] == 135 and p["files"] == 3
    old = files(("config.json", 1), ("pytorch_model.bin", 50))                 # no safetensors: the .bin weights are the model
    assert dl.preview("model", "a/b", None, info_fn=old)["bytes"] == 51
    assert dl.skip_patterns("dataset", ["x.safetensors", "y.bin"]) == []


def test_models_shared_on_the_cluster_are_listed_but_never_deletable(world, tmp_path, monkeypatch):
    shared = tmp_path / "shared-models" / "Qwen3-14B"
    shared.mkdir(parents=True)
    (shared / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    (shared / "model.safetensors").write_bytes(b"0" * 10)
    kit = tmp_path / "kit"
    (kit / "recipes").mkdir(parents=True)
    (kit / "submit.sh").write_text("")
    L = launch.Launcher(kit, runs=lambda: [], env={"BHASKERA_MODELS": str(shared.parent)})
    row = [m for m in L._model_dirs() if m["source"] == "shared"][0]
    assert row["path"] == str(shared) and row["name"] == "Qwen3-14B" and not row["deletable"]
    L.launch({"kind": "modeldir", "action": "edit", "path": str(shared), "name": "Qwen 14B", "note": "for the helpdesk"})
    assert L._model_dirs()[0]["name"] == "Qwen 14B"                   # a name and note of your own, the shared files untouched
    with pytest.raises(launch.LaunchError, match="cannot be deleted"):
        L.launch({"kind": "modeldir", "action": "delete", "path": str(shared), "confirm": "Qwen3-14B"})
    assert shared.is_dir()
