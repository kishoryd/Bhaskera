"""Download a model or a dataset from Hugging Face into a folder you choose, and sign in with your Hugging Face key.

Compute nodes have no internet, so models and data have to be on disk before a job starts. This runs on the machine that serves
the dashboard (a login node), as the user, and writes into the folder the user names.

* The repository name is checked against Hugging Face's own format, and only Hugging Face is contacted: the page never takes a web address.
* The folder must be a full path the user can write to. System folders are refused, and the operating system's permissions still apply.
* A download is a separate process that can be cancelled, and starting the same download again resumes it (finished files are kept).
* **Sign in:** a key pasted on the page is checked with Hugging Face when the node has internet, then kept in ``<hf home>/token``
  (readable by the user only), the place ``huggingface-cli login`` uses, with the Hugging Face account name and the time of the sign-in in
  ``<hf home>/last-login``. Nothing else about the user is kept. It is never shown again, never logged and never put in a command line: a download gets it through
  its environment. Sign out deletes the file.
* A finished model is remembered (``<settings>/downloads.json``) so that the model lists offer it; a finished dataset is registered as a
  dataset version, with the repository and revision as its source.
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from . import dataparts, dataversions, diskguard, paths

REPO = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9._-]{0,95}/)?[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
TOKEN = re.compile(r"^hf_[A-Za-z0-9]{20,200}$")
KINDS = ("model", "dataset")
DENIED = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys", "/dev", "/var", "/opt", "/root", "/run", "/srv")
LARGE_BYTES = 50 << 30
MAX_WORKERS = "4"


MAX_RUNNING = 6                     # downloads and fingerprinting jobs that may run at the same time


class DownloadError(ValueError):
    """A problem with the request, in words for the person who made it."""


def _clean(text: str) -> str:
    return re.sub(r"hf_[A-Za-z0-9]{8,}", "hf_…", text or "")


# ---------------------------------------------------------------- sign in
def _hf_dir(env: Optional[dict] = None) -> Path:
    env = os.environ if env is None else env
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"])
    return paths.hf_home(env) or (Path.home() / ".cache" / "huggingface")


def token_file(env: Optional[dict] = None) -> Path:
    return _hf_dir(env) / "token"


def token(env: Optional[dict] = None) -> Optional[str]:
    """The key in use: $HF_TOKEN, else the saved file (this run folder's, else the usual Hugging Face place)."""
    env = os.environ if env is None else env
    given = (env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if given:
        return given
    for f in (token_file(env), Path.home() / ".cache" / "huggingface" / "token"):
        try:
            text = f.read_text().strip()
            if text:
                return text
        except OSError:
            continue
    return None


def token_path(env: Optional[dict] = None) -> Optional[Path]:
    """The saved file the key is read from (None when the key comes only from $HF_TOKEN or there is none)."""
    for f in (token_file(env), Path.home() / ".cache" / "huggingface" / "token"):
        try:
            if f.read_text().strip():
                return f
        except OSError:
            continue
    return None


def _whoami(tok: str) -> dict:
    from huggingface_hub import HfApi
    return HfApi(token=tok).whoami()


def login_file(env: Optional[dict] = None) -> Path:
    return _hf_dir(env) / "last-login"


def _login_record(env: Optional[dict] = None) -> dict:
    """{'time', 'user'} of the last sign-in (the Hugging Face account name, when it could be checked)."""
    try:
        text = login_file(env).read_text().strip()
    except OSError:
        return {}
    try:
        rec = json.loads(text)
        return rec if isinstance(rec, dict) else {"time": float(rec)}
    except ValueError:
        return {}


def _write_private(f: Path, text: str) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(f), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(text)
    os.chmod(f, 0o600)


def auth_status(env: Optional[dict] = None, whoami: Optional[Callable[[str], dict]] = None) -> dict:
    """{'signed_in', 'source', 'user', 'last_login'}: whether this user has a key, the account it belongs to and when they last signed
    in. The key is never returned."""
    tok = token(env)
    if not tok:
        return {"signed_in": False}
    source = "environment" if ((env or os.environ).get("HF_TOKEN") or (env or os.environ).get("HUGGING_FACE_HUB_TOKEN")) else "saved"
    rec = _login_record(env)
    if not rec.get("user"):                          # a key saved elsewhere (huggingface-cli login, an older sign-in): look the name up once
        name = _lookup_name(tok, whoami)
        if name:
            rec = dict(rec, user=name)
            try:
                _write_private(login_file(env), json.dumps({"time": rec.get("time"), "user": name}))
            except OSError:
                pass
    return {"signed_in": True, "source": source, "user": rec.get("user", ""), "last_login": rec.get("time")}


def _lookup_name(tok: str, whoami: Optional[Callable[[str], dict]] = None, timeout: float = 5.0) -> str:
    """The Hugging Face account name of a key, or "" when it cannot be had within ``timeout`` (a node without internet)."""
    out: list = []

    def ask():
        try:
            who = (whoami or _whoami)(tok)
            out.append(str(who.get("name") or who.get("fullname") or ""))
        except Exception:
            pass
    t = threading.Thread(target=ask, daemon=True)
    t.start()
    t.join(timeout)
    return out[0] if out else ""


def _offline(e: Exception) -> bool:
    name, text = type(e).__name__, _clean(str(e)).lower()
    return any(w in name for w in ("Connection", "Timeout", "Offline", "SSL")) or any(w in text for w in ("connection", "timed out", "resolve", "network", "offline", "unreachable"))


def sign_in(key, env: Optional[dict] = None, whoami: Optional[Callable[[str], dict]] = None) -> dict:
    """Keep the key for this user (a private file) and note the time. A key Hugging Face refuses is not kept; when this node has no
    internet the key cannot be checked here and is kept anyway (downloads run on a login node that has internet)."""
    if not isinstance(key, str) or not TOKEN.match(key.strip()):
        raise DownloadError("that does not look like a Hugging Face key: it starts with hf_ and has no spaces (create one at huggingface.co/settings/tokens)")
    key = key.strip()
    user = ""
    try:
        who = (whoami or _whoami)(key)
        user = str(who.get("name") or who.get("fullname") or "")
    except Exception as e:
        if not _offline(e):
            raise DownloadError(_failure(e, signing_in=True))
    _write_private(token_file(env), key)
    now = float(f"{time.time():.0f}")
    _write_private(login_file(env), json.dumps({"time": now, "user": user}))
    return {"signed_in": True, "source": "saved", "user": user, "last_login": now}


def sign_out(env: Optional[dict] = None) -> dict:
    removed = False
    for f in (token_file(env), login_file(env), Path.home() / ".cache" / "huggingface" / "token"):
        try:
            f.unlink()
            removed = True
        except OSError:
            pass
    still = bool((env or os.environ).get("HF_TOKEN") or (env or os.environ).get("HUGGING_FACE_HUB_TOKEN"))
    return {"signed_in": False, "removed": removed, "note": "A key set in the environment (HF_TOKEN) is still used." if still else ""}


def _failure(e: Exception, signing_in: bool = False) -> str:
    name = type(e).__name__
    text = _clean(str(e))
    if name in ("GatedRepoError",):
        return "this repository needs access: open it on huggingface.co, accept its licence, and sign in with your key"
    if name == "RevisionNotFoundError":
        return "this repository has no branch, tag or commit with that name: leave Revision empty for the latest version"
    if name in ("RepositoryNotFoundError", "EntryNotFoundError"):
        return "Hugging Face has no such repository (a private one needs you to sign in first)"
    if name in ("HTTPError", "HfHubHTTPError") and ("401" in text or "403" in text):
        return "Hugging Face did not accept this key" if signing_in else "Hugging Face refused access: sign in with a key that can read it"
    if "401" in text and signing_in:
        return "Hugging Face did not accept this key"
    if _offline(e):
        return "Hugging Face could not be reached just now (the network was slow or the connection dropped): try again in a moment"
    return text[:300] or name


# ---------------------------------------------------------------- checks
def check_repo(kind, repo, revision) -> tuple[str, str, str]:
    if kind not in KINDS:
        raise DownloadError("choose a model or a dataset")
    if not isinstance(repo, str) or not REPO.match(repo.strip()):
        raise DownloadError("a repository name looks like owner/name, for example Qwen/Qwen3-14B (letters, digits, . _ -)")
    rev = (revision or "main")
    if not isinstance(rev, str) or not REVISION.match(rev.strip()):
        raise DownloadError("a revision is a branch, tag or commit name (letters, digits, . _ - /)")
    return kind, repo.strip(), rev.strip()


def check_target(path) -> Path:
    """The folder to download into: a full path, not a system folder, that the user can write to (it is made when it does not exist)."""
    if not isinstance(path, str) or not path.strip():
        raise DownloadError("the folder to download into is missing")
    p = Path(path.strip()).expanduser()
    if not p.is_absolute():
        raise DownloadError("the folder must be a full path (starting with /)")
    p = Path(os.path.realpath(p))
    for bad in DENIED:
        if str(p) == bad or str(p).startswith(bad + os.sep):
            raise DownloadError(f"{bad} is a system folder; choose a folder of your own")
    if p.exists() and not p.is_dir():
        raise DownloadError(f"{p} is a file, not a folder")
    anc = p
    while not anc.exists():
        anc = anc.parent
    if not os.access(anc, os.W_OK | os.X_OK):
        raise DownloadError(f"you cannot write in {anc}")
    return p


# ---------------------------------------------------------------- which machine has internet
HF_URL = "https://huggingface.co"
_route_cache: dict[str, tuple[float, Optional[str]]] = {}


def internet_ok(timeout: float = 4.0, url: str = HF_URL) -> bool:
    """True when this machine can reach Hugging Face (any answer counts, even an error page)."""
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout)
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def download_hosts(env: Optional[dict] = None) -> list[str]:
    """Other machines to download on when this one has no internet: ``download_hosts`` in the cluster profile, or $BHASKERA_DOWNLOAD_HOSTS."""
    env = os.environ if env is None else env
    raw = [h for h in re.split(r"[,\s]+", env.get("BHASKERA_DOWNLOAD_HOSTS", "")) if h]
    if not raw:
        try:
            from .launcher import cluster_profile
            raw = list(cluster_profile.current().download_hosts or [])
        except Exception:
            raw = []
    return [h for h in raw if re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$", h)]


def _ssh(host: str, tty: bool = False) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=accept-new", *(["-tt"] if tty else []), host]


def _remote(host: str, args: list[str], env: Optional[dict] = None, tty: bool = False, python: Optional[str] = None) -> list[str]:
    """The command that runs ``python -m bhaskera.downloads <args>`` on another machine (the Python and the folders are on the shared file system)."""
    import shlex
    env = os.environ if env is None else env
    pre = ["env", f"PYTHONPATH={env['PYTHONPATH']}"] if env.get("PYTHONPATH") else []
    return _ssh(host, tty) + [shlex.join(pre + [python or sys.executable, "-m", "bhaskera.downloads", *args])]


def route(env: Optional[dict] = None, probe: Callable[[], bool] = internet_ok, run: Callable = subprocess.run, force: bool = False) -> Optional[str]:
    """None when this machine has internet, else the name of a machine from ``download_hosts`` that has it. Remembered for a minute.
    Raises DownloadError when neither this machine nor any listed one can reach Hugging Face."""
    import socket
    here = socket.gethostname()
    hit = _route_cache.get(here)
    if hit and not force and time.monotonic() - hit[0] < 60:
        if hit[1] == "":
            return None
        if hit[1]:
            return hit[1]
    if probe():
        _route_cache[here] = (time.monotonic(), "")
        return None
    hosts = [h for h in download_hosts(env) if h != here and not here.startswith(h + ".")]
    for h in hosts:
        try:
            done = run(_remote(h, ["online"], env), capture_output=True, text=True, timeout=45, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0:
            _route_cache[here] = (time.monotonic(), h)
            return h
    _route_cache.pop(here, None)                 # not remembered: the next try asks again (a slow network is often the cause)
    raise DownloadError(f"this page runs on {here}, which cannot reach the internet (compute nodes and some login nodes cannot). "
                        + ("None of the other nodes listed in the cluster profile (download_hosts: " + ", ".join(hosts) + ") could be reached with internet either. This is often a slow or busy network for a moment: try again."
                           if hosts else "Name a login node that has internet in the cluster profile (download_hosts), or start the page on one that has.")
                        + " You can also download on a machine with internet and copy the files in.")


def preview(kind, repo, revision, env: Optional[dict] = None, info_fn: Optional[Callable] = None, local_only: bool = False) -> dict:
    """What a download would fetch: size, files, licence, and whether it needs access. Reads Hugging Face only (no file is downloaded)."""
    kind, repo, rev = check_repo(kind, repo, revision)
    tok = token(env)
    if info_fn is None and not local_only:
        host = route(env)
        if host:                                               # this machine has no internet: ask one that has
            import json as _json
            try:
                kf = token_path(env) if tok else None               # ssh does not carry HF_TOKEN: the key file's path, never the key
                extra = ["--token-file", str(kf)] if kf else []
                done = subprocess.run(_remote(host, ["preview", "--kind", kind, "--repo", repo, "--revision", rev, *extra], env), capture_output=True, text=True,
                                      timeout=60, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError) as e:
                raise DownloadError(f"could not reach {host} to look the repository up: {e}")
            if done.returncode != 0:
                raise DownloadError((done.stderr or done.stdout).replace("error: ", "").strip()[-300:] or f"{host} could not look the repository up")
            out = _json.loads(done.stdout.strip().splitlines()[-1])
            out["via"] = host
            return out
    for attempt in (1, 2, 3):                                  # a dropped connection is often gone a moment later
        try:
            if info_fn is not None:
                info = info_fn(kind, repo, rev, tok)
            else:
                from huggingface_hub import HfApi
                api = HfApi(token=tok)
                info = (api.model_info if kind == "model" else api.dataset_info)(repo, revision=rev, files_metadata=True)
            break
        except Exception as e:
            if attempt < 3 and _offline(e) and info_fn is None:
                time.sleep(2 * attempt)
                continue
            raise DownloadError(_failure(e))
    files = sorted(((getattr(s, "rfilename", ""), int(getattr(s, "size", 0) or 0)) for s in (info.siblings or [])), key=lambda x: -x[1])
    if kind == "model" and _gguf_only([n for n, _ in files]):
        plain = re.sub(r"(?i)[-_.]?gguf$", "", repo)
        raise DownloadError(f"{repo} holds only GGUF files, which are for llama.cpp and Ollama; ExaAI trains and serves Hugging Face model "
                            f"folders (safetensors). Use the original repository instead" + (f", for example {plain}" if plain != repo else ""))
    skip = skip_patterns(kind, [n for n, _ in files])
    skipped = sum(s for n, s in files if _skipped(n, skip))
    files = [(n, s) for n, s in files if not _skipped(n, skip)]
    total = sum(s for _, s in files)
    card = getattr(info, "card_data", None)
    lic = ""
    try:
        lic = str((card.to_dict() if hasattr(card, "to_dict") else card or {}).get("license") or "")
    except Exception:
        pass
    gated = bool(getattr(info, "gated", False))
    return {"kind": kind, "repo": repo, "revision": rev, "bytes": total, "files": len(files), "largest": [{"name": n, "bytes": s} for n, s in files[:8]],
            "gated": gated, "private": bool(getattr(info, "private", False)), "license": lic,
            "access": _gate_access(kind, repo, tok, gated, info_fn is not None),     # also on the node that answers for a page without internet
            "page": f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}",
            "sha": str(getattr(info, "sha", "") or "")[:12], "large": total > LARGE_BYTES, "skipped_bytes": skipped}


# Other copies of the same weights, left out when a model has safetensors: nothing here reads them (Llama-3.3-70B: 131 GB instead of 263 GB)
_DUPLICATES = ("*.bin", "*.pt", "*.pth", "*.ckpt", "*.h5", "*.msgpack", "*.gguf", "*.onnx", "*.onnx_data", "original/*", "consolidated*")


def skip_patterns(kind: str, names: list[str]) -> list[str]:
    """The files a download leaves out (patterns of huggingface_hub's ignore_patterns)."""
    return list(_DUPLICATES) if kind == "model" and any(n.endswith(".safetensors") for n in names) else []


def _skipped(name: str, patterns: list[str]) -> bool:
    import fnmatch
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def _gguf_only(names: list[str]) -> bool:
    """A model repository with GGUF files and no Hugging Face weights."""
    weights = (".safetensors", ".bin", ".pt", ".pth")
    return any(n.lower().endswith(".gguf") for n in names) and not any(n.lower().endswith(weights) for n in names)


def _gate_access(kind: str, repo: str, tok: Optional[str], gated: bool, offline: bool) -> str:
    """For a gated repository: "granted" when this key may download it, "needed" when its terms must first be accepted on huggingface.co
    (Hugging Face offers no way to accept them for someone; it is done once, on the repository's page, by the account of the key),
    "sign-in" without a key; "" for a repository that is not gated, or when it cannot be checked here."""
    if not gated or offline:
        return ""
    if not tok:
        return "sign-in"
    try:
        from huggingface_hub import HfApi
        HfApi(token=tok).auth_check(repo, repo_type=kind)
        return "granted"
    except Exception as e:
        if type(e).__name__ == "GatedRepoError":
            return "needed"
        resp = getattr(e, "response", None)
        return "needed" if getattr(resp, "status_code", None) in (401, 403) else ""      # a network hiccup or rate limit: not a refusal


def _local_preview(kind, repo, rev) -> dict:
    return preview(kind, repo, rev, local_only=True)


# ---------------------------------------------------------------- remembered downloads
def records_file() -> Path:
    return paths.state_dir() / "downloads.json"


def records() -> list[dict]:
    try:
        data = json.loads(records_file().read_text())
        return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _remember(rec: dict) -> None:
    f = records_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    data = [r for r in records() if not (r.get("path") == rec["path"] and r.get("repo") == rec["repo"])] + [rec]
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, f)


def forget_record(path: str) -> None:
    """Drop the download records of a folder (after it was deleted)."""
    f = records_file()
    data = [r for r in records() if r.get("path") != path]
    if f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, f)


def downloaded_models() -> list[str]:
    """Folders of models downloaded from this page that still exist."""
    return [r["path"] for r in records() if r.get("kind") == "model" and (Path(r["path"]) / "config.json").is_file()]


# ---------------------------------------------------------------- the one running task
def _own_folder(dest: Path, repo: str) -> None:
    """A download goes into a folder of its own: an empty or new folder, or one an earlier download used (it resumes). Anything else,
    such as the run folder itself, would mix the files with others and make the progress wrong."""
    if not dest.is_dir():
        return
    entries = [e for e in os.listdir(dest) if e != ".cache"]
    resumed = (dest / ".cache" / "huggingface").is_dir()
    if (dest / "submit.sh").exists() or (entries and not resumed):
        raise DownloadError(f"{dest} already holds other files; choose an empty or new folder, for example {dest / repo.split('/')[-1]}")


def _tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, _, names in os.walk(root):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(dirpath, n))
            except OSError:
                pass
    return total


class Manager:
    """Background tasks: downloads and the fingerprinting of datasets. Several can run at the same time (a model and a dataset, or two
    models). ``tasks()`` lists them all, ``status()`` is the newest one. Two things are refused: the same folder twice, and more than
    MAX_RUNNING at once (the network and the disk would only be shared out more thinly)."""

    def __init__(self, env: Optional[dict] = None, popen: Callable = subprocess.Popen, python: Optional[str] = None):
        self._env = dict(os.environ if env is None else env)
        self._popen, self._python = popen, python or sys.executable
        self._lock = threading.Lock()
        self._tasks: dict[str, dict] = {}                # task id -> its state, oldest first
        self._procs: dict[str, object] = {}              # task id -> the process that downloads
        self._stops: dict[str, threading.Event] = {}     # task id -> set when the user cancels it
        self._count = 0

    @staticmethod
    def _live(task: dict) -> bool:
        return task["state"] in ("running", "hashing")

    def status(self) -> dict:
        """The newest task, or {"state": "idle"} when there has been none."""
        with self._lock:
            return dict(list(self._tasks.values())[-1]) if self._tasks else {"state": "idle"}

    def tasks(self) -> list[dict]:
        """Every task of this session, oldest first (finished ones stay so that the page can show how they ended)."""
        with self._lock:
            return [dict(t) for t in self._tasks.values()]

    def busy(self) -> bool:
        with self._lock:
            return any(self._live(t) for t in self._tasks.values())

    def _begin(self, task: dict) -> tuple[str, threading.Event]:
        """Register a new task. Returns its id and the event that is set when it is cancelled."""
        with self._lock:
            running = [t for t in self._tasks.values() if self._live(t)]
            if len(running) >= MAX_RUNNING:
                raise DownloadError(f"{MAX_RUNNING} downloads are running already; wait for one to finish or cancel one")
            for t in running:
                same = (task.get("target") and t.get("target") == task["target"]) or (task["kind"] == "hash" and t["kind"] == "hash" and t.get("name") == task.get("name"))
                if same:
                    raise DownloadError("this is already running; wait for it or cancel it")
            self._count += 1
            tid = f"{int(time.time() * 1000)}-{self._count}"
            stop = self._stops[tid] = threading.Event()
            self._tasks[tid] = {"id": tid, "started": time.time(), **task}
            for old in [k for k, t in self._tasks.items() if not self._live(t)][:-20]:       # keep the last 20 finished ones
                self._tasks.pop(old, None); self._procs.pop(old, None); self._stops.pop(old, None)
            return tid, stop

    def _set(self, tid: str, **kw) -> None:
        with self._lock:
            if tid in self._tasks:
                self._tasks[tid].update(kw)

    def _get(self, tid: str) -> dict:
        with self._lock:
            return dict(self._tasks.get(tid) or {"state": "idle"})

    # -- datasets: fingerprint in the background
    def hash_dataset(self, name, path, note: str = "", source: Optional[dict] = None, verify_only: bool = False, version=None,
                     parts: Optional[dict] = None) -> dict:
        dataversions._check_name(name)
        tid, stop = self._begin({"kind": "hash", "state": "hashing", "name": name, "total": 0, "done": 0, "message": "reading the files to fingerprint them"})

        def work():
            try:
                if verify_only:
                    r = dataversions.verify(name, version, progress=lambda n: self._set(tid, done=n), stop=stop)
                    self._set(tid, state="done", result=r, message=f"{name} v{r['version']}: " + {"ok": "the files are exactly as registered", "changed": "some files differ from the registered version",
                                                                            "missing": "the folder is gone"}.get(r["status"], r["status"]), finished=time.time())
                else:
                    root = dataversions._folder(path)
                    total = sum(f.stat().st_size for f in dataversions._files(root))
                    self._set(tid, total=total)
                    v = dataversions.add(name, str(root), note, source, progress=lambda n: self._set(tid, done=n), stop=stop, parts=parts)
                    self._set(tid, state="done", result={"name": name, "version": v["version"], "new": v["new"]}, finished=time.time(),
                              message=f"{name} v{v['version']} " + ("registered" if v["new"] else "was already registered (same content)"))
            except dataversions.DataError as e:
                self._set(tid, state="cancelled" if str(e) == "stopped" else "failed", message=str(e), finished=time.time())
            except Exception as e:
                self._set(tid, state="failed", message=_clean(str(e))[:400], finished=time.time())

        threading.Thread(target=work, daemon=True).start()
        return self._get(tid)

    # -- downloads
    def start_download(self, kind, repo, revision, target, confirm_large: bool = False, name: str = "",
                       info_fn: Optional[Callable] = None, label: str = "") -> dict:
        label = dataversions.check_label(label)
        info = preview(kind, repo, revision, self._env, info_fn)
        dest = check_target(target)
        _own_folder(dest, info["repo"])
        if info["large"] and not confirm_large:
            raise DownloadError(f"this is {info['bytes'] / 2**30:.0f} GB; confirm that you want a download this large on this machine")
        try:      # a download started before continues where it stopped, so only the rest needs room
            diskguard.require(dest, max(0, info["bytes"] - _tree_bytes(dest)), "this download", margin=1.05)
        except diskguard.DiskError as e:
            raise DownloadError(str(e))
        dest.mkdir(parents=True, exist_ok=True)
        tid, stop = self._begin({"kind": "download", "state": "running", "repo": info["repo"], "revision": info["revision"], "what": info["kind"], "target": str(dest),
                     "name": name, "label": label, "total": info["bytes"], "done": _tree_bytes(dest), "message": "starting"})
        env = dict(self._env)
        tok = token(self._env)
        if tok:
            env["HF_TOKEN"] = tok                                        # through the environment only, never a command line
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        args = ["run", "--kind", info["kind"], "--repo", info["repo"], "--revision", info["revision"], "--target", str(dest)]
        via = info.get("via")
        if via is None and info_fn is None:
            via = route(self._env)
        self._set(tid, via=via)
        keyfile = None
        if via and tok:
            # ssh does not carry HF_TOKEN to the other node, so it is told where the key file is (a path, never the key itself).
            # A key given only in the environment is written to a private file on the shared folder for this download.
            keyfile = token_path(self._env) if not (self._env.get("HF_TOKEN") or self._env.get("HUGGING_FACE_HUB_TOKEN")) else None
            if keyfile is None:
                keyfile = paths.state_dir() / f"hf-key-{tid}"
                keyfile.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w") as fh:
                    fh.write(tok)
                self._set(tid, keyfile_tmp=str(keyfile))
            args += ["--token-file", str(keyfile)]
        cmd = _remote(via, args, self._env, tty=True, python=self._python) if via else [self._python, "-m", "bhaskera.downloads", *args]
        try:
            proc = self._popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        except OSError as e:
            if self._get(tid).get("keyfile_tmp"):
                try:
                    os.unlink(self._get(tid)["keyfile_tmp"])
                except OSError:
                    pass
            self._set(tid, state="failed", message=f"could not start the download: {e}", finished=time.time())
            return self._get(tid)
        with self._lock:
            self._procs[tid] = proc
        threading.Thread(target=self._watch, args=(tid, proc, dest, info, name), kwargs={"stop": stop, "label": label}, daemon=True).start()
        return self._get(tid)

    def _watch(self, tid: str, proc, dest: Path, info: dict, name: str, stop: threading.Event, label: str = "") -> None:
        tail = collections.deque(maxlen=12)

        def read():
            for line in proc.stdout:
                tail.append(line.rstrip())

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        while proc.poll() is None:
            t0 = time.monotonic()
            self._set(tid, done=_tree_bytes(dest), message="downloading" + (f" on {self._get(tid).get('via')}" if self._get(tid).get("via") else ""))
            time.sleep(max(2.0, 4 * (time.monotonic() - t0)))          # a folder of very many files is counted less often
        reader.join(timeout=2)
        tmp = self._get(tid).get("keyfile_tmp")
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        if stop.is_set():
            self._set(tid, state="cancelled", message="cancelled; start the same download again to continue from where it stopped", finished=time.time(), done=_tree_bytes(dest))
            return
        if proc.returncode != 0:
            self._set(tid, state="failed", message=_clean(" ".join(list(tail)[-3:]))[:400] or f"the download stopped (exit code {proc.returncode})", finished=time.time())
            return
        rec = {"kind": info["kind"], "repo": info["repo"], "revision": info["revision"], "path": str(dest), "bytes": _tree_bytes(dest), "date": int(time.time())}
        try:
            if info["kind"] == "model" and not (dest / "config.json").is_file():
                self._set(tid, state="failed", message="the download finished but the folder has no config.json: it is not a Hugging Face model folder", finished=time.time())
                return
            _remember(rec)
            if info["kind"] == "dataset":
                ds = re.sub(r"[^A-Za-z0-9._-]+", "-", name or info["repo"].split("/")[-1]).strip("-.")[:64] or "dataset"
                self._set(tid, state="hashing", message="downloaded; fingerprinting the files", total=rec["bytes"], done=0)
                try:
                    parts = dataparts.find(dest)                       # train / validation / test files, by their names
                except dataparts.PartsError:
                    parts = None
                v = dataversions.add(ds, str(dest), f"Downloaded from Hugging Face: {info['repo']} ({info['revision']})",
                                     {"type": "huggingface", "repo": info["repo"], "revision": info["revision"], "sha": info.get("sha", "")},
                                     progress=lambda n: self._set(tid, done=n), stop=stop, label=label, parts=parts)
                self._set(tid, state="done", finished=time.time(), result={"path": str(dest), "dataset": ds, "version": v["version"]},
                          message=f"downloaded to {dest} and registered as {ds} v{v['version']}" + (f" ({label})" if label else "") + ("" if v.get("new", True) else ": the same files as before, so no new version"))
            else:
                self._set(tid, state="done", finished=time.time(), result={"path": str(dest)}, message=f"downloaded to {dest}")
        except Exception as e:
            self._set(tid, state="failed", message=_clean(str(e))[:400], finished=time.time())

    def clear(self, task_id: Optional[str] = None) -> list[dict]:
        """Forget the finished tasks (done, failed, cancelled), or only the one with this id; running ones stay. The downloaded
        files are not touched."""
        with self._lock:
            for k in [k for k, t in self._tasks.items() if not self._live(t) and (task_id is None or k == task_id)]:
                self._tasks.pop(k, None); self._procs.pop(k, None); self._stops.pop(k, None)
            return [dict(t) for t in self._tasks.values()]

    def cancel(self, task_id: Optional[str] = None) -> dict:
        """Cancel one task by its id, or every running task when no id is given. Returns the task (or the newest one)."""
        with self._lock:
            ids = [task_id] if task_id else [k for k, t in self._tasks.items() if self._live(t)]
            todo = [(k, self._stops.get(k), self._procs.get(k)) for k in ids if k in self._tasks and self._live(self._tasks[k])]
        for _, stop, proc in todo:
            if stop:
                stop.set()
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
        return self._get(task_id) if task_id else self.status()


# ---------------------------------------------------------------- the process that downloads
def _run(args) -> int:
    from huggingface_hub import snapshot_download
    tok = os.environ.get("HF_TOKEN") or None
    if not tok and getattr(args, "token_file", None):
        try:
            tok = Path(args.token_file).read_text().strip() or None
        except OSError:
            tok = None
    tok = tok or token()
    try:
        from huggingface_hub import list_repo_files
        skip = skip_patterns(args.kind, list_repo_files(args.repo, repo_type=args.kind, revision=args.revision, token=tok)) or None
    except Exception:
        skip = None                      # the list could not be read: everything, as before
    snapshot_download(repo_id=args.repo, repo_type=args.kind, revision=args.revision, local_dir=args.target, max_workers=int(MAX_WORKERS),
                      token=tok, ignore_patterns=skip)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bhaskera.downloads", description="Download a model or dataset from Hugging Face (also used by the dashboard).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="download into a folder")
    r.add_argument("--kind", choices=KINDS, required=True, help="model or dataset")
    r.add_argument("--repo", required=True, help="Hugging Face name, for example Qwen/Qwen3-14B")
    r.add_argument("--revision", default="main", help="branch, tag or commit (default main)")
    r.add_argument("--token-file", help="file holding the Hugging Face key (used when this runs on another node over ssh)")
    r.add_argument("--target", required=True, help="folder to download into")
    sub.add_parser("online", help="exit 0 when this machine can reach Hugging Face")
    pv = sub.add_parser("preview", help="print what a download would fetch, as JSON")
    pv.add_argument("--kind", choices=KINDS, required=True, help="model or dataset")
    pv.add_argument("--repo", required=True, help="Hugging Face name, for example Qwen/Qwen3-14B")
    pv.add_argument("--revision", default="main", help="branch, tag or commit (default main)")
    pv.add_argument("--token-file", help="file holding the Hugging Face key (used when this runs on another node over ssh)")
    g = sub.add_parser("get", help="download into a folder, on a machine that has internet (this one, else one from download_hosts)")
    g.add_argument("--kind", choices=KINDS, required=True, help="model or dataset")
    g.add_argument("--repo", required=True, help="Hugging Face name, for example Qwen/Qwen3-14B")
    g.add_argument("--revision", default="main", help="branch, tag or commit (default main)")
    g.add_argument("--target", required=True, help="folder to download into")
    args = ap.parse_args(argv)
    if getattr(args, "token_file", None) and not os.environ.get("HF_TOKEN"):
        try:
            key = Path(args.token_file).read_text().strip()
            if key:
                os.environ["HF_TOKEN"] = key                        # read from the file the page named; never on a command line
        except OSError:
            pass
    if args.cmd == "online":
        return 0 if internet_ok() else 1
    try:
        if args.cmd == "preview":
            import json as _json
            kind, repo, rev = check_repo(args.kind, args.repo, args.revision)
            print(_json.dumps(_local_preview(kind, repo, rev)))
            return 0
        check_repo(args.kind, args.repo, args.revision)
        check_target(args.target)
        if args.cmd == "get":
            host = route()
            if host:
                print(f"this machine has no internet; downloading on {host} ...", flush=True)
                return subprocess.run(_remote(host, ["run", "--kind", args.kind, "--repo", args.repo, "--revision", args.revision, "--target", args.target],
                                              tty=False)).returncode
        return _run(args)
    except DownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"error: {_failure(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
