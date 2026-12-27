"""
MLflow's pages, faster on a large file store.

MLflow's file store builds every run of an experiment from its files on each run-list request: it opens every metric file and
reads all its lines to find the latest value. With a few hundred runs on a shared file system that is minutes per request, and
while those requests fill the server, the run pages wait too.

This module keeps each run once it has been read:

* A run that has ended is kept until one of its files changes. A cheap check (``meta.yaml`` and the three folders) is made on
  every request; a full check of every file runs in the background every few minutes, for changes written from outside.
* A running run is read again on every request, but each metric file only from where the last read stopped.
* A change made through this server (a tag, a note, a new name, a deletion) drops the run from the cache at once.
* Ended runs are saved to a small file, so a restarted page does not start cold.

Nothing in the store is written. The dashboard starts ``mlflow ui --app-name bhaskera-cache``, which finds this module through the
entry point in ``mlflow_app/``; set ``BHASKERA_MLFLOW_CACHE=0`` to run plain MLflow.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("bhaskera.mlflow_cache")

APP_NAME = "bhaskera-cache"
APP_DIR = Path(__file__).resolve().parent / "mlflow_app"      # holds the dist-info that names this app to MLflow
ENDED = ("FINISHED", "FAILED", "KILLED")
CHECK_EVERY_S = float(os.environ.get("BHASKERA_MLFLOW_CACHE_CHECK_S", "300"))
_FOLDERS = ("metrics", "params", "tags")
_WRITES = ("log_metric", "log_param", "log_batch", "set_tag", "delete_tag", "log_inputs", "log_outputs",
           "update_run_info", "delete_run", "restore_run", "_hard_delete_run")


def enabled(env: Optional[dict] = None) -> bool:
    return (env if env is not None else os.environ).get("BHASKERA_MLFLOW_CACHE", "1") != "0"


def cache_file(store: Path, state_dir: Optional[Path] = None) -> Path:
    if state_dir is None:
        from bhaskera import paths
        state_dir = paths.state_dir()
    key = hashlib.sha1(str(Path(store).resolve()).encode()).hexdigest()[:16]
    return Path(state_dir) / "mlflow-cache" / f"{key}.json"


def quick_sig(run_dir: str) -> tuple:
    """Changes when the run's status, name or lifecycle change, or a file is added to one of its folders."""
    out = []
    for name in ("meta.yaml",) + _FOLDERS:
        try:
            out.append(os.stat(os.path.join(run_dir, name)).st_mtime_ns)
        except OSError:
            out.append(0)
    return tuple(out)


def full_sig(run_dir: str) -> str:
    """Changes when any metric, param or tag file is added, removed, grown or rewritten."""
    h = hashlib.sha1()
    for folder in _FOLDERS:
        top = os.path.join(run_dir, folder)
        for root, dirs, files in os.walk(top):
            dirs.sort()
            for name in sorted(files):
                try:
                    st = os.stat(os.path.join(root, name))
                except OSError:
                    continue
                h.update(f"{os.path.relpath(os.path.join(root, name), run_dir)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


class RunCache:
    """Wraps FileStore._get_run_from_info, the one call every run list and run page goes through."""

    def __init__(self, store_cls, disk: Optional[Path] = None):
        from mlflow.entities import Run, RunData
        from mlflow.store.tracking import file_store as fs
        self._cls, self._orig = store_cls, store_cls._get_run_from_info
        self._Run, self._RunData, self._name_from_tags = Run, RunData, fs._get_run_name_from_tags
        self._lock = threading.Lock()
        self._ended: dict[str, tuple] = {}            # run id -> (run dir, quick sig, full sig, Run)
        self._live: dict[str, dict] = {}              # run id -> {metric: (size, mtime_ns, offset, latest Metric)}
        self._busy: dict[str, threading.Event] = {}   # run id -> set when the thread reading it is done
        self._disk = Path(disk) if disk else None
        self._dirty = False
        self.hits = self.misses = 0

    def install(self) -> "RunCache":
        cache = self

        def get_run_from_info(store, run_info):
            return cache.get(store, run_info)
        self._cls._get_run_from_info = get_run_from_info
        for name in _WRITES:
            orig = getattr(self._cls, name, None)
            if orig is not None:
                setattr(self._cls, name, self._dropping(orig))
        return self

    def _dropping(self, orig):
        cache = self

        def write(store, run_id, *a, **k):
            try:
                return orig(store, run_id, *a, **k)
            finally:
                cache.drop(run_id)
        write.__name__, write.__doc__ = orig.__name__, orig.__doc__
        return write

    def drop(self, run_id) -> None:
        with self._lock:
            if self._ended.pop(str(run_id), None) is not None:
                self._dirty = True
            self._live.pop(str(run_id), None)

    def get(self, store, run_info):
        run_id = run_info.run_id
        run_dir = store._get_run_dir(run_info.experiment_id, run_id)
        if run_info.status not in ENDED:
            with self._lock:
                self._ended.pop(run_id, None)
            return self._live_run(store, run_info)
        while True:
            sig = quick_sig(run_dir)
            with self._lock:
                hit = self._ended.get(run_id)
                if hit and hit[1] == sig:
                    self.hits += 1
                    return hit[3]
                waiting = self._busy.get(run_id)
                if waiting is None:
                    self._busy[run_id] = threading.Event()
                    break
            waiting.wait(600)                          # another thread is reading this run: use its result
        try:
            self.misses += 1
            full = full_sig(run_dir)
            run = self._orig(store, run_info)
            with self._lock:
                self._ended[run_id] = (run_dir, sig, full, run)
                self._live.pop(run_id, None)
                self._dirty = True
            return run
        finally:
            with self._lock:
                self._busy.pop(run_id).set()

    def _live_run(self, store, run_info):
        """A running run, with each metric file read only past the point the last request reached."""
        parent, files = store._get_run_files(run_info, "metric")
        with self._lock:
            state = dict(self._live.get(run_info.run_id, {}))
        metrics = []
        for name in files:
            latest = self._latest(store, run_info, parent, name, state)
            if latest is not None:
                metrics.append(latest)
        with self._lock:
            self._live[run_info.run_id] = state
        tags = store._get_all_tags(run_info)
        if not run_info.run_name:
            run_name = self._name_from_tags(tags)
            if run_name:
                run_info._set_run_name(run_name)
        return self._Run(run_info, self._RunData(metrics, store._get_all_params(run_info), tags),
                         store._get_all_inputs(run_info), store._get_all_outputs(run_info))

    @staticmethod
    def _latest(store, run_info, parent, name, state):
        path = os.path.join(parent, name)
        try:
            st = os.stat(path)
        except OSError:
            return None
        old = state.get(name)
        if old and old[0] == st.st_size and old[1] == st.st_mtime_ns:
            return old[3]
        grew = old is not None and st.st_size > old[0]
        start, best = (old[2], old[3]) if grew else (0, None)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
        end = data.rfind(b"\n") + 1                    # a line still being written is read next time
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            m = store._get_metric_from_line(run_info.run_id, name, line, run_info.experiment_id)
            if best is None or (m.step, m.timestamp, m.value) > (best.step, best.timestamp, best.value):
                best = m
        if best is not None:
            state[name] = (st.st_size, st.st_mtime_ns, start + end, best)
        return best

    def check(self, pause_s: float = 0.0) -> int:
        """Drop every ended run whose files changed since it was read. Returns how many were dropped."""
        with self._lock:
            items = [(k, v[0], v[2]) for k, v in self._ended.items()]
        dropped = 0
        for run_id, run_dir, full in items:
            if not os.path.isdir(run_dir) or full_sig(run_dir) != full:
                self.drop(run_id)
                dropped += 1
            if pause_s:
                time.sleep(pause_s)                    # keep the load on the file system low
        return dropped

    def warm(self, store) -> int:
        """Read every active run once, newest first, so the first run list is fast."""
        from mlflow.entities import ViewType
        infos = []
        for exp in store.search_experiments(view_type=ViewType.ACTIVE_ONLY, max_results=50000):
            infos.extend(store._list_run_infos(exp.experiment_id, ViewType.ACTIVE_ONLY))
        infos.sort(key=lambda r: r.start_time or 0, reverse=True)
        for info in infos:
            try:
                store._get_run_from_info(info)
            except Exception as e:  # a broken run must not stop the rest
                logger.debug("mlflow cache: could not read run %s: %s", info.run_id, e)
        return len(infos)

    def save(self) -> None:
        if not self._disk:
            return
        with self._lock:
            if not self._dirty:
                return
            rows = {k: [v[0], list(v[1]), v[2], base64.b64encode(v[3].to_proto().SerializeToString()).decode()]
                    for k, v in self._ended.items()}
            self._dirty = False
        self._disk.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._disk.with_suffix(f".{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"version": 1, "runs": rows}, f)
        os.replace(tmp, self._disk)

    def load(self) -> int:
        """Read the saved runs. Each is still checked against its files before it is used."""
        if not self._disk or not self._disk.is_file():
            return 0
        from mlflow.entities import Run
        from mlflow.protos.service_pb2 import Run as RunProto
        try:
            data = json.loads(self._disk.read_text())
            if data.get("version") != 1:
                return 0
            rows = {}
            for run_id, (run_dir, quick, full, blob) in data["runs"].items():
                rows[run_id] = (run_dir, tuple(quick), full, Run.from_proto(RunProto.FromString(base64.b64decode(blob))))
        except Exception as e:  # an old or broken file: start empty
            logger.info("mlflow cache: ignoring %s (%s)", self._disk, e)
            return 0
        with self._lock:
            self._ended.update(rows)
        return len(rows)


def _background(cache: RunCache, store_path: str) -> None:
    from mlflow.store.tracking.file_store import FileStore
    try:
        store = FileStore(store_path)
        t = time.time()
        loaded = cache.load()
        dropped = cache.check()
        count = cache.warm(store)
        cache.save()
        logger.warning("mlflow cache: %d runs ready in %.0f s (%d from the saved file, %d of them changed)",
                       count, time.time() - t, loaded, dropped)
    except Exception as e:
        logger.warning("mlflow cache: warm-up stopped (%s); runs are read as they are asked for", e)
    while True:
        time.sleep(CHECK_EVERY_S)
        try:
            cache.check(pause_s=0.005)
            cache.save()
        except Exception as e:
            logger.debug("mlflow cache: check failed: %s", e)


_WARMING: Optional[threading.Thread] = None


def warm_in_background(cache: Optional[RunCache] = None) -> bool:
    """Warm the cache in a thread of this process, once. Only the server process does this: mlflow_exec.py calls it when the
    `mlflow ui` command goes on to serve in the same process."""
    global _WARMING
    if cache is None:
        cache = globals().get("CACHE")
    store = os.environ.get("BHASKERA_MLFLOW_STORE")
    if cache is None or not store or _WARMING is not None:
        return False
    _WARMING = threading.Thread(target=_background, args=(cache, store), name="mlflow-cache", daemon=True)
    _WARMING.start()
    return True


def _start() -> RunCache:
    from mlflow.store.tracking.file_store import FileStore
    disk = os.environ.get("BHASKERA_MLFLOW_CACHE_FILE")
    cache = RunCache(FileStore, Path(disk) if disk else None).install()
    # Only the server process warms the cache. The `mlflow ui` command imports this module too, to look at `app`; if it then
    # serves in the same process (mlflow_exec.py), it starts the warm-up itself.
    if "uvicorn" in (sys.argv[0] if sys.argv else ""):
        warm_in_background(cache)
    return cache


if __name__ != "__main__" and os.environ.get("BHASKERA_MLFLOW_CACHE_APP") == "1":
    CACHE = _start()
    from mlflow.server.fastapi_app import app  # noqa: E402,F401  (the app MLflow serves, with the cache in place)
