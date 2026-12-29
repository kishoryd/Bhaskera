"""Where ExaAI keeps what a user creates: in the folder the user set up (the *run folder*, the one that holds ``submit.sh``).

The run folder is ``$BHASKERA_WORKDIR`` (``submit.sh`` exports it for every job; ``bhaskera-dashboard --workdir`` sets it), else the current folder
when it has a ``submit.sh``, else the run folder used last (``~/.bhaskera/workdirs``), else the default folder. Inside it:

    recipes/  checkpoints/  cache/  logs/  tasks/     made by the commands and the dashboard
    mlflow-runs/                                      the MLflow store: runs, adapters, evaluation samples and the model registry
    .bhaskera/                                        small settings (saved MLflow port, faulty nodes, an optional cluster profile) and training logs
    .cache/huggingface/                               benchmark data for offline evaluation

A user who already has the same thing in their home folder (``~/mlflow-runs``, ``~/.bhaskera``, ``~/.cache/huggingface``) keeps using it until a copy or a link
exists in the run folder, so that nobody's runs disappear. Without a run folder (a command run from somewhere else) the home folder is used, as before.
``$MLFLOW_TRACKING_URI`` always wins for the MLflow store.
"""
from __future__ import annotations

import os
import json
import shutil
from pathlib import Path
from typing import Optional


DEFAULT_NAME = "bhaskera-runs"


def _profile_runs_folder(env: dict) -> Optional[Path]:
    """The cluster profile's ``runs_folder`` (for example ``/scratch/{home_tail}/bhaskera-runs``), when its parent folder exists and is writable.

    ``{user}`` is the login name and ``{home_tail}`` the home folder without its first part (``/home/grp/me`` gives ``grp/me``). The profile is
    read straight from ``$BHASKERA_CLUSTER_PROFILE`` here: ``cluster_profile`` itself needs this module."""
    profile = env.get("BHASKERA_CLUSTER_PROFILE")
    if not profile or not Path(profile).is_file():
        return None
    try:
        import yaml
        raw = yaml.safe_load(Path(profile).read_text()) or {}
        template = str(raw.get("runs_folder") or "") if isinstance(raw, dict) else ""
        if not template:
            return None
        home = Path.home()
        folder = Path(os.path.expandvars(template.format(user=env.get("USER") or home.name, home_tail="/".join(home.parts[2:])))).expanduser()
    except Exception:          # an unreadable profile or a bad template only means: no suggestion from it
        return None
    if folder.exists() or (folder.parent.is_dir() and os.access(folder.parent, os.W_OK)):
        return folder
    return None


def default_folder(env: Optional[dict] = None) -> Path:
    """Where the run folder is made when the user names none: $BHASKERA_RUNS, else ~/bhaskera-runs when it already is a run folder (people
    who started before keep theirs), else the cluster profile's ``runs_folder`` (usually on the large shared disk), else ~/bhaskera-runs."""
    env = os.environ if env is None else env
    if env.get("BHASKERA_RUNS"):
        return Path(env["BHASKERA_RUNS"])
    home = Path.home() / DEFAULT_NAME
    if (home / "submit.sh").is_file():
        return home
    return _profile_runs_folder(env) or home


# Run folders the user worked in, newest first, so that the dashboard opens in the same folder as the commands (``submit.sh`` adds to it).
REMEMBER_MAX = 8


def _remembered_file(env: Optional[dict] = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("BHASKERA_WORKDIRS") or (Path.home() / ".bhaskera" / "workdirs"))


def remembered(env: Optional[dict] = None) -> list[Path]:
    """The remembered run folders that still hold ``submit.sh``, newest first."""
    try:
        lines = _remembered_file(env).read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        p = Path(line.strip())
        if line.strip() and p.is_absolute() and (p / "submit.sh").is_file() and p not in out:
            out.append(p)
    return out


def remember(folder: Path, env: Optional[dict] = None) -> None:
    """Put ``folder`` first in the remembered list. A folder the user cannot write to (the shared kit) is not a run folder and is skipped."""
    folder = Path(folder).resolve()
    if not (folder / "submit.sh").is_file() or not os.access(folder, os.W_OK):
        return
    f = _remembered_file(env)
    try:
        old = [l for l in f.read_text().splitlines() if l.strip() and Path(l.strip()) != folder] if f.exists() else []
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f".{f.name}.{os.getpid()}")
        tmp.write_text("\n".join([str(folder)] + old[:REMEMBER_MAX - 1]) + "\n")
        tmp.replace(f)
    except OSError:
        pass


def run_folder(env: Optional[dict] = None, cwd: Optional[Path] = None) -> Optional[Path]:
    """The folder that holds ``submit.sh``: $BHASKERA_WORKDIR, else the current folder, else the run folder used last (see ``remember``),
    else the default folder (when it exists, see ``ensure_default``); None when there is none."""
    env = os.environ if env is None else env
    given = env.get("BHASKERA_WORKDIR")
    if given and (Path(given) / "submit.sh").is_file():
        return Path(given).resolve()
    here = Path(cwd) if cwd else Path.cwd()
    if (here / "submit.sh").is_file():
        return here.resolve()
    last = remembered(env)
    if last:
        return last[0].resolve()
    mine = default_folder(env)
    if (mine / "submit.sh").is_file():
        return mine.resolve()
    return None


_REFRESHED: set = set()


def kit_folder(env: Optional[dict] = None) -> Optional[Path]:
    """The shared kit: ``$BHASKERA_KIT``, else ``$BHASKERA_DIR/slurm``; None when neither has submit.sh."""
    env = os.environ if env is None else env
    for c in (env.get("BHASKERA_KIT"), Path(env["BHASKERA_DIR"]) / "slurm" if env.get("BHASKERA_DIR") else None):
        if c and (Path(c) / "submit.sh").is_file():
            return Path(c)
    return None


def refresh_scripts(folder: Optional[Path], env: Optional[dict] = None, today: Optional[str] = None,
                    only: Optional[set] = None) -> list[str]:
    """Bring a run folder's job scripts (submit.sh, *.sbatch) up to the shared kit's: a run folder gets its own copy once, so without this
    an updated module would still submit with old scripts. A script that differs is kept as <name>.before-<date> first, so nothing the
    user changed is lost. Recipes, data, logs and everything else are never touched. Returns the names brought up to date."""
    if folder is None:
        return []
    folder = Path(folder)
    kit = kit_folder(env)
    if kit is None or not (folder / "submit.sh").is_file():
        return []
    try:
        if kit.resolve() == folder.resolve():
            return []
    except OSError:
        return []
    import shutil
    import time
    stamp = today or time.strftime("%Y%m%d")
    done = []
    for src in sorted([kit / "submit.sh"] + list(kit.glob("*.sbatch"))):
        if only is not None and src.name not in only:
            continue
        dst = folder / src.name
        try:
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            if dst.exists():
                keep, n = folder / f"{src.name}.before-{stamp}", 2
                while keep.exists():
                    keep, n = folder / f"{src.name}.before-{stamp}-{n}", n + 1
                dst.rename(keep)
            shutil.copy(src, dst)
            dst.chmod(dst.stat().st_mode | 0o200)
            done.append(src.name)
        except OSError:
            continue                                  # a folder we cannot write: leave it, the job runs with what it has
    return done


def ensure_default(env: Optional[dict] = None) -> Optional[Path]:
    """The default run folder, made from the shared kit (``$BHASKERA_KIT``, else ``$BHASKERA_DIR/slurm``) when it does not exist yet.

    A folder that already exists without ``submit.sh`` is left alone (None): nothing of the user's is overwritten."""
    env = os.environ if env is None else env
    mine = default_folder(env)
    if (mine / "submit.sh").is_file():
        return mine.resolve()
    if mine.exists() and any(mine.iterdir()):
        return None
    for c in (env.get("BHASKERA_KIT"), Path(env["BHASKERA_DIR"]) / "slurm" if env.get("BHASKERA_DIR") else None):
        if c and (Path(c) / "submit.sh").is_file():
            try:
                import shutil
                shutil.copytree(c, mine, dirs_exist_ok=True, copy_function=shutil.copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "logs"))
                for f in list(mine.rglob("*")) + [mine]:
                    f.chmod(f.stat().st_mode | 0o200)                 # the kit may be read-only; the copy is the user's
            except OSError:
                return None
            return mine.resolve()
    return None


def _pick(name: str, legacy: Path, env: Optional[dict], cwd: Optional[Path]) -> Path:
    """<run folder>/name when it exists, else the legacy home copy when it exists, else <run folder>/name (new), else the legacy place."""
    run = run_folder(env, cwd)
    if run and (run / name).exists():
        return run / name
    if legacy.exists():
        return legacy
    return run / name if run else legacy


_NOT_MERGED = {"ports.json", "mlflow-ui.json", "mlflow-ui.pid", "workdirs", "sockets", "mlflow-cache", "launched.json"}


def _merge_json(old, new):
    """New wins; what only the old copy has is added. Data versions of one name are joined (renumbered after the new ones)."""
    if isinstance(old, list) and isinstance(new, list):
        seen = {json.dumps(x, sort_keys=True) for x in new}
        paths_ = {x.get("path") for x in new if isinstance(x, dict) and x.get("path")}
        return new + [x for x in old if json.dumps(x, sort_keys=True) not in seen and not (isinstance(x, dict) and x.get("path") in paths_)]
    if isinstance(old, dict) and isinstance(new, dict):
        out = dict(new)
        for k, v in old.items():
            if k not in out:
                out[k] = v
            elif isinstance(v, dict) and isinstance(out[k], dict) and isinstance(v.get("versions"), list) and isinstance(out[k].get("versions"), list):
                have = {x.get("hash") for x in out[k]["versions"]} | {x.get("path") for x in out[k]["versions"]}
                top = max((x.get("version", 0) for x in out[k]["versions"]), default=0)
                extra = [dict(x) for x in sorted(v["versions"], key=lambda x: x.get("version", 0)) if x.get("hash") not in have and x.get("path") not in have]
                for i, x in enumerate(extra, 1):
                    x["version"] = top + i
                out[k] = {**out[k], "versions": out[k]["versions"] + extra}
        return out
    return new


def merge_old_state(env: Optional[dict] = None, cwd: Optional[Path] = None) -> list[str]:
    """Once per run folder: bring what was kept in ~/.bhaskera (older versions) into <run folder>/.bhaskera.

    When <run folder>/.bhaskera appears it is read instead of ~/.bhaskera, so registered data, downloaded models, model names and
    hidden jobs kept in the old folder would vanish from the page. Nothing in the old folder is changed or removed."""
    run = run_folder(env, cwd)
    legacy = Path.home() / ".bhaskera"
    if not run or not legacy.is_dir():
        return []
    new = run / ".bhaskera"
    if not new.is_dir() or new.resolve() == legacy.resolve() or (new / ".merged-home").exists():
        return []
    done = []
    for item in sorted(legacy.iterdir()):
        name, dst = item.name, new / item.name
        if name in _NOT_MERGED or name.startswith(".") or name.endswith((".log", ".pid", ".sock")) or item.is_socket():
            continue
        try:
            if item.is_file():
                if not dst.exists():
                    shutil.copy2(item, dst); done.append(name)
                elif name.endswith(".json"):
                    old, cur = json.loads(item.read_text()), json.loads(dst.read_text())
                    merged = _merge_json(old, cur)
                    if merged != cur:
                        tmp = dst.with_suffix(".json.tmp"); tmp.write_text(json.dumps(merged, indent=1)); os.replace(tmp, dst); done.append(name)
            elif item.is_dir():
                dst.mkdir(exist_ok=True)
                for c in item.iterdir():
                    if not (dst / c.name).exists():
                        (shutil.copytree if c.is_dir() else shutil.copy2)(c, dst / c.name); done.append(f"{name}/{c.name}")
        except (OSError, ValueError, shutil.Error):
            continue
    try:
        (new / ".merged-home").write_text("\n".join(done) + "\n")
    except OSError:
        pass
    return done


def state_dir(env: Optional[dict] = None, cwd: Optional[Path] = None) -> Path:
    """Small settings and training logs: <run folder>/.bhaskera."""
    folder = _pick(".bhaskera", Path.home() / ".bhaskera", env, cwd)
    if _needs_merge(folder):
        merge_old_state(env, cwd)     # it appeared while the page was running (a job started): keep registered data in view
    return folder


def _needs_merge(folder: Path) -> bool:
    """True for a run folder's .bhaskera that has not yet taken in what ~/.bhaskera holds."""
    legacy = Path.home() / ".bhaskera"
    if folder == legacy or not legacy.is_dir() or (folder / ".merged-home").exists():
        return False
    return folder.is_dir()


def mlflow_store(env: Optional[dict] = None, cwd: Optional[Path] = None) -> str:
    """The MLflow store as a folder: $MLFLOW_TRACKING_URI, else <run folder>/mlflow-runs."""
    env = os.environ if env is None else env
    given = (env.get("MLFLOW_TRACKING_URI") or "").strip()
    if given:
        return given[len("file://"):] if given.startswith("file://") else given
    return str(_pick("mlflow-runs", Path.home() / "mlflow-runs", env, cwd))


def mlflow_uri(env: Optional[dict] = None, cwd: Optional[Path] = None) -> str:
    store = mlflow_store(env, cwd)
    return store if "://" in store else f"file://{store}"


def hf_home(env: Optional[dict] = None, cwd: Optional[Path] = None) -> Optional[Path]:
    """Where benchmark data is kept when it should not be the default of Hugging Face: <run folder>/.cache/huggingface.
    None means leave Hugging Face's own default (an existing ~/.cache/huggingface, or no run folder)."""
    env = os.environ if env is None else env
    if env.get("HF_HOME") or env.get("HF_DATASETS_CACHE"):
        return None
    run = run_folder(env, cwd)
    mine = run / ".cache" / "huggingface" if run else None
    if mine and mine.exists():
        return mine
    if (Path.home() / ".cache" / "huggingface").exists() or mine is None:
        return None
    return mine


def apply_cache_env(env: Optional[dict] = None, cwd: Optional[Path] = None) -> None:
    """Point Hugging Face at the run folder's cache for this process, unless the user set it or already has one at home."""
    target = hf_home(env, cwd)
    if target is not None:
        os.environ.setdefault("HF_HOME", str(target))


def refresh_old_submit(folder: Optional[Path] = None, env: Optional[dict] = None) -> list[str]:
    """For a submit.sh copied before submit.sh refreshed itself: replace only submit.sh (the running one is renamed, not changed, so it
    finishes as it is, with its own job scripts). Its next run brings the rest up to date."""
    folder = Path(folder or Path.cwd())
    try:
        if "bhaskera.paths refresh" in (folder / "submit.sh").read_text(errors="replace"):
            return []
    except OSError:
        return []
    return refresh_scripts(folder, env, only={"submit.sh"})


def _main(argv: Optional[list] = None) -> int:
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] != "refresh":
        print("usage: python -m bhaskera.paths refresh [run folder]", file=sys.stderr)
        return 2
    folder = Path(a[1]) if len(a) > 1 else Path.cwd()
    done = refresh_scripts(folder)
    if done:
        print(f"Updated the job scripts in {folder} to this ExaAI version: {', '.join(done)} (old copies kept as <name>.before-<date>)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
