"""Fetch the Hugging Face models and datasets a recipe names, before a job is submitted.

Compute nodes have no internet, so a recipe has to point at folders on disk. This lets a recipe name them instead:

    model:
      name: Qwen/Qwen3-1.7B                  # a Hugging Face model: downloaded to <run folder>/models/Qwen__Qwen3-1.7B
    data:
      name: local
      train_path: hf://owner/dataset         # a Hugging Face dataset (add @revision to pin one): <run folder>/data/hf/owner__dataset
      format: chatml

or ``data: {name: owner/dataset}`` (the same as ``name: local`` with that ``train_path``). ``./submit.sh`` runs this first, on the login node. It writes a
*resolved copy* of the recipe (``.bhaskera/resolved/<recipe>.yaml``) with the real folders in it and the job uses that copy; your recipe is not changed.
A download that finished before is not repeated. The download runs on a machine that has internet (this one, else a node named in the cluster
profile, ``download_hosts``).

For a dataset that has a train and a validation (or dev) part, the files are sorted into ``_splits/train`` and ``_splits/val`` next to it (a test part goes to ``_splits/test`` and fills in ``test_path``), and ``val_path`` is
filled in when the recipe did not name one.

    python -m bhaskera.launcher.fetch recipes/my.yaml        # prints the path of the recipe to use
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import yaml

from .. import dataparts, diskguard, downloads

PLAN_ONLY = 10                      # exit code when only a plan was asked for (BHASKERA_NO_FETCH=1) and there is something to download
CARVE_MAX_BYTES = 4 << 30         # a dataset with only train and test gets 2% of train as validation, when train is at most this big
MARKER = ".bhaskera_fetched.json"


def looks_like_repo(value) -> bool:
    """owner/name, not a path that exists (a recipe's own folder wins) and not an absolute or relative path."""
    if not isinstance(value, str) or value.startswith(("/", ".", "~")) or value.count("/") != 1 or not downloads.REPO.match(value):
        return False
    return not Path(value).exists()


def parse_ref(value: str) -> tuple[str, str]:
    """'hf://owner/name@rev' or 'owner/name@rev' -> ('owner/name', 'rev'); the revision is 'main' when absent."""
    v = value[len("hf://"):] if value.startswith("hf://") else value
    repo, _, rev = v.partition("@")
    return repo, rev or "main"


def _root() -> Path:
    return Path(os.environ.get("BHASKERA_WORKDIR") or os.getcwd())


def _dest(kind: str, repo: str, rev: str) -> Path:
    leaf = repo.replace("/", "__") + ("" if rev == "main" else "@" + rev.replace("/", "_"))
    return _root() / ("models" if kind == "model" else Path("data") / "hf") / leaf


def _fetched(dest: Path, repo: str, rev: str) -> bool:
    try:
        m = json.loads((dest / MARKER).read_text())
    except (OSError, ValueError):
        return False
    return m.get("repo") == repo and m.get("revision") == rev


def fetch_repo(kind: str, repo: str, rev: str, say=print) -> Path:
    """Download ``repo`` into its folder under the run folder (once) and return the folder. Raises downloads.DownloadError."""
    dest = _dest(kind, repo, rev)
    if _fetched(dest, repo, rev):
        say(f"already downloaded: {repo} in {dest}")
        return dest
    info = downloads.preview(kind, repo, rev)
    say(f"downloading {kind} {repo} ({rev}): {info['bytes'] / 2**30:.1f} GB in {info['files']} files -> {dest}"
        + (f", on {info['via']} (this machine has no internet)" if info.get("via") else ""))
    if info.get("gated"):
        say("note: this repository asks you to accept its licence on huggingface.co and to sign in (the Downloads menu of the dashboard)")
    try:
        diskguard.require(dest, info["bytes"], "this download", margin=1.05)
    except diskguard.DiskError as e:
        raise downloads.DownloadError(str(e))
    dest.mkdir(parents=True, exist_ok=True)
    # the download's own messages go to stderr: stdout is reserved for the path of the recipe to use (./submit.sh reads it)
    done = subprocess.run([sys.executable, "-m", "bhaskera.downloads", "get", "--kind", kind, "--repo", repo, "--revision", rev, "--target", str(dest)],
                          stdout=sys.stderr)
    if done.returncode != 0:
        raise downloads.DownloadError(f"the download of {repo} did not finish (exit code {done.returncode}); run the same command again to continue")
    if kind == "model" and not (dest / "config.json").is_file():
        raise downloads.DownloadError(f"{repo} was downloaded but {dest} has no config.json: it is not a model folder")
    (dest / MARKER).write_text(json.dumps({"repo": repo, "revision": rev, "sha": info.get("sha", ""), "kind": kind}))
    return dest


def make_splits(dest: Path) -> tuple[Path, Optional[Path], Optional[Path]]:
    """Sort a downloaded dataset's files into <dest>/_splits/train, val and test (links, nothing is copied).
    Returns (train folder, validation folder or None, test folder or None). Without any train-named file, every file is training data.

    The test part stays a test part: training never reads it, so a later score on it is fair. A dataset with train and test but
    no validation (or dev) part gets 2% of its training rows as validation, written once into _splits."""
    try:
        train, val, test = dataparts.groups(dest)
    except dataparts.PartsError as e:
        raise downloads.DownloadError(str(e))
    out = dest / "_splits"
    for name, group in (("train", train), ("val", val), ("test", test)):
        folder = out / name
        if folder.exists():
            for old in folder.iterdir():
                old.unlink()
        if group:
            folder.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(group):
                (folder / f"{i:04d}_{f.name}").symlink_to(f.resolve())
    if not val and test and _carve_val(out, train):
        val = [out / "val"]
    return out / "train", (out / "val") if val else None, (out / "test") if test else None


def _carve_val(out: Path, train: list[Path]) -> bool:
    """2% of the training rows become the validation part (a dataset that ships only train and test). False when it cannot be done:
    the training files are too big to copy, or not rows the data tools can read."""
    if sum(f.stat().st_size for f in train) > CARVE_MAX_BYTES:
        return False
    from . import data_tools
    carved = out / "carved"
    carved.mkdir(parents=True, exist_ok=True)
    done = [carved / "train.jsonl", carved / "val.jsonl"]
    newest = max(f.resolve().stat().st_mtime for f in train)
    if all(f.is_file() and f.stat().st_size and f.stat().st_mtime >= newest for f in done):
        r = {"train": 1, "validation": 1}                      # carved before from these same files: reuse
    else:
        try:
            r = data_tools.split(str(out / "train"), str(carved / "train.jsonl"), str(carved / "val.jsonl"), 0.02, seed=0)
        except (OSError, ValueError):
            r = {"train": 0, "validation": 0}
    if not r["train"] or not r["validation"]:
        for f in carved.iterdir():
            f.unlink()
        carved.rmdir()
        return False
    for name, file in (("train", "train.jsonl"), ("val", "val.jsonl")):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
        (folder / f"0000_{file}").symlink_to((carved / file).resolve())
    return True


_DATASET_PATH_KEYS = ("train_path", "val_path", "path")


def _is_hf_path(value) -> bool:
    return isinstance(value, str) and value.startswith("hf://")


def _dataset_is_named_repo(data: dict) -> bool:
    """True when data.name is "owner/repo" and no path is given, so the repo is the training data."""
    named = str(data.get("name", "")).count("/") == 1 and looks_like_repo(data.get("name"))
    return named and not any(data.get(k) for k in ("train_path", "path"))


def _downloads_wanted(model: dict, data: dict) -> tuple[list, Optional[str]]:
    """The (what, repo, revision) downloads a recipe asks for, and which key holds the training data."""
    jobs: list[tuple[str, str, str]] = []
    if looks_like_repo(model.get("name")):
        jobs.append(("model", *parse_ref(model["name"])))
    train_key = "name" if _dataset_is_named_repo(data) else None
    for key in _DATASET_PATH_KEYS:
        if _is_hf_path(data.get(key)):
            train_key = train_key or key
            jobs.append(("dataset", *parse_ref(data[key])))
    if train_key == "name":
        jobs.append(("dataset", *parse_ref(data["name"])))
    return jobs, train_key


def _say_what_would_download(jobs: list, say) -> bool:
    """Dry run: print one line per download. Returns True when something is still to be downloaded."""
    pending = [j for j in dict.fromkeys(jobs) if not _fetched(_dest(*j[:1], j[1], j[2]), j[1], j[2])]
    for kind, repo, rev in dict.fromkeys(jobs):
        say(f"would download {kind} {repo} ({rev})" if (kind, repo, rev) in pending else f"already downloaded: {repo}")
    return bool(pending)


def _replace_model_name(model: dict, fetch, say, changes: list) -> None:
    if not looks_like_repo(model.get("name")):
        return
    repo, rev = parse_ref(model["name"])
    model["name"] = str(fetch("model", repo, rev, say))
    changes.append(f"model.name -> {model['name']}")


def _replace_dataset_paths(data: dict, fetch, say, changes: list) -> None:
    """Swap each hf:// path for the downloaded folder; found validation and test folders fill in val_path and test_path."""
    explicit_val = bool(data.get("val_path"))
    for key in _DATASET_PATH_KEYS:
        if not _is_hf_path(data.get(key)):
            continue
        repo, rev = parse_ref(data[key])
        train, val, test = make_splits(Path(fetch("dataset", repo, rev, say)))
        if key == "val_path":
            data[key] = str(val or test or train)
        else:
            data[key] = str(train)
            if key == "train_path":
                _fill_held_out(data, val if not explicit_val else None, test, changes)
        changes.append(f"data.{key} -> {data[key]}")


def _fill_held_out(data: dict, val, test, changes: list) -> None:
    if val and not data.get("val_path"):
        data["val_path"] = str(val)
        changes.append(f"data.val_path -> {val}")
    if test and not data.get("test_path"):
        data["test_path"] = str(test)
        changes.append(f"data.test_path -> {test} (held out: training does not read it)")


def _replace_dataset_name(data: dict, fetch, say, changes: list) -> None:
    """data.name was an "owner/repo": download it and turn the recipe into a local dataset."""
    repo, rev = parse_ref(data["name"])
    train, val, test = make_splits(Path(fetch("dataset", repo, rev, say)))
    data["name"], data["train_path"] = "local", str(train)
    changes.append(f"data.name {repo} -> local, data.train_path -> {train}")
    _fill_held_out(data, val, test, changes)


def _write_resolved_recipe(config: str, raw: dict) -> Path:
    out = _root() / ".bhaskera" / "resolved" / Path(config).name
    out.parent.mkdir(parents=True, exist_ok=True)
    header = "# A copy of " + str(Path(config).resolve()) + " with the Hugging Face names replaced by the folders they were downloaded to.\n"
    out.write_text(header + yaml.safe_dump(raw, sort_keys=False))
    return out


def resolve(config: str, say=print, fetch=fetch_repo, plan_only: bool = False) -> tuple[str, list[str]]:
    """(path of the recipe to use, what was resolved). The path is the recipe itself when it names nothing to download."""
    raw = yaml.safe_load(Path(config).read_text()) or {}
    model, data = raw.get("model") or {}, raw.get("data") or {}
    jobs, train_key = _downloads_wanted(model, data)
    if not jobs:
        return config, []
    if plan_only and _say_what_would_download(jobs, say):
        return config, ["plan"]  # something is still to be downloaded: only say so
    # Otherwise everything is on disk already, so resolve for real (no network is used) and the dry run can check the rest.
    changes: list[str] = []
    _replace_model_name(model, fetch, say, changes)
    _replace_dataset_paths(data, fetch, say, changes)
    if train_key == "name":
        _replace_dataset_name(data, fetch, say, changes)
    raw["model"], raw["data"] = model, data
    out = _write_resolved_recipe(config, raw)
    say("resolved: " + "; ".join(changes))
    return str(out), changes


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m bhaskera.launcher.fetch <recipe.yaml>   (prints the path of the recipe to use)", file=sys.stderr)
        return 2
    plan = os.environ.get("BHASKERA_NO_FETCH") == "1"
    try:
        path, changes = resolve(args[0], say=lambda m: print(m, file=sys.stderr), plan_only=plan)
    except downloads.DownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (OSError, yaml.YAMLError) as e:
        print(f"error: could not read {args[0]}: {e}", file=sys.stderr)
        return 1
    print(path)
    return PLAN_ONLY if changes == ["plan"] else 0          # only "there is something to download" ends a dry run early


if __name__ == "__main__":
    raise SystemExit(main())
