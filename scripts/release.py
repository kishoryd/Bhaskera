"""Releases of ExaAI: dated builds of one version, made only from commits that passed every check on GitHub.

    python scripts/release.py check              # is this commit ready to release? (exit 1 when something blocks it)
    python scripts/release.py prepare            # CHANGELOG: give the entries under "Next" today's date
    python scripts/release.py tested <commit> --repo <owner/name>     # did this commit pass the checks on GitHub? (exit 1 when not)
    python scripts/release.py notes <tag>        # the CHANGELOG entries of a release
    python scripts/release.py bundle             # dist/exaai-<version>-<commit>.tar.gz plus its .sha256 (git archive of HEAD)

A release is the tag ``v<version>``: v1.0.0 (27 December 2026), then v1.0.1. Before v1.0.0, releases were dated builds,
``v<version>-<date>`` such as v1.0.0-2026-12-21. CONTRIBUTING.md
has the steps. This script never moves a tag and never pushes: it prints the commands, and a person runs them.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional

LOCAL_ONLY = ("CLAUDE.md", ".env", "id_rsa", "id_ed25519", "credentials.json")
LICENCE_NAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")
CHECKS = ("lint", "launcher", "everything", "coverage")      # the jobs of .github/workflows/tests.yml
DATE = r"\d{4}-\d{2}-\d{2}(?:\.\d+)?"


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def project_version(root: Path) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(), re.M)
    if not m:
        raise SystemExit("no version in pyproject.toml")
    return m.group(1)


def changelog_entries(text: str, version: str) -> dict[str, str]:
    """{'Next': body, '2026-12-21': body, ...} of one version, in the order of the file."""
    out: dict[str, str] = {}
    inside, name = False, None
    for line in text.splitlines():
        if line.startswith("## "):
            inside, name = line.startswith(f"## [{version}]"), None
        elif inside and re.fullmatch(rf"### (Next|{DATE})", line.strip()):
            name = line.strip()[4:]
            out[name] = ""
        elif name is not None:
            out[name] += line + "\n"
    return {k: v.strip() for k, v in out.items()}


def release_tags(root: Path, version: str) -> list[str]:
    """The release tags of a version, oldest first."""
    tags = [x for x in _git(root, "tag", "-l", f"v{version}-*").splitlines() if re.fullmatch(rf"v{re.escape(version)}-{DATE}", x)]
    return sorted(tags, key=lambda x: [int(n) for n in re.findall(r"\d+", x)])


def module_files(root: Path) -> list[Path]:
    return sorted((root / "slurm" / "modulefiles" / "bhaskera").glob("*.lua"))


def check(root: Path) -> list[tuple[str, str]]:
    """[(level, message)] with level 'error' (blocks a release), 'warn' or 'ok'."""
    found: list[tuple[str, str]] = []
    v = project_version(root)
    found.append(("ok", f"version {v} in pyproject.toml"))

    mods = module_files(root)
    names = [p.stem for p in mods]
    if v not in names:
        found.append(("error", f"no module file slurm/modulefiles/bhaskera/{v}.lua (found: {', '.join(names) or 'none'})"))
    else:
        text = (root / "slurm/modulefiles/bhaskera" / f"{v}.lua").read_text()
        m = re.search(r'whatis\("Version:\s*([^"]+)"\)', text)
        if m and m.group(1).strip() != v:
            found.append(("error", f"module file says Version {m.group(1).strip()}, pyproject says {v}"))
        else:
            found.append(("ok", "module file matches"))

    cl = root / "CHANGELOG.md"
    entries = changelog_entries(cl.read_text(), v) if cl.exists() else {}
    dates = [d for d in entries if d != "Next"]
    if not entries:
        found.append(("error", f"CHANGELOG.md has no dated entries under [{v}]"))
    else:
        found.append(("ok", f"CHANGELOG has entries for {v}"))
    if entries.get("Next"):
        found.append(("warn", "CHANGELOG has changes under Next: run `python scripts/release.py prepare` to date them"))

    if (root / ".git").exists():
        dirty = _git(root, "status", "--porcelain")
        found.append(("error", "the working tree has uncommitted changes") if dirty else ("ok", "working tree is clean"))
        tracked = _git(root, "ls-files").splitlines()
        bad = [f for f in tracked if Path(f).name in LOCAL_ONLY]
        found.append(("error", f"local-only file is tracked: {', '.join(bad)}") if bad else ("ok", "no local-only file is tracked"))
        tags = release_tags(root, v)
        head = _git(root, "rev-parse", "HEAD")
        here = [x for x in tags if _git(root, "rev-parse", f"{x}^{{commit}}") == head]
        new = f"v{v}-{dates[0]}" if dates else ""
        if here:
            found.append(("ok", f"this commit is the release {here[-1]}"))
        elif new and new not in tags:
            found.append(("ok", f"next release: git tag -a {new} -m \"ExaAI {v}, {dates[0]}\" && git push origin {new}"))
        elif tags and "Next" not in entries:
            count = len(_git(root, "log", "--oneline", f"{tags[-1]}..HEAD").splitlines())
            found.append(("warn", f"{count} commits since {tags[-1]} and nothing under Next in CHANGELOG.md"))
    else:
        found.append(("warn", "not a git checkout: tag and tree checks skipped"))

    if not any((root / n).exists() for n in LICENCE_NAMES):
        found.append(("warn", "no licence file (the README carries a copyright notice only; publishing a licence is the owner's decision)"))
    else:
        found.append(("ok", "licence file present"))
    return found


def prepare(root: Path, today: Optional[str] = None) -> str:
    """Give the entries under Next a date, and return it. A second release on one day gets .2, a third .3."""
    v = project_version(root)
    cl = root / "CHANGELOG.md"
    entries = changelog_entries(cl.read_text(), v)
    if not entries.get("Next"):
        raise SystemExit("CHANGELOG.md has nothing under \"### Next\": add a line for each change people will notice")
    day = today or _dt.date.today().isoformat()
    date, n = day, 2
    while date in entries:
        date, n = f"{day}.{n}", n + 1
    cl.write_text(re.sub(r"^### Next[ \t]*$", f"### {date}", cl.read_text(), count=1, flags=re.M))
    return date


def notes(root: Path, tag: str) -> str:
    """The CHANGELOG entries of a release tag: v<version> (from 1.0.0 on) has the newest dated entries of that version,
    v<version>-<date> (the dated builds before it) the entries of that date."""
    v = project_version(root)
    if tag == f"v{v}":
        entries = changelog_entries((root / "CHANGELOG.md").read_text(), v)
        dated = [k for k in entries if k != "Next" and entries[k]]
        if not dated:
            raise SystemExit(f"CHANGELOG.md has no dated entries for {v}: run release.py prepare first")
        return entries[dated[0]]
    m = re.fullmatch(rf"v{re.escape(v)}-({DATE})", tag)
    if not m:
        raise SystemExit(f"{tag} is not a release of {v}: a release is called v{v}-<date>, for example v{v}-2026-12-21")
    text = changelog_entries((root / "CHANGELOG.md").read_text(), v).get(m.group(1))
    if not text:
        raise SystemExit(f"CHANGELOG.md has no entries for {m.group(1)}")
    return text


def repo_name(repo: str) -> str:
    """owner/name from a GitHub address or from owner/name itself."""
    name = re.sub(r"\.git$", "", re.sub(r"^(https://github\.com/|git@github\.com:)", "", repo.strip().rstrip("/")))
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        raise SystemExit(f"not a GitHub repository: {repo}")
    return name


def tested(commit: str, repo: str, api: str = "https://api.github.com") -> tuple[bool, str]:
    """(passed, what to tell the user) for a commit's checks on GitHub. Anything that is not a clear pass counts as not passed."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return False, f"not a full commit id: {commit}"
    ask = urllib.request.Request(f"{api}/repos/{repo_name(repo)}/commits/{commit}/check-runs?per_page=100",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "exaai-release"})
    if os.environ.get("GITHUB_TOKEN"):
        ask.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    try:
        with urllib.request.urlopen(ask, timeout=20) as r:
            runs = json.load(r)["check_runs"]
        latest = {r["name"]: r for r in sorted(runs, key=lambda r: r["id"]) if r["app"]["slug"] == "github-actions"}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return False, f"could not read the check results from GitHub ({e}); try again in a few minutes"
    failed = [c for c in CHECKS if c in latest and latest[c]["status"] == "completed" and latest[c]["conclusion"] != "success"]
    if failed:
        return False, f"failed on GitHub: {', '.join(failed)}"
    waiting = [c for c in CHECKS if c not in latest or latest[c]["status"] != "completed"]
    if waiting:
        return False, f"no result yet from GitHub for: {', '.join(waiting)}. The checks take about 7 minutes after a merge"
    return True, f"passed on GitHub: {', '.join(CHECKS)}"


def bundle(root: Path, out_dir: Optional[Path] = None) -> tuple[Path, str]:
    """git archive of HEAD as dist/exaai-<version>-<commit>.tar.gz, with its sha256."""
    v = project_version(root)
    head = _git(root, "rev-parse", "--short", "HEAD") or "nogit"
    out_dir = out_dir or root / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"exaai-{v}-{head}"
    tarball = out_dir / f"{name}.tar.gz"
    with open(tarball, "wb") as f:
        r = subprocess.run(["git", "-C", str(root), "archive", f"--prefix={name}/", "--format=tar.gz", "HEAD"], stdout=f, stderr=subprocess.PIPE)
    if r.returncode != 0:
        tarball.unlink(missing_ok=True)
        raise SystemExit("git archive failed: " + r.stderr.decode().strip())
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    (out_dir / f"{name}.tar.gz.sha256").write_text(f"{digest}  {tarball.name}\n")
    return tarball, digest


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("prepare")
    te = sub.add_parser("tested")
    te.add_argument("commit")
    te.add_argument("--repo", required=True, help="owner/name, or the repository's GitHub address")
    te.add_argument("--api", default="https://api.github.com", help=argparse.SUPPRESS)
    no = sub.add_parser("notes")
    no.add_argument("tag")
    sub.add_parser("bundle")
    a = p.parse_args(argv)
    root = Path(a.root)
    if a.action == "check":
        rows = check(root)
        for level, msg in rows:
            print(f"[{level:5}] {msg}")
        errors = sum(1 for lv, _ in rows if lv == "error")
        print("\nready to release" if not errors else f"\n{errors} problem(s) block the release")
        return 1 if errors else 0
    if a.action == "prepare":
        print(f"CHANGELOG.md: the changes under Next are now dated {prepare(root)}")
        print("commit it, merge the pull request, and tag main once its checks have passed (python scripts/release.py check prints the command)")
        return 0
    if a.action == "tested":
        passed, text = tested(a.commit, a.repo, a.api)
        print(text)
        return 0 if passed else 1
    if a.action == "notes":
        print(notes(root, a.tag))
        return 0
    tarball, digest = bundle(root)
    print(f"{tarball}\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
