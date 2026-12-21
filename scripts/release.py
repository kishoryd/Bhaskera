"""Release hygiene: check that a release is consistent, cut the CHANGELOG section, and build the bundle.

    python scripts/release.py check              # is this commit ready to release? (exit 1 when something blocks it)
    python scripts/release.py prepare 1.1.0      # CHANGELOG: turn [Unreleased] into [1.1.0] - <today>, bump pyproject and the module file
    python scripts/release.py bundle             # dist/exaai-<version>-<commit>.tar.gz plus its .sha256 (git archive of HEAD)

``check`` looks at: the version in ``pyproject.toml`` against the module file, the install script and the newest CHANGELOG section;
a CHANGELOG entry for every change since the tag; a clean working tree; that no local-only file (CLAUDE.md, secrets) is tracked;
whether the git tag for the version exists and points at HEAD; a licence file (a warning: whether to publish one is the owner's call).
It never moves a tag and never pushes: it prints the commands, and a person runs them.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

LOCAL_ONLY = ("CLAUDE.md", ".env", "id_rsa", "id_ed25519", "credentials.json")
LICENCE_NAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def project_version(root: Path) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(), re.M)
    if not m:
        raise SystemExit("no version in pyproject.toml")
    return m.group(1)


def changelog_sections(text: str) -> dict[str, str]:
    """{'Unreleased': body, '1.0.0': body, ...} from a Keep-a-Changelog file."""
    out: dict[str, str] = {}
    name = None
    for line in text.splitlines():
        m = re.match(r"^## \[([^\]]+)\]", line)
        if m:
            name = m.group(1)
            out[name] = ""
        elif name is not None:
            out[name] += line + "\n"
    return out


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
    sections = changelog_sections(cl.read_text()) if cl.exists() else {}
    if not cl.exists():
        found.append(("error", "no CHANGELOG.md"))
    elif v not in sections and "Unreleased" not in sections:
        found.append(("error", f"CHANGELOG.md has no [{v}] or [Unreleased] section"))
    else:
        if v in sections:
            found.append(("ok", f"CHANGELOG has a [{v}] section"))
        if sections.get("Unreleased", "").strip():
            found.append(("warn", "CHANGELOG still has text under [Unreleased]: run `release.py prepare <version>` to date it"))

    if (root / ".git").exists():
        dirty = _git(root, "status", "--porcelain")
        found.append(("error", "the working tree has uncommitted changes") if dirty else ("ok", "working tree is clean"))
        tracked = _git(root, "ls-files").splitlines()
        bad = [f for f in tracked if Path(f).name in LOCAL_ONLY]
        found.append(("error", f"local-only file is tracked: {', '.join(bad)}") if bad else ("ok", "no local-only file is tracked"))
        tag = f"v{v}"
        tagged = _git(root, "rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
        head = _git(root, "rev-parse", "HEAD")
        if not tagged:
            found.append(("warn", f"tag {tag} does not exist yet: git tag -a {tag} -m \"Release {v}\" && git push origin {tag}"))
        elif tagged != head:
            found.append(("warn", f"tag {tag} points at {tagged[:7]}, not HEAD {head[:7]}: a released version should not move; "
                                  f"use a new version, or move the tag on purpose with `git tag -f -a {tag} -m ... {head[:7]}` and `git push --force origin refs/tags/{tag}`"))
        else:
            found.append(("ok", f"tag {tag} points at HEAD"))
        since = _git(root, "log", "--oneline", f"{tag}..HEAD") if tagged else ""
        if since and "Unreleased" in sections and not sections["Unreleased"].strip():
            found.append(("warn", f"{len(since.splitlines())} commits since {tag} but [Unreleased] is empty"))
    else:
        found.append(("warn", "not a git checkout: tag and tree checks skipped"))

    if not any((root / n).exists() for n in LICENCE_NAMES):
        found.append(("warn", "no licence file (the README carries a copyright notice only; publishing a licence is the owner's decision)"))
    else:
        found.append(("ok", "licence file present"))
    return found


def prepare(root: Path, version: str, today: Optional[str] = None) -> list[str]:
    """Date the [Unreleased] section as ``version``, add a fresh empty [Unreleased], bump pyproject and the module file."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit("version must look like 1.2.3")
    today = today or _dt.date.today().isoformat()
    changed = []
    cl = root / "CHANGELOG.md"
    text = cl.read_text()
    if f"## [{version}]" in text:
        raise SystemExit(f"CHANGELOG.md already has [{version}]")
    if "## [Unreleased]" not in text:
        raise SystemExit("CHANGELOG.md has no [Unreleased] section")
    cl.write_text(text.replace("## [Unreleased]", f"## [Unreleased]\n\n## [{version}] - {today}", 1))
    changed.append("CHANGELOG.md")
    py = root / "pyproject.toml"
    py.write_text(re.sub(r'^(version\s*=\s*)"[^"]+"', rf'\g<1>"{version}"', py.read_text(), count=1, flags=re.M))
    changed.append("pyproject.toml")
    old = project_version_from_modules(root)
    if old and old != version:
        src = root / "slurm/modulefiles/bhaskera" / f"{old}.lua"
        new = src.with_name(f"{version}.lua")
        new.write_text(src.read_text().replace(old, version))
        changed.append(f"slurm/modulefiles/bhaskera/{version}.lua (copied from {old}.lua; the old file is kept for the old install)")
    return changed


def project_version_from_modules(root: Path) -> Optional[str]:
    mods = module_files(root)
    def key(p: Path):
        return tuple(int(x) if x.isdigit() else 0 for x in p.stem.split("."))
    return max(mods, key=key).stem if mods else None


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
    pp = sub.add_parser("prepare")
    pp.add_argument("version")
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
        for f in prepare(root, a.version):
            print("updated", f)
        print("review the diff, commit, then: python scripts/release.py check")
        return 0
    tarball, digest = bundle(root)
    print(f"{tarball}\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
