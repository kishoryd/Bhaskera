"""scripts/release.py: version consistency, CHANGELOG cut, bundle."""
from __future__ import annotations

import importlib.util
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "release.py"
spec = importlib.util.spec_from_file_location("release_script", SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@example.org", "-c", "user.name=t", *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.0.0"\n')
    mod = tmp_path / "slurm/modulefiles/bhaskera"
    mod.mkdir(parents=True)
    (mod / "1.0.0.lua").write_text('whatis("Version: 1.0.0")\n')
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [Unreleased]\n\n- a thing\n\n## [1.0.0] - 2026-01-01\n\n- first\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def levels(rows):
    return {msg: lv for lv, msg in rows}


def test_clean_repo_warns_but_does_not_block(repo):
    rows = release.check(repo)
    assert not [r for r in rows if r[0] == "error"]
    text = " | ".join(m for _l, m in rows)
    assert "tag v1.0.0 does not exist" in text and "no licence file" in text and "[Unreleased]" in text


def test_version_mismatch_and_dirty_and_local_files_block(repo):
    (repo / "slurm/modulefiles/bhaskera/1.0.0.lua").write_text('whatis("Version: 0.9")\n')
    (repo / "CLAUDE.md").write_text("local")
    _git(repo, "add", "-f", "CLAUDE.md")
    (repo / "new.txt").write_text("x")
    errors = [m for lv, m in release.check(repo) if lv == "error"]
    assert any("module file says Version 0.9" in m for m in errors)
    assert any("uncommitted" in m for m in errors)
    assert any("CLAUDE.md" in m for m in errors)


def test_tag_must_point_at_head(repo):
    _git(repo, "tag", "-a", "v1.0.0", "-m", "r")
    (repo / "a.txt").write_text("1")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "more")
    rows = release.check(repo)
    assert any("points at" in m and "not HEAD" in m for lv, m in rows if lv == "warn")


def test_prepare_cuts_changelog_and_bumps(repo):
    changed = release.prepare(repo, "1.1.0", today="2026-12-01")
    text = (repo / "CHANGELOG.md").read_text()
    assert "## [Unreleased]\n\n## [1.1.0] - 2026-12-01\n\n- a thing" in text
    assert 'version = "1.1.0"' in (repo / "pyproject.toml").read_text()
    assert (repo / "slurm/modulefiles/bhaskera/1.1.0.lua").read_text() == 'whatis("Version: 1.1.0")\n'
    assert (repo / "slurm/modulefiles/bhaskera/1.0.0.lua").exists() and len(changed) == 3
    with pytest.raises(SystemExit):
        release.prepare(repo, "1.1.0")
    with pytest.raises(SystemExit):
        release.prepare(repo, "banana")


def test_bundle_has_checksum(repo, tmp_path):
    tarball, digest = release.bundle(repo, tmp_path / "out")
    assert tarball.exists() and len(digest) == 64
    assert (tmp_path / "out" / (tarball.name + ".sha256")).read_text().startswith(digest)
    with tarfile.open(tarball) as t:
        assert any(n.endswith("pyproject.toml") for n in t.getnames())
