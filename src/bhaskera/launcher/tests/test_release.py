"""scripts/release.py: a consistent version, dated CHANGELOG entries, releases only from tested commits, the bundle."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "release.py"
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
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [1.0.0]\n\n### Next\n\n- a thing\n\n### 2026-01-01\n\n- first\n")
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
    assert "changes under Next" in text and "no licence file" in text


def test_version_mismatch_and_dirty_and_local_files_block(repo):
    (repo / "slurm/modulefiles/bhaskera/1.0.0.lua").write_text('whatis("Version: 0.9")\n')
    (repo / "CLAUDE.md").write_text("local")
    _git(repo, "add", "-f", "CLAUDE.md")
    (repo / "new.txt").write_text("x")
    errors = [m for lv, m in release.check(repo) if lv == "error"]
    assert any("module file says Version 0.9" in m for m in errors)
    assert any("uncommitted" in m for m in errors)
    assert any("CLAUDE.md" in m for m in errors)


def _commit(repo, name):
    (repo / name).write_text("1")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", name)


def test_check_leads_from_one_release_to_the_next(repo):
    _git(repo, "tag", "-a", "v1.0.0-2026-01-01", "-m", "r")
    assert ("ok", "this commit is the release v1.0.0-2026-01-01") in release.check(repo)

    assert release.prepare(repo, today="2026-02-03") == "2026-02-03"
    _commit(repo, "a.txt")
    assert any("git tag -a v1.0.0-2026-02-03" in m for lv, m in release.check(repo) if lv == "ok")

    _git(repo, "tag", "-a", "v1.0.0-2026-02-03", "-m", "r")
    _commit(repo, "b.txt")
    assert ("warn", "1 commits since v1.0.0-2026-02-03 and nothing under Next in CHANGELOG.md") in release.check(repo)


def test_prepare_dates_the_changes_and_keeps_the_version(repo):
    before = (repo / "pyproject.toml").read_text()
    assert release.prepare(repo, today="2026-01-01") == "2026-01-01.2"          # there is a release of that day already
    text = (repo / "CHANGELOG.md").read_text()
    assert "### 2026-01-01.2\n\n- a thing\n\n### 2026-01-01\n\n- first" in text and "Next" not in text
    assert (repo / "pyproject.toml").read_text() == before
    with pytest.raises(SystemExit, match="nothing under"):
        release.prepare(repo)


def test_tags_are_sorted_by_date_and_number(repo):
    for x in ("2026-01-10", "2026-01-09", "2026-01-09.10", "2026-01-09.2"):
        _git(repo, "tag", f"v1.0.0-{x}")
    _git(repo, "tag", "v1.0.0-draft")
    assert [x[7:] for x in release.release_tags(repo, "1.0.0")] == ["2026-01-09", "2026-01-09.2", "2026-01-09.10", "2026-01-10"]


def test_notes_are_the_entries_of_that_release(repo):
    assert release.notes(repo, "v1.0.0-2026-01-01") == "- first"
    assert release.notes(repo, "v1.0.0") == "- first"                          # the version tag: its newest dated entries
    for tag in ("v1.0.0-2026-05-05", "v1.1.0-2026-01-01", "v1.1.0", "v1.0.0-Next"):
        with pytest.raises(SystemExit):
            release.notes(repo, tag)


def _runs(app="github-actions", **results):
    """GitHub's answer: name=conclusion, or None for a check that is still running."""
    return {"check_runs": [{"id": i, "name": n, "status": "completed" if c else "in_progress", "conclusion": c, "app": {"slug": app}}
                           for i, (n, c) in enumerate(results.items())]}


GOOD = dict.fromkeys(release.CHECKS, "success")


@pytest.mark.parametrize("answer, passed, says", [
    (_runs(**GOOD), True, "passed on GitHub"),
    (_runs(**{**GOOD, "everything": "failure"}), False, "failed on GitHub: everything"),
    (_runs(**{**GOOD, "everything": "skipped"}), False, "failed on GitHub: everything"),
    (_runs(**{**GOOD, "everything": None}), False, "no result yet from GitHub for: everything"),
    (_runs(lint="success"), False, "no result yet"),
    (_runs(app="someone-else", **GOOD), False, "no result yet"),
    ({"check_runs": []}, False, "no result yet"),
    ({"message": "rate limit"}, False, "could not read"),
    ("not json", False, "could not read"),
])
def test_only_a_clear_pass_counts_as_tested(monkeypatch, answer, passed, says):
    import io
    body = answer if isinstance(answer, str) else json.dumps(answer)
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(body.encode()))
    ok, text = release.tested("a" * 40, "owner/name")
    assert ok is passed and says in text


def test_the_newest_run_of_a_check_counts(monkeypatch):
    import io
    first, again = _runs(**{**GOOD, "lint": "failure"}), _runs(lint="success")
    again["check_runs"][0]["id"] = 99
    body = json.dumps({"check_runs": again["check_runs"] + first["check_runs"]})
    monkeypatch.setattr(release.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(body.encode()))
    assert release.tested("a" * 40, "owner/name")[0]


def test_no_connection_or_half_a_commit_id_is_not_a_pass(monkeypatch):
    def fail(*_a, **_k):
        raise OSError("no route")
    monkeypatch.setattr(release.urllib.request, "urlopen", fail)
    assert not release.tested("a" * 40, "owner/name")[0]
    assert not release.tested("abc1234", "owner/name")[0]


def test_repository_names():
    for given in ("https://github.com/owner/name.git", "git@github.com:owner/name.git", "https://github.com/owner/name/", "owner/name"):
        assert release.repo_name(given) == "owner/name"
    with pytest.raises(SystemExit):
        release.repo_name("/some/folder/deep")


def test_the_required_checks_are_the_jobs_of_the_workflow():
    jobs = (ROOT / ".github/workflows/tests.yml").read_text().split("\njobs:\n")[1]
    assert sorted(re.findall(r"^  (\w+):$", jobs, re.M)) == sorted(release.CHECKS)


def test_the_changelog_has_one_version_and_the_newest_changes_first():
    text = (ROOT / "CHANGELOG.md").read_text()
    version = release.project_version(ROOT)
    assert re.findall(r"^## (.+)$", text, re.M) == [f"[{version}]"]
    names = list(release.changelog_entries(text, version))
    assert re.findall(r"^### (.+)$", text, re.M) == names, "a heading is Next or a date"
    dates = [n for n in names if n != "Next"]
    assert dates == sorted(dates, reverse=True) and "Next" not in names[1:]


def test_bundle_has_checksum(repo, tmp_path):
    tarball, digest = release.bundle(repo, tmp_path / "out")
    assert tarball.exists() and len(digest) == 64
    assert (tmp_path / "out" / (tarball.name + ".sha256")).read_text().startswith(digest)
    with tarfile.open(tarball) as t:
        assert any(n.endswith("pyproject.toml") for n in t.getnames())
