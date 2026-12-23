"""scripts/update_central.sh on a small copy of a shared install: a local repository, and a stand-in for GitHub's check results."""
from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts" / "update_central.sh"
pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")
CHECKS = ("lint", "launcher", "everything", "coverage")


def git(folder, *args):
    done = subprocess.run(["git", "-C", str(folder), "-c", "user.email=t@example.org", "-c", "user.name=t", *args],
                          check=True, capture_output=True, text=True)
    return done.stdout.strip()


def program(path: Path, body: str):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


@pytest.fixture
def github():
    """Answers with the results in ``.passed``: the commits that passed every check."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            commit = self.path.split("/commits/")[1].split("/")[0]
            result = "success" if commit in server.passed else "failure"
            body = json.dumps({"check_runs": [{"id": i, "name": n, "status": "completed", "conclusion": result, "app": {"slug": "github-actions"}}
                                              for i, n in enumerate(CHECKS)]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.passed = set()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def site(tmp_path, github):
    """A repository with one release, installed in a folder that has another name than the module."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("slurm", "configs", "scripts"):
        shutil.copytree(ROOT / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", repo)
    (repo / "news.txt").write_text("one")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "one")
    git(repo, "tag", "-a", "v1.0.0-2026-01-01", "-m", "r")

    apps, modules, bin_ = tmp_path / "apps", tmp_path / "modules", tmp_path / "bin"
    live = apps / "1.0.0-r2"
    for folder in (live / "share/kit/recipes", live / "c-headers", apps / "1.0.0/src", apps / "build", modules, bin_):
        folder.mkdir(parents=True)
    git(tmp_path, "clone", "-q", str(repo), str(live / "src"))
    (live / "src/bhaskera-activate.sh").write_text("source scripts/job_env.sh\n")
    (live / "share/kit/submit.sh").write_text("old\n")
    (modules / "1.0.0.lua").write_text(f'local root = "{live}"\n')
    program(bin_ / "curl", "exit 0\n")
    program(bin_ / "squeue", 'echo "$FAKE_JOBS"\n')
    program(bin_ / "bash", '[[ "$1" == -lc ]] && exit 0\nexec /bin/bash "$@"\n')          # loading the module needs a cluster

    def update(*args, **env):
        return subprocess.run(["/bin/bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60, env={
            **os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "APPS": str(apps), "MODULES": str(modules), "REPO": str(repo), "FAKE_JOBS": "",
            "CHECKS_REPO": "owner/name", "CHECKS_API": f"http://127.0.0.1:{github.server_port}", "NAME": "1.0.0", "no_proxy": "*", **env})

    def commit(text, tag=None, passed=True):
        (repo / "news.txt").write_text(text)
        git(repo, "commit", "-qam", text)
        if tag:
            git(repo, "tag", "-a", tag, "-m", "r")
        if passed:
            github.passed.add(git(repo, "rev-parse", "HEAD"))

    update.commit, update.live, update.modules, update.apps = commit, live, modules, apps
    update.news = lambda: (live / "src/news.txt").read_text()
    return update


def test_installs_the_newest_release_where_the_module_points(site):
    site.commit("two", tag="v1.0.0-2026-02-02")
    site.commit("three")                                                  # merged after the release: not installed
    done = site()
    assert done.returncode == 0, done.stdout + done.stderr
    assert site.news() == "two" and "now runs v1.0.0-2026-02-02" in done.stdout
    assert f'local root = "{site.live}"' in (site.modules / "1.0.0.lua").read_text()          # still the same folder
    assert (site.live / "share/kit/submit.sh").read_text() == (ROOT / "slurm/submit.sh").read_text()
    assert not list((site.apps / "1.0.0/src").iterdir())                                      # the folder with the module's name is left alone
    backup, = (site.apps / "build").glob("backup-*")
    assert (backup / "kit/submit.sh").read_text() == "old\n"
    assert not list((site.apps / "build").glob("update-work*"))


def test_an_untested_release_is_refused_and_nothing_changes(site):
    site.commit("two", tag="v1.0.0-2026-02-02", passed=False)
    done = site()
    assert done.returncode == 1 and "Not installed. failed on GitHub" in done.stdout
    assert site.news() == "one" and (site.live / "share/kit/submit.sh").read_text() == "old\n"
    assert not list((site.apps / "build").iterdir())


def test_an_install_newer_than_the_release_is_not_taken_back(site):
    site.commit("two")
    assert site("main").returncode == 0 and site.news() == "two"
    done = site()
    assert done.returncode == 0 and "Nothing to do" in done.stdout and site.news() == "two"


def test_a_release_can_be_named_to_go_back(site):
    site.commit("two", tag="v1.0.0-2026-02-02")
    site.commit("three", tag="v1.0.0-2026-03-03")
    assert site().returncode == 0 and site.news() == "three"
    assert site("v1.0.0-2026-02-02").returncode == 0 and site.news() == "two"


def test_waits_while_jobs_run(site):
    site.commit("two", tag="v1.0.0-2026-02-02")
    done = site(FAKE_JOBS="bhaskera-train")
    assert done.returncode == 1 and "running right now" in done.stdout and site.news() == "one"
