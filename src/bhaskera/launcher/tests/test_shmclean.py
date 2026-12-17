"""The /dev/shm cleaner removes only this job's own files, made since the step started, and keeps the exit code."""
import os, signal, subprocess, sys, time
from bhaskera.launcher import shmclean


def test_clean_removes_only_new_files(tmp_path):
    old = tmp_path / "old"; old.write_bytes(b"x" * 10)
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    since = time.time() - 1
    new = tmp_path / "torch_123"; new.write_bytes(b"y" * 4096)
    (tmp_path / "dir").mkdir()
    removed, size, kept = shmclean.clean(since, root=str(tmp_path))
    assert removed == 1 and not new.exists() and old.exists() and (tmp_path / "dir").exists()


def test_clean_skips_other_users(tmp_path):
    f = tmp_path / "x"; f.write_text("a")
    assert shmclean.clean(0, root=str(tmp_path), uid=os.getuid() + 1)[0] == 0 and f.exists()


def test_run_keeps_exit_code(monkeypatch):
    monkeypatch.setattr(shmclean, "others_here", lambda: "")
    assert shmclean.run([sys.executable, "-c", "import sys; sys.exit(7)"]) == 7


def test_stop_signal_reaches_the_command(tmp_path):
    mark = tmp_path / "got"
    code = ("import signal,sys,time\n"
            f"signal.signal(signal.SIGTERM, lambda *a: (open({str(mark)!r},'w').write('1'), sys.exit(3)))\n"
            "time.sleep(30)\n")
    p = subprocess.Popen([sys.executable, "-m", "bhaskera.launcher.shmclean", "--", sys.executable, "-c", code],
                         env={**os.environ, "BHASKERA_SHM_CLEAN": "0"})
    time.sleep(1.5); p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=20) == 3 and mark.exists()


def test_no_clean_when_another_job_of_mine_runs_here(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(shmclean, "others_here", lambda: "job 42 of yours also runs on this node")
    called = []
    monkeypatch.setattr(shmclean, "clean", lambda *a, **k: called.append(1) or (0, 0, 0))
    assert shmclean.run([sys.executable, "-c", "pass"]) == 0
    assert not called and "not cleared: job 42" in capsys.readouterr().out


def test_unreadable_queue_is_unsafe(monkeypatch):
    def boom(*a, **k): raise OSError("no squeue")
    monkeypatch.setattr(shmclean.subprocess, "run", boom)
    assert shmclean.others_here() == "the queue could not be read"
