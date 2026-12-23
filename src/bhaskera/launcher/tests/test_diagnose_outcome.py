"""bhaskera-diagnose says how a job ended before it looks for a cause, and shows the log line behind each answer."""
from bhaskera.launcher import diagnose as d


def _say(text):
    end = d.outcome(text)
    f = d.diagnose(text) if end["state"] == "failed" else []
    return end, d.report(f, text, end)


def test_finished_job_is_not_called_a_failure():
    end, out = _say("step 10 loss 1.2\n=== training exit code: 0 ===\n")
    assert end["state"] == "finished" and "failed" not in out and "finished normally" in out


def test_cancelled_job():
    log = "x\n[2026-12-04T15:20:56.245] error: *** JOB 139982 ON cbgpu0131 CANCELLED AT 2026-12-04T15:20:56 DUE to SIGNAL Terminated ***\n"
    end, out = _say(log)
    assert end["state"] == "cancelled" and "2026-12-04 15:20:56" in out and "log line 2" in out


def test_time_limit_is_a_failure_cause_not_a_cancel():
    end, out = _say("*** JOB 5 ON n1 CANCELLED AT 2026-12-04T15:20:56 DUE TO TIME LIMIT ***\n")
    assert end["state"] == "failed" and "time limit" in out


def test_node_check_stop_names_the_problem_line():
    log = ("=== node check ===\n  cbgpu0058    PROBLEM: only 100 GiB of host memory free\n"
           "=== stopped before training: resubmit the job (the faulty nodes are now skipped) ===\n")
    end, out = _say(log)
    assert end["state"] == "node-check" and "log line 2" in out and "cbgpu0058" in out


def test_unknown_cause_points_at_first_real_error():
    log = ("[W1207 Utils.hpp:136] Warning: something deprecated\nok\n"
           "Traceback (most recent call last):\n  File x\nValueError: bad value\n=== training exit code: 1 ===\n")
    end, out = _say(log)
    assert end["state"] == "failed" and "first error is at log line 3" in out


def test_known_cause_shows_its_line():
    end, out = _say("a\ntorch.OutOfMemoryError: CUDA out of memory\n=== training exit code: 1 ===\n")
    assert "ran out of memory" in out and "log line 2:" in out


def test_cache_from_moved_or_identical_tokenizer_is_not_a_warning(tmp_path):
    from bhaskera import cache_meta
    a, b = tmp_path / "m1" / "Qwen3-14B", tmp_path / "m2" / "Qwen3-14B"
    for folder in (a, b):
        folder.mkdir(parents=True); (folder / "tokenizer.json").write_text('{"v":1}')
    assert "identical" in cache_meta._same_tokenizer(str(a), str(b))
    (b / "tokenizer.json").write_text('{"v":2}')
    assert cache_meta._same_tokenizer(str(a), str(b)) == ""
    assert "moved" in cache_meta._same_tokenizer(str(tmp_path / "gone" / "Qwen3-14B"), str(b))
    assert cache_meta._same_tokenizer(str(tmp_path / "gone" / "Llama"), str(b)) == ""
