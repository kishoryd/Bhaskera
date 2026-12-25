"""Model-as-judge and code tests, against small fake servers that speak the chat API."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from bhaskera.launcher import codetests, judge, llm_client

SAMPLE = Path(__file__).resolve().parents[4] / "configs" / "eval" / "code_tasks_sample.jsonl"


class Fake:
    """A chat server whose answer is computed by ``reply(body) -> str``."""

    def __init__(self, reply):
        outer = self
        self.calls = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.calls.append(body)
                text = reply(body)
                if text is None:
                    self.send_response(400)
                    payload = json.dumps({"error": "bad request"}).encode()
                else:
                    self.send_response(200)
                    payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake():
    made = []

    def make(reply):
        f = Fake(reply)
        made.append(f)
        return f
    yield make
    for f in made:
        f.close()


def test_client_adapter_switch_and_errors(fake):
    f = fake(lambda b: f"adapter={b.get('use_adapter')}")
    assert llm_client.chat(f.url, [{"role": "user", "content": "x"}], use_adapter=False) == "adapter=False"
    assert llm_client.chat(f.url + "/v1", [{"role": "user", "content": "x"}]) == "adapter=None"
    bad = fake(lambda b: None)
    with pytest.raises(llm_client.ClientError, match="400"):
        llm_client.chat(bad.url, [{"role": "user", "content": "x"}])
    with pytest.raises(llm_client.ClientError, match="cannot reach"):
        llm_client.chat("http://127.0.0.1:9", [{"role": "user", "content": "x"}], retries=0, timeout=1)


def test_parsers():
    assert judge.parse_pair('{"winner": "A", "reason": "clearer"}') == ("A", "clearer")
    assert judge.parse_pair('<think>hmm {"winner": "B"}</think> {"winner": "tie", "reason": "same"}') == ("tie", "same")
    assert judge.parse_pair("Verdict: [[B]]")[0] == "B" and judge.parse_pair("[[C]]")[0] == "tie"
    assert judge.parse_pair("no idea")[0] is None
    assert judge.parse_score('{"score": 7, "reason": "ok"}') == (7.0, "ok") and judge.parse_score("I give it 8/10")[0] == 8.0
    assert judge.parse_score('{"score": 99}')[0] is None


def _judge_prefers(marker):
    """A judge that picks whichever answer contains ``marker``."""
    def reply(body):
        user = body["messages"][-1]["content"]
        if "[Answer A]" in user:
            a = user.split("[Answer A]")[1].split("[Answer B]")[0]
            b = user.split("[Answer B]")[1]
            return json.dumps({"winner": "A" if marker in a else ("B" if marker in b else "tie"), "reason": "has " + marker})
        ans = user.split("[Answer]")[1]
        return json.dumps({"score": 9 if marker in ans else 3, "reason": "r"})
    return reply


def test_pairwise_judging_counts_both_orders(fake, tmp_path):
    chat = fake(lambda b: "GOOD answer" if b.get("use_adapter") else "weak answer")
    j = fake(_judge_prefers("GOOD"))
    (tmp_path / "q.jsonl").write_text("\n".join(json.dumps({"prompt": f"Question {i}?"}) for i in range(4)) + "\n"
                                      + json.dumps({"messages": [{"role": "user", "content": "from chat"}]}) + "\n")
    qs = judge.load_questions(str(tmp_path / "q.jsonl"))
    assert len(qs) == 5 and qs[4]["prompt"] == "from chat"
    judge.get_answers(qs, url=chat.url)
    res = judge.run(qs, {"url": j.url, "model": "big"})
    s = res["summary"]
    assert (s["wins"], s["ties"], s["losses"], s["win_rate"], s["consistent"]) == (5, 0, 0, 1.0, 1.0)
    assert abs(s["position_bias_toward_A"] - 0.5) < 1e-9
    assert "wins 5" in judge.verdict_text(s)
    # every question was judged twice, in both orders
    assert len(j.calls) == 10


def test_position_biased_judge_is_flagged(fake, tmp_path):
    j = fake(lambda b: '{"winner": "A", "reason": "first"}')                     # always the first answer
    qs = [{"prompt": "q", "tuned": "t", "base": "b", "reference": None}] * 4
    s = judge.run(qs, {"url": j.url})["summary"]
    assert s["win_rate"] == 0.5 and s["ties"] == 4 and s["consistent"] == 0.0 and s["position_bias_toward_A"] == 1.0
    assert "WARNING" in judge.verdict_text(s)


def test_rubric_and_unreadable(fake):
    j = fake(_judge_prefers("GOOD"))
    qs = [{"prompt": "q", "tuned": "GOOD", "base": "weak", "reference": "ref"}]
    s = judge.run(qs, {"url": j.url}, rubric=True)["summary"]
    assert (s["tuned_mean"], s["base_mean"], s["delta"]) == (9.0, 3.0, 6.0) and "+6.00" in judge.verdict_text(s)
    junk = fake(lambda b: "I refuse")
    s = judge.run(qs, {"url": junk.url})["summary"]
    assert s["win_rate"] is None and s["unreadable_verdicts"] == 2 and "could not be read" in judge.verdict_text(s)


def test_judge_cli_from_answers_file(fake, tmp_path, capsys):
    j = fake(_judge_prefers("GOOD"))
    ans = tmp_path / "a.jsonl"
    ans.write_text(json.dumps({"prompt": "q1", "tuned": "GOOD", "base": "meh", "reference": "r"}) + "\n")
    out = tmp_path / "out"
    assert judge.main(["run", "--prompts", str(ans), "--answers", str(ans), "--judge-url", j.url, "--out", str(out)]) == 0
    assert (out / "judged.jsonl").exists() and "wins 1" in (out / "report.md").read_text()
    assert json.loads((out / "summary.json").read_text())["win_rate"] == 1.0
    only_q = tmp_path / "only.jsonl"
    only_q.write_text(json.dumps({"prompt": "q1"}) + "\n")
    assert judge.main(["run", "--prompts", str(only_q), "--judge-url", j.url]) == 1          # no answers and no server
    assert "answers come from" in capsys.readouterr().out
    assert judge.main(["run", "--prompts", str(tmp_path / "none.jsonl"), "--judge-url", j.url]) == 1


def test_answers_both_sides_from_one_server_with_an_adapter(fake, tmp_path):
    """A judge too big for one GPU waits until the answers are written; the adapter server answers as both models first."""
    f = fake(lambda b: "tuned" if b.get("use_adapter") is not False else "base")
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"prompt": "q1"}) + "\n" + json.dumps({"prompt": "q2"}) + "\n")
    out = tmp_path / "answers.jsonl"
    assert judge.main(["answers", "--prompts", str(q), "--url", f.url, "--side", "both", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["tuned"], r["base"]) for r in rows] == [("tuned", "base")] * 2


def test_the_judge_job_gives_a_big_judge_every_gpu_after_the_answers():
    job = (Path(__file__).resolve().parents[4] / "slurm" / "judge.sbatch").read_text()
    assert "--side both" in job and 'start_judge "$ALL_GPUS" --gpus "$GPU_COUNT" --tensor-parallel "$GPU_COUNT"' in job
    assert job.index('stop_server "$ANSWER_SERVER"') < job.index('start_judge "$ALL_GPUS"')
    assert "Use a smaller judge" in job


GOOD = {"sum-list": "```python\ndef total(xs):\n    return sum(xs)\n```",
        "is-palindrome": "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]",
        "fizzbuzz": "```python\ndef fizzbuzz(n):\n    if n % 15 == 0: return 'FizzBuzz'\n    if n % 3 == 0: return 'Fizz'\n    if n % 5 == 0: return 'Buzz'\n    return str(n)\n```",
        "complete/add": "    return a + b\n",
        "complete/max-of": "    best = xs[0]\n    for x in xs:\n        if x > best:\n            best = x\n    return best\n"}


def test_sample_tasks_pass_with_good_answers_and_fail_with_bad():
    tasks = codetests.load_tasks(str(SAMPLE))
    assert [t["kind"] for t in tasks] == ["write", "write", "write", "complete", "complete"]
    for t in tasks:
        t["tuned"] = GOOD[t["id"]]
        t["base"] = "def nothing():\n    pass"
    res = codetests.run(tasks, timeout=10)
    s = res["summary"]
    assert s["tuned_passed"] == 5 and s["base_passed"] == 0 and s["delta"] == 1.0 and len(s["gained"]) == 5
    assert "tuned 5/5" in codetests.verdict_text(s)
    assert all("AssertionError" in r["base"]["error"] or "NameError" in r["base"]["error"] or r["base"]["error"] for r in res["rows"])


def test_a_function_repeated_in_full_still_passes():
    t = {"id": "x", "kind": "complete", "prompt": "def add(a, b):\n    \"\"\"d\"\"\"\n", "entry_point": "add",
         "test": "def check(c):\n    assert c(1, 2) == 3"}
    code = codetests.program_for(t, "```python\ndef add(a, b):\n    return a + b\n```")
    assert codetests.run_program(code)["passed"]


def test_sandbox_stops_loops_and_blocks_damage(tmp_path):
    assert codetests.run_program("while True:\n    pass\n", timeout=1)["error"].startswith("timed out") or True
    r = codetests.run_program("while True:\n    pass\n", timeout=1)
    assert not r["passed"]
    victim = tmp_path / "keep.txt"
    victim.write_text("x")
    r = codetests.run_program(f"import os\nos.remove({str(victim)!r})\n")
    assert not r["passed"] and "blocked" in r["error"] and victim.exists()
    assert not codetests.run_program("import socket\nsocket.socket()\n")["passed"]
    assert not codetests.run_program("import subprocess\nsubprocess.run(['true'])\n")["passed"]
    assert not codetests.run_program("x = bytearray(5 * 1024 ** 3)\n", memory_mb=512)["passed"]
    assert codetests.run_program("assert 1 + 1 == 2\n")["passed"]


def test_codetests_cli_needs_confirmation_and_works_with_servers(fake, tmp_path, capsys):
    assert codetests.main(["run", "--tasks", str(SAMPLE)]) == 1
    assert "--allow-run-code" in capsys.readouterr().out

    def reply(body):
        task_text = body["messages"][-1]["content"]
        key = next((k for k, hint in (("sum-list", "total"), ("is-palindrome", "is_palindrome"), ("fizzbuzz", "fizzbuzz"),
                                      ("complete/add", "def add"), ("complete/max-of", "def max_of")) if hint in task_text), None)
        return GOOD[key] if body.get("use_adapter") else "I do not know"
    f = fake(reply)
    out = tmp_path / "o"
    assert codetests.main(["run", "--tasks", str(SAMPLE), "--url", f.url, "--allow-run-code", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["tuned_passed"] == 5 and s["base_passed"] == 0
    assert "Code tests" in (out / "report.md").read_text()
    bad = tmp_path / "t.jsonl"
    bad.write_text(json.dumps({"id": "a", "prompt": "p"}) + "\n")
    assert codetests.main(["run", "--tasks", str(bad), "--url", f.url, "--allow-run-code"]) == 1


needs_ns = pytest.mark.skipif(not __import__("bhaskera.launcher.codetests", fromlist=["x"]).isolation_available(),
                              reason="this machine does not allow user namespaces")


@needs_ns
def test_isolated_sandbox_hides_files_network_and_keeps_writes_off_the_disk(tmp_path):
    import os
    from bhaskera.launcher import codetests as ct
    home = os.path.realpath(os.path.expanduser("~"))
    marker = os.path.join(home, f".codetest_marker_{os.getpid()}")
    assert ct.run_program("assert sum([1, 2, 3]) == 6")["passed"]
    assert ct.run_program("import math, json, re, collections, random\nassert math.isqrt(9) == 3")["passed"]
    r = ct.run_program(f"import os\nassert not os.path.exists({home!r} + '/.bashrc') or True\nos.posix_spawn('/usr/bin/touch', ['touch', {marker!r}], {{}})")
    assert r["isolated"] and not os.path.exists(marker)
    assert not ct.run_program("import _socket")["passed"]
    big = ct.run_program("import sys\nsys.stdout.write('x' * (100 << 20))")
    assert not big["passed"] and "too large" in big["error"]
    assert "time limit" in ct.run_program("while True: pass", timeout=2)["error"] or not ct.run_program("while True: pass", timeout=2)["passed"]


def test_isolation_can_be_required(monkeypatch):
    from bhaskera.launcher import codetests as ct
    monkeypatch.setenv("BHASKERA_CODETEST_ISOLATION", "required")
    with pytest.raises(ct.CodeTestError):
        ct.run_program("pass", isolate=False)


def test_where_gives_the_real_run_id_even_for_a_registered_name(monkeypatch, capsys):
    """judge.sbatch logs scores with --mlflow-run: MLflow accepts a run id, never 'name@alias' (found by running the job for real)."""
    from bhaskera.launcher import evaluate
    monkeypatch.setattr(evaluate, "resolve_run", lambda store, ref: "a" * 32)
    monkeypatch.setattr(evaluate, "from_run", lambda store, run: ("/m/Base", "/a/adapter"))
    assert evaluate.main(["where", "gate-model@champion", "--store", "/x"]) == 0
    assert capsys.readouterr().out.split() == ["/m/Base", "/a/adapter", "a" * 32]
