

def test_a_node_that_cannot_compile_is_a_job_problem_not_a_faulty_node(monkeypatch):
    from bhaskera.launcher import nodecheck
    added = []
    monkeypatch.setattr(nodecheck.bad_nodes, "add", lambda *a, **k: added.append(a))
    res = [{"host": "n1", "ok": True, "problems": [], "c_problem": "stdlib.h: No such file or directory"},
           {"host": "n2", "ok": True, "problems": [], "c_problem": "stdlib.h: No such file or directory"}]
    text, bad = nodecheck.summarize(res, 2)
    assert bad == [] and added == [] and nodecheck.compile_problems(res)
    assert "cannot compile the GPU kernels" in text and "install-c-headers.sh" in text


def test_compiler_check_names_the_missing_header(tmp_path):
    from bhaskera.launcher import nodecheck
    cc = tmp_path / "cc"
    cc.write_text("#!/bin/sh\necho 't.c:1:10: fatal error: stdlib.h: No such file or directory' >&2\nexit 1\n")
    cc.chmod(0o755)
    assert nodecheck.c_compiler_problem(str(cc)) == "stdlib.h: No such file or directory"
    ok = tmp_path / "ok"
    ok.write_text("#!/bin/sh\nexit 0\n")
    ok.chmod(0o755)
    assert nodecheck.c_compiler_problem(str(ok)) == ""


def test_low_memory_names_files_other_jobs_left_in_dev_shm(monkeypatch):
    from bhaskera.launcher import nodecheck
    monkeypatch.setattr(nodecheck, "_gpu_problems", lambda g: [])
    monkeypatch.setattr(nodecheck, "_meminfo_gib", lambda k: 95.0)
    monkeypatch.setattr(nodecheck, "_shm_held_by_others", lambda: (71.0, ["alice", "bob"]))
    r = nodecheck.check_node(gpus=2, min_tmp_gib=0)
    assert "71 GiB" in r["problems"][0] and "alice, bob" in r["problems"][0] and "c_problem" not in r
