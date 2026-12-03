

def test_missing_c_headers_is_named_and_not_blamed_on_the_node():
    from bhaskera.launcher import diagnose
    log = ("(RayTrainWorker pid=7, ip=172.41.10.142) /venv/triton/backends/nvidia/include/cuda.h:56:10: fatal error: stdlib.h: "
           "No such file or directory\nsubprocess.CalledProcessError: Command '['/usr/bin/gcc', ...]'\n")
    found = diagnose.diagnose(log) if hasattr(diagnose, "diagnose") else diagnose.find(log)
    f = found[0] if isinstance(found, list) else found
    assert f.kind == "c-headers" and not f.hardware
