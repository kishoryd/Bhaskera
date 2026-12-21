import json

from bhaskera.launcher import job_metrics as jm


def _fake(result, ds_status=200):
    calls = []

    def get(path):
        calls.append(path)
        if path == "/api/datasources":
            return ds_status, json.dumps([{"type": "loki", "uid": "x"}, {"type": "prometheus", "uid": "P1"}]).encode()
        return 200, json.dumps({"data": {"result": result}}).encode()
    return get, calls


def test_unknown_chart_is_refused():
    assert jm.query("j0", "rm -rf", 30, lambda p: (200, b"")) == {"error": "unknown chart"}


def test_series_are_named_by_node_and_gpu_and_uid_is_kept():
    jm._UID.clear()
    res = [{"metric": {"ip": "10.1.2.3", "GpuIndex": "1"}, "values": [[100, "50"], [115, "NaN"]]},
           {"metric": {"ip": "10.1.2.3", "GpuIndex": "0"}, "values": [[100, "40.12345"]]}]
    get, calls = _fake(res)
    out = jm.query("j1", "gpu_util", 30, get, now=1000)
    assert [s["name"] for s in out["series"]] == ["2.3 · GPU 0", "2.3 · GPU 1"]
    assert out["series"][0]["points"] == [[100, 40.123]] and out["series"][1]["points"] == [[100, 50.0]]
    assert "/proxy/uid/P1/" in calls[1] and out["step"] == 15
    jm.query("j1", "cpu", 30, get, now=1000)
    assert calls.count("/api/datasources") == 1


def test_not_up_yet_gives_a_message():
    jm._UID.clear()
    get, _ = _fake([], ds_status=502)
    assert "not up yet" in jm.query("j2", "gpu_mem", 30, get)["error"]


def test_catalogue_has_defaults():
    keys = {c["key"] for c in jm.catalogue() if c["default"]}
    assert {"gpu_util", "gpu_mem"} <= keys


def test_a_series_without_a_node_is_all_nodes():
    assert jm._series_name({}) == "All nodes"
