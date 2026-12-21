"""export --all: every completed checkpoint into <out>/step_N; checkpoint.export_hf at the end of training."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

import pytest

from bhaskera.launcher import export as ex


def _ckpts(tmp_path, steps=(5, 10, 15), incomplete=(20,)):
    d = tmp_path / "ck"
    for s in steps + incomplete:
        (d / f"step_{s:07d}").mkdir(parents=True)
        if s in steps:
            (d / f"step_{s:07d}" / ".complete").write_text("")
    (d / "adapter").mkdir()
    return d


def test_all_exports_every_completed_checkpoint(tmp_path, monkeypatch, capsys):
    d = _ckpts(tmp_path)
    calls = []
    monkeypatch.setattr(ex, "export_adapter", lambda ck, cfg, out, **k: calls.append((os.path.basename(ck), out)) or
                        {"tensors": 1, "parameters": 1, "modules": 1, "step": 0})
    assert ex.main(["adapter", "--checkpoint", str(d), "--config", "x.yaml", "--out", str(tmp_path / "o"), "--all"]) == 0
    assert [c[0] for c in calls] == ["step_0000005", "step_0000010", "step_0000015"]
    assert calls[1][1] == str(tmp_path / "o" / "step_0000010")
    calls.clear()
    assert ex.main(["adapter", "--checkpoint", str(d), "--config", "x.yaml", "--out", str(tmp_path / "o")]) == 0
    assert calls == [(d.name, str(tmp_path / "o"))]                       # without --all: the folder as given (newest inside)
    assert ex.main(["adapter", "--checkpoint", str(d / "step_0000005"), "--config", "x", "--out", "o", "--all"]) == 1
    assert "not one step_N folder" in capsys.readouterr().out


def test_full_all(tmp_path, monkeypatch):
    d = _ckpts(tmp_path, steps=(3,), incomplete=())
    seen = []
    monkeypatch.setattr(ex, "export_full", lambda ck, model, out, **k: seen.append((ck, model, out)) or
                        {"from_checkpoint": 1, "from_base": 2})
    assert ex.main(["full", "--checkpoint", str(d), "--model", "/base", "--out", str(tmp_path / "o"), "--all"]) == 0
    assert seen == [(str(d / "step_0000003"), "/base", str(tmp_path / "o" / "step_0000003"))]


def test_export_hf_at_end(tmp_path, monkeypatch):
    pytest.importorskip("ray")
    from bhaskera.launcher import train
    d = _ckpts(tmp_path)
    done = {}
    def fake_adapter(ck, cfg, out, **k):
        done["adapter"] = (ck, out)

    def fake_merge(base, adapter, out, **k):
        done["merge"] = (base, adapter, out)
        return {"merged_weights": 3}
    monkeypatch.setattr(ex, "export_adapter", fake_adapter)
    monkeypatch.setattr(ex, "merge", fake_merge)
    cfg = NS(lora=NS(enabled=True), model=NS(name="/base"),
             checkpoint=NS(save_dir=str(d), export_hf_dir=None))
    out = train.export_hf_at_end(cfg, "run.yaml", progress=lambda *_: None)
    assert out == str(d / "hf_final")
    assert done["adapter"] == (str(d), str(d / "adapter_final"))          # no saved PEFT adapter: taken from the checkpoint
    assert done["merge"] == ("/base", str(d / "adapter_final"), str(d / "hf_final"))
    (d / "adapter" / "adapter_config.json").write_text("{}")
    done.clear()
    train.export_hf_at_end(cfg, "run.yaml", progress=lambda *_: None)
    assert "adapter" not in done and done["merge"][1] == str(d / "adapter")
    monkeypatch.setattr(ex, "merge", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    assert train.export_hf_at_end(cfg, "run.yaml", progress=lambda *_: None) is None   # never fails the run
