"""Comparing models: a saved checkpoint as the chat server's adapter, the judge's model A / model B, and a multimodal recipe from the
command line getting the same settings as the dashboard's."""
import json
from pathlib import Path

import pytest
import yaml

from bhaskera.launcher import judge, launch, resume, serve
from bhaskera.launcher.tests.test_launch import RUN, Fake, kit, make  # noqa: F401  (kit is a fixture)


def _run_store(tmp_path, steps=(100, 200), lora=True):
    run = tmp_path / "store" / "1" / RUN
    (run / "params").mkdir(parents=True)
    (run / "meta.yaml").write_text("run_name: myrun\nstatus: 3\n")
    save = tmp_path / "ckpt"
    for n in steps:
        (save / f"step_{n:07d}").mkdir(parents=True)
        (save / f"step_{n:07d}" / ".complete").write_text("")
    for k, v in {"checkpoint.save_dir": str(save), "model.name": "/m/base", "lora.r": "8", "lora.alpha": "16", "lora.enabled": str(lora)}.items():
        (run / "params" / k).write_text(v)
    return str(tmp_path / "store"), save


def test_a_checkpoint_is_exported_once_and_named_after_the_run_and_step(tmp_path, monkeypatch):
    store, save = _run_store(tmp_path)
    calls = []
    def fake_export(ckpt, cfg_yaml, out, progress=print):
        calls.append((ckpt, yaml.safe_load(open(cfg_yaml))))
        Path(out).mkdir(parents=True)
        (Path(out) / "adapter_config.json").write_text("{}")
    from bhaskera.launcher import export
    monkeypatch.setattr(export, "export_adapter", fake_export)
    out = serve.checkpoint_adapter(store, RUN, 100, cache=str(tmp_path / "cache"))
    assert Path(out).name == "myrun-step100" and serve.adapter_label(out) == "myrun-step100"
    assert calls[0][0].endswith("step_0000100") and calls[0][1]["lora"]["r"] == 8 and calls[0][1]["model"]["name"] == "/m/base"
    assert serve.checkpoint_adapter(store, RUN, 100, cache=str(tmp_path / "cache")) == out and len(calls) == 1
    with pytest.raises(export.ExportError, match="no complete checkpoint at step 300"):
        serve.checkpoint_adapter(store, RUN, 300, cache=str(tmp_path / "cache"))


def test_a_full_fine_tune_checkpoint_is_not_taken_for_an_adapter(tmp_path):
    store, _ = _run_store(tmp_path, lora=False)
    from bhaskera.launcher import export
    with pytest.raises(export.ExportError, match="a model, not an adapter"):
        serve.checkpoint_adapter(store, RUN, 100, cache=str(tmp_path / "cache"))


def test_the_serve_form_offers_the_saved_steps_and_passes_only_one_of_them(kit, tmp_path, monkeypatch):
    monkeypatch.setattr(resume, "run_record", lambda store, run_id: {"save_dir": "/ck"})
    monkeypatch.setattr(resume, "checkpoint_steps", lambda d: [100, 200])
    fake = Fake()
    m = make(kit, fake)
    assert [r["steps"] for r in m.options()["runs"]] == [[100, 200]]
    m.launch({"action": "start", "kind": "serve", "run": RUN, "hours": 1, "checkpoint": 200})
    argv = fake.calls[-1][0]
    assert argv[argv.index("--checkpoint") + 1] == "200"
    for bad in (300, "x; ls"):
        with pytest.raises(launch.LaunchError):
            m.build({"kind": "serve", "run": RUN, "checkpoint": bad})
    assert "--checkpoint" not in m.build({"kind": "serve", "run": RUN, "checkpoint": ""})[0]


def test_the_judge_calls_two_servers_model_a_and_model_b():
    s = judge.summarise([{"score": 1.0, "first_order": "A", "second_order": "B", "consistent": True, "unreadable": 0}], False, {})
    assert verdict_starts(s) == "tuned model wins 1 against base model"
    s["names"] = ["model A", "model B"]
    assert verdict_starts(s) == "model A wins 1 against model B"


def verdict_starts(s):
    return judge.verdict_text(s).split(",")[0]


def test_judge_accepts_the_new_and_the_old_option_names(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(judge, "load_questions", lambda path, limit: [{"prompt": "q"}])
    def answers(qs, **kw):
        seen.update(kw)
        for q in qs:
            q["tuned"], q["base"] = "a", "b"
        return qs
    monkeypatch.setattr(judge, "get_answers", answers)
    monkeypatch.setattr(judge, "run", lambda qs, j, r, progress: {"rows": [], "summary": {"mode": "pairwise", "win_rate": None, "judge_model": "", "judge_url": ""}})
    out = tmp_path / "o"
    assert judge.main(["run", "--prompts", "q.jsonl", "--a-url", "http://a", "--b-url", "http://b", "--judge-url", "http://j", "--out", str(out)]) == 0
    assert seen["tuned_url"] == "http://a" and seen["base_url"] == "http://b"
    assert json.loads((out / "summary.json").read_text())["names"] == ["model A", "model B"]
    assert judge.main(["run", "--prompts", "q.jsonl", "--tuned-url", "http://a", "--base-url", "http://b", "--judge-url", "http://j", "--out", str(out)]) == 0


def test_a_multimodal_yaml_from_the_command_line_gets_the_dashboard_settings(tmp_path):
    from bhaskera.config import load_config
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "metadata.json").write_text(json.dumps({"seq_len": 1280, "format_options": {"media": {"modalities": ["image", "text"], "image_max_pixels": 1048576}}}))
    y = tmp_path / "r.yaml"
    y.write_text(yaml.safe_dump({"model": {"name": "m"}, "data": {"name": "local", "tokenized_path": str(cache)}}))
    c = load_config(str(y))
    assert c.data.modalities == ["text", "image"] and c.data.image_max_pixels == 1048576 and c.data.seq_len == 1280
    assert c.model.use_liger_kernel is False and c.data.image_workers == 8 and c.data.image_prefetch_batches == 4
    y.write_text(yaml.safe_dump({"model": {"name": "m", "use_liger_kernel": True}, "data": {"name": "local", "tokenized_path": str(cache), "image_max_pixels": 500000, "seq_len": 1280}}))
    c = load_config(str(y))
    assert c.model.use_liger_kernel is True and c.data.image_max_pixels == 500000          # the YAML wins
    y.write_text(yaml.safe_dump({"model": {"name": "m"}, "data": {"name": "local"}}))
    c = load_config(str(y))
    assert c.data.modalities == ["text"] and c.model.use_liger_kernel is True and c.data.image_workers == 4   # text recipes unchanged
