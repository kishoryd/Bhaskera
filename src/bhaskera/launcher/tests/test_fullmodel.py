"""Runs that trained every weight can be used like the others; pipeline checkpoints and stacked experts can be exported."""
from __future__ import annotations

import json
import os
import shutil

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from bhaskera.launcher import evaluate, export, fullmodel, hub_state, register  # noqa: E402

RUN = "c" * 32
QUIET = dict(progress=lambda *_: None)


def _save(state, folder, step):
    import torch.distributed.checkpoint as dcp
    ck = folder / f"step_{step:07d}"
    dcp.save({"model": state}, storage_writer=dcp.FileSystemWriter(str(ck / "model")), no_dist=True)
    (ck / "meta.json").write_text(json.dumps({"step": step}))
    (ck / ".complete").write_text("")
    return ck


def _llama(folder, tie=False):
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                                                               num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=tie)).to(torch.bfloat16)
    m.save_pretrained(folder)
    return m


@pytest.fixture
def world(tmp_path):
    base = tmp_path / "base"
    m = _llama(base)
    ck = tmp_path / "checkpoints" / "mine"
    states = {}
    for step in (10, 20):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.125)
        states[step] = {k: v.clone() for k, v in m.state_dict().items()}
        _save(states[step], ck, step)
    run = tmp_path / "store" / "1" / RUN
    for d in ("params", "tags", "artifacts", "metrics"):
        (run / d).mkdir(parents=True)
    (run / "meta.yaml").write_text(f"run_id: {RUN}\nrun_name: my model\nstatus: 3\nstart_time: 1000\nend_time: 2000\nartifact_uri: file://{run}/artifacts\n"
                                   f"experiment_id: '1'\nlifecycle_stage: active\nuser_id: u\nrun_uuid: {RUN}\nsource_type: 4\nsource_name: ''\nentry_point_name: ''\nsource_version: ''\ntags: []\n")
    (tmp_path / "store" / "1" / "meta.yaml").write_text(f"experiment_id: '1'\nname: bhaskera\nartifact_location: file://{tmp_path}/store/1\nlifecycle_stage: active\n")
    (run / "params" / "model.name").write_text(str(base))
    (run / "params" / "lora.enabled").write_text("False")
    (run / "tags" / "framework").write_text("bhaskera")
    (run / "tags" / "checkpoint_dir").write_text(str(ck))
    return tmp_path, base, ck, run, states


def test_the_newest_checkpoint_becomes_the_model_once(world):
    tmp, base, ck, run, states = world
    model, adapter = evaluate.from_run(tmp / "store", RUN)
    assert adapter is None and model == str(ck / "my-model-step20") and fullmodel.original(model) == str(base)
    got = transformers.LlamaForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).state_dict()
    assert all(torch.equal(got[k], v) for k, v in states[20].items())
    shutil.rmtree(ck / "step_0000020")                                 # the folder is enough afterwards
    assert evaluate.from_run(tmp / "store", RUN)[0] == model
    first = fullmodel.folder(run, 10, **QUIET)
    got = transformers.LlamaForCausalLM.from_pretrained(first, torch_dtype=torch.bfloat16).state_dict()
    assert first.endswith("-step10") and all(torch.equal(got[k], v) for k, v in states[10].items())
    assert not [p.name for p in ck.iterdir() if p.name.startswith(".")]


def test_the_folder_training_wrote_is_reused(world):
    tmp, base, ck, run, _ = world
    (run / "params" / "checkpoint.export_hf_dir").write_text("None")
    export.export_full(str(ck / "step_0000020"), base, ck / "hf_final", **QUIET)                 # checkpoint.export_hf
    assert evaluate.from_run(tmp / "store", RUN) == (str(ck / "hf_final"), None)
    assert fullmodel.folder(run, 10, **QUIET).endswith("-step10")


def test_reasons_when_there_is_no_model(world):
    tmp, base, ck, run, _ = world
    with pytest.raises(fullmodel.FullModelError, match="has steps 10, 20"):
        fullmodel.folder(run, 15, **QUIET)
    for n in (10, 20):
        shutil.rmtree(ck / f"step_00000{n}")
    with pytest.raises(evaluate.EvalError, match="not in .* any more"):
        evaluate.from_run(tmp / "store", RUN)
    (run / "params" / "lora.enabled").write_text("True")
    with pytest.raises(evaluate.EvalError, match="no stored adapter"):
        evaluate.from_run(tmp / "store", RUN)


def test_a_relative_folder_is_seen_from_the_run_folder(world, monkeypatch):
    tmp, _, ck, run, _ = world
    (run / "tags" / "checkpoint_dir").unlink()
    (run / "params" / "checkpoint.save_dir").write_text("checkpoints/mine")
    monkeypatch.setattr("bhaskera.paths.run_folder", lambda *a: tmp)
    assert fullmodel.save_dir(run) == str(ck) and fullmodel.steps(run) == [10, 20]


def test_page_lists_it_and_the_registry_takes_it(world, monkeypatch):
    pytest.importorskip("mlflow")
    tmp, _, ck, run, _ = world
    (tmp / "here").mkdir()
    monkeypatch.chdir(tmp / "here")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    row = hub_state.recent_runs(tmp / "store")[0]
    assert row["has_model"] and not row["has_adapter"]
    c = register.make_client(str(tmp / "store"))
    assert register.add(c, RUN, "mine", "best")["version"] == "1"
    v = c.get_model_version("mine", "1")
    assert v.tags["format"] == "full-model" and v.source.endswith("step_0000020") and register.resolve(c, "mine@best") == RUN
    assert evaluate.from_run(tmp / "store", "mine@best")[0].endswith("-step20")
    assert not (tmp / "here" / "mlflow.db").exists() and "MLFLOW_TRACKING_URI" not in os.environ


@pytest.mark.parametrize("action", ["merge", "full"])
def test_export_command_takes_the_run(world, action, capsys):
    tmp, base, _, _, states = world
    assert export.main([action, "--run", RUN, "--store", str(tmp / "store"), "--out", str(tmp / "out")]) == 0
    got = transformers.LlamaForCausalLM.from_pretrained(tmp / "out", torch_dtype=torch.bfloat16).state_dict()
    assert torch.equal(got["lm_head.weight"], states[20]["lm_head.weight"]) and json.loads((tmp / "out" / "export_info.json").read_text())["run"] == RUN


def test_benchmark_compares_the_two_folders(monkeypatch):
    seen = []

    def run_on(m, a, side="base", skip_base=False):
        seen.append((m, side))
        return {"model": m, side: {"arc": {"metric": "acc", "value": 0.5 if side == "base" else 0.75, "stderr": 0.01}}}
    r = evaluate.evaluate_two(run_on, "/base", "/mine")
    assert seen == [("/base", "base"), ("/mine", "tuned")] and r["comparison"][0]["delta"] == pytest.approx(0.25) and r["model"] == "/base"
    assert "base" not in evaluate.evaluate_two(run_on, "/base", "/mine", skip_base=True)


def test_tied_output_layer_is_fine_and_unknown_weights_are_not(tmp_path):
    m = _llama(tmp_path / "base", tie=True)
    ck = _save(dict(m.state_dict()), tmp_path / "ck", 5)
    export.export_full(str(ck), tmp_path / "base", tmp_path / "out", **QUIET)
    ck = _save({**m.state_dict(), "model.extra.weight": torch.ones(2)}, tmp_path / "ck", 6)
    with pytest.raises(export.ExportError, match="model.extra.weight"):
        export.export_full(str(ck), tmp_path / "base", tmp_path / "out2", **QUIET)


def test_pipeline_checkpoint_gives_the_same_model(tmp_path):
    """The stages' files joined into an adapter answer exactly like the adapter they were cut from."""
    import peft
    import yaml
    from bhaskera.distributed.pipeline import canonical_name
    m = _llama(tmp_path / "base").float()
    pm = peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"]))
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    ck = tmp_path / "ck" / "step_30"
    ck.mkdir(parents=True)
    for stage, layers in enumerate(([0, 1], [2, 3])):          # what trainer/pipeline_loop._save_lora writes
        torch.save({canonical_name(f"layers.{layers.index(i)}.{n}", layers): p.detach() for i in layers
                    for n, p in m.model.layers[i].named_parameters() if "lora_" in n}, ck / f"lora_stage{stage}.pt")
    (ck / ".complete").write_text("")
    (tmp_path / "r.yaml").write_text(yaml.safe_dump({"model": {"name": str(tmp_path / "base")}, "lora": {"r": 4, "alpha": 8}}))
    info = export.export_adapter(str(ck.parent), str(tmp_path / "r.yaml"), str(tmp_path / "adapter"), **QUIET)
    assert info["modules"] == 8 and info["step"] == 30
    ids = torch.tensor([[1, 5, 9, 3]])
    loaded = peft.PeftModel.from_pretrained(transformers.LlamaForCausalLM.from_pretrained(tmp_path / "base", torch_dtype=torch.float32), str(tmp_path / "adapter"))
    with torch.no_grad():
        a, b = pm.eval()(ids).logits, loaded.eval()(ids).logits
    assert (a - b).abs().max() < 0.02 * (a.max() - a.min())
    with pytest.raises(export.ExportError, match="trains an adapter"):
        export.export_full(str(ck.parent), tmp_path / "base", tmp_path / "x", **QUIET)
    (ck / "lora_stage0.pt").unlink()
    with pytest.raises(export.ExportError, match="lacks the file of a stage"):
        export.export_adapter(str(ck), str(tmp_path / "r.yaml"), str(tmp_path / "a2"), **QUIET)


def test_experts_go_back_to_one_file_entry_each(tmp_path):
    cfg = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=8, num_experts=4, num_experts_per_tok=2, max_position_embeddings=64)
    torch.manual_seed(0)
    m = transformers.Qwen3MoeForCausalLM(cfg)
    m.save_pretrained(tmp_path / "base")
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    ck = _save(dict(m.state_dict()), tmp_path / "ck", 5)
    export.export_full(str(ck), tmp_path / "base", tmp_path / "out", **QUIET)
    ids = torch.tensor([[1, 5, 9, 3]])
    with torch.no_grad():
        a = m.eval()(ids).logits
        b = transformers.Qwen3MoeForCausalLM.from_pretrained(tmp_path / "out", torch_dtype=torch.float32).eval()(ids).logits
    assert torch.allclose(a, b, atol=1e-5)
