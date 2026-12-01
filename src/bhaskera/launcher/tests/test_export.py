"""export: the merged folder gives the same answers as base + adapter, and the full-fine-tuning checkpoint becomes a model folder."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pytest.importorskip("safetensors")

from bhaskera.launcher import export as ex  # noqa: E402


def _tiny(tmp_path, shards=False):
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    base = tmp_path / "base"
    model.save_pretrained(base, safe_serialization=True, max_shard_size="30KB" if shards else "5GB")
    (base / "tokenizer_config.json").write_text("{}")
    return model, base


def _adapter(model, tmp_path, rslora=False):
    lcfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], use_rslora=rslora)
    pm = peft.get_peft_model(model, lcfg)
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)               # B starts at zero: make the adapter do something
    out = tmp_path / "adapter"
    pm.save_pretrained(out)
    return pm, out


@pytest.mark.parametrize("shards,rslora", [(False, False), (True, True)])
def test_merge_matches_peft(tmp_path, shards, rslora):
    model, base = _tiny(tmp_path, shards)
    pm, adapter = _adapter(model, tmp_path, rslora)
    out = tmp_path / "merged"
    info = ex.merge(base, adapter, out, progress=lambda *_: None)
    assert info["merged_weights"] == 6 and (out / "config.json").exists() and (out / "tokenizer_config.json").exists()
    ids = torch.tensor([[1, 5, 9, 3]])
    with torch.no_grad():
        ref = pm.eval()(ids).logits.float()
        merged = transformers.LlamaForCausalLM.from_pretrained(out, torch_dtype=torch.bfloat16).eval()(ids).logits.float()
    assert (ref - merged).abs().max() < 0.1 * (ref.max() - ref.min()) and ref[0, -1].argmax() == merged[0, -1].argmax()
    if shards:
        assert len(list(out.glob("*.safetensors"))) > 1 and (out / "model.safetensors.index.json").exists()
    assert not any("lora" in k for k in transformers.LlamaForCausalLM.from_pretrained(out).state_dict())


def test_merge_check_and_errors(tmp_path):
    model, base = _tiny(tmp_path)
    pm, adapter = _adapter(model, tmp_path)
    out = tmp_path / "m"
    ex.merge(base, adapter, out, progress=lambda *_: None)
    r = ex.check_merge(base, adapter, out)
    assert r["ok"] and r["same_top_token"]
    with pytest.raises(ex.ExportError, match="new folder"):
        ex.merge(base, adapter, base)
    with pytest.raises(ex.ExportError, match="no adapter_config"):
        ex.merge(base, tmp_path / "nothing", tmp_path / "o2")
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    cfg["use_dora"] = True
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ex.ExportError, match="DoRA"):
        ex.merge(base, adapter, tmp_path / "o3")


def test_wrong_base_model_is_refused(tmp_path):
    model, base = _tiny(tmp_path)
    pm, adapter = _adapter(model, tmp_path)
    other = transformers.LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, tie_word_embeddings=False)
    wrong = tmp_path / "wrong"
    transformers.LlamaForCausalLM(other).to(torch.bfloat16).save_pretrained(wrong)
    with pytest.raises(ex.ExportError, match="wrong base model"):
        ex.merge(wrong, adapter, tmp_path / "o")


def test_cli_with_adapter_folder(tmp_path, capsys):
    model, base = _tiny(tmp_path)
    pm, adapter = _adapter(model, tmp_path)
    assert ex.main(["merge", "--model", str(base), "--adapter", str(adapter), "--out", str(tmp_path / "o")]) == 0
    assert "6 weights merged" in capsys.readouterr().out
    assert ex.main(["merge", "--out", str(tmp_path / "o2")]) == 1


def test_full_checkpoint_becomes_a_model_folder(tmp_path):
    import torch.distributed.checkpoint as dcp
    model, base = _tiny(tmp_path, shards=True)
    tuned = {k: (v.float() + 0.5).to(torch.bfloat16) for k, v in model.state_dict().items() if "layers.0" in k}
    state = {"model": {f"{k}": v for k, v in tuned.items()}}
    ckpt = tmp_path / "ckpt" / "step_0000010"
    (ckpt).mkdir(parents=True)
    dcp.save(state, checkpoint_id=str(ckpt / "model"))
    (ckpt / ".complete").write_text("")
    (ckpt / "meta.json").write_text(json.dumps({"step": 10}))
    out = tmp_path / "full"
    info = ex.export_full(str(tmp_path / "ckpt"), base, out, progress=lambda *_: None, group_bytes=2000)
    assert info["from_checkpoint"] == len(tuned) and info["from_base"] > 0
    got = transformers.LlamaForCausalLM.from_pretrained(out, torch_dtype=torch.bfloat16).state_dict()
    for k, v in tuned.items():
        assert torch.equal(got[k], v)
    for k, v in model.state_dict().items():
        if "layers.0" not in k:
            assert torch.equal(got[k], v), k
    with pytest.raises(ex.ExportError, match="no completed"):
        ex.latest_checkpoint(str(tmp_path / "base"))


def test_merge_from_a_training_run(tmp_path, capsys):
    """--run finds the base model and the stored adapter in the MLflow store, as chat and benchmark do."""
    import shutil
    model, base = _tiny(tmp_path)
    pm, adapter = _adapter(model, tmp_path)
    run = "d" * 32
    store = tmp_path / "store"
    (store / "1" / run / "params").mkdir(parents=True)
    (store / "1" / run / "meta.yaml").write_text("run_id: " + run + "\n")
    (store / "1" / run / "params" / "model.name").write_text(str(base))
    shutil.copytree(adapter, store / "1" / run / "artifacts" / "adapter")
    out = tmp_path / "from_run"
    assert ex.main(["merge", "--run", run, "--store", str(store), "--out", str(out)]) == 0
    assert (out / "model.safetensors").exists() and "6 weights merged" in capsys.readouterr().out
    assert ex.main(["merge", "--run", "e" * 32, "--store", str(store), "--out", str(tmp_path / "x")]) == 1
    assert "no run" in capsys.readouterr().out
