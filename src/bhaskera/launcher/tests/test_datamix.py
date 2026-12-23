"""data.mix: shares, order, checks, the recipe form and the command."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402

from bhaskera import config, datamix, dataversions  # noqa: E402
from bhaskera.launcher import data_tools, flow, launch, recipes, preflight  # noqa: E402


def cache(tmp_path, name, rows, tag, seq=4, files=2, model=None, **meta):
    """Rows whose first token says which dataset (tag) and which row they are."""
    d = tmp_path / name
    d.mkdir()
    per = -(-rows // files)
    for f in range(files):
        ids = [[tag * 100000 + i, 1, 2, 3][:seq] for i in range(f * per, min(rows, (f + 1) * per))]
        pq.write_table(pa.table({"input_ids": ids, "attention_mask": [[1] * seq] * len(ids), "labels": ids}), d / f"{f}.parquet", row_group_size=7)
    (d / "metadata.json").write_text(json.dumps({"seq_len": seq, "num_rows": rows, "model_name": model or "", "dataset_name": name, **meta}))
    return str(d)


def epoch(mix, parts, seed=1):
    groups = [datamix.row_groups(e["path"]) for e in mix]
    steps = datamix.plan(mix)
    src = [{"groups": g, "rows": s["rows"], "take": s["take"]} for g, s in zip(groups, steps)]
    out = [datamix.piece(src, k, parts, seed, ["input_ids", "attention_mask", "labels"]) for k in range(parts)]
    return [[r[0] for r in t.column("input_ids").to_pylist()] if t is not None else [] for t in out]


def test_shares_hold_everywhere_and_rows_are_not_lost(tmp_path):
    mix = datamix.entries([{"path": cache(tmp_path, "a", 900, 1), "weight": 1}, {"path": cache(tmp_path, "b", 100, 2), "weight": 1}])
    a, b = datamix.plan(mix)
    assert (a["take"], b["take"]) == (500, 500) and b["times"] == 5
    pieces = epoch(mix, 10)
    assert all(sum(x < 200000 for x in p) == 50 and len(p) == 100 for p in pieces)       # half and half in every piece
    small = [x for p in pieces for x in p if x >= 200000]
    assert sorted(small) == sorted([200000 + i for i in range(100)] * 5)
    large = [x for p in pieces for x in p if x < 200000]
    assert len(set(large)) == 500 and max(large) >= 100840                               # read in part, along its whole length
    assert epoch(mix, 10) == pieces and epoch(mix, 10, seed=2) != pieces


def test_without_weights_every_row_once(tmp_path):
    mix = datamix.entries([cache(tmp_path, "a", 53, 1), cache(tmp_path, "b", 20, 2)])
    got = [x for p in epoch(mix, 7) for x in p]
    assert sorted(got) == [100000 + i for i in range(53)] + [200000 + i for i in range(20)]
    assert "every row once" in datamix.describe(datamix.plan(mix))[0]


@pytest.mark.parametrize("raw,why", [
    ("x", "is a list"), ([{"weight": 1}], "no path"), ([{"path": "/a", "weight": 0}], "above 0"), ([{"path": "/a", "weight": True}], "above 0"),
    ([{"path": "/a", "weight": 1}, {"path": "/b"}], "every dataset a weight"), (["/a", "/a/"], "listed twice"), ([{"path": "/a", "share": 1}], "unknown setting")])
def test_mistakes_are_named(raw, why):
    with pytest.raises(datamix.MixError, match=why):
        datamix.entries(raw)


def test_different_kinds_of_rows_are_refused(tmp_path):
    a = cache(tmp_path, "a", 5, 1)
    b = cache(tmp_path, "b", 5, 2, format_options={"media": {"image_max_pixels": 9}})
    with pytest.raises(datamix.MixError, match="picture"):
        datamix.check_together([a, b])


def test_config_and_flow(tmp_path):
    a, b = cache(tmp_path, "a", 5, 1), cache(tmp_path, "b", 5, 2)
    f = tmp_path / "r.yaml"
    f.write_text(yaml.safe_dump({"model": {"name": "/m"}, "data": {"seq_len": 4, "mix": [{"path": a, "weight": 3}, {"path": b, "weight": 1}]}}))
    cfg = config.load_config(str(f))
    assert cfg.data.mix == [{"path": a, "weight": 3.0}, {"path": b, "weight": 1.0}] and cfg.data.tokenized_path is None
    assert flow.train(f)["data"]["name"] == "a + b" if hasattr(flow, "train") else True
    assert dataversions.run_tags(cfg)["dataset.mix"] == "a 75%, b 25%"
    rep = preflight._Report()
    preflight._check_caches(cfg, rep)
    text = str(vars(rep))
    assert "data.mix" in text and "75.0% of the training" in text and "FAIL" not in text
    f.write_text(yaml.safe_dump({"data": {"tokenized_path": a, "mix": [a, b]}}))
    with pytest.raises(ValueError, match="both set"):
        config.load_config(str(f))


def _form(tmp_path, **kw):
    model = tmp_path / "Tiny"
    if not model.exists():
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "vocab_size": 900000}))
    return {"name": "r", "kind": "text", "method": "ddp", "model": str(model), "steps": 5, **kw}


def test_recipe_form(tmp_path):
    a, b, c = cache(tmp_path, "a", 5, 1), cache(tmp_path, "b", 5, 2), cache(tmp_path, "c", 5, 2, seq=3)
    seq = dict(seq_len=4)
    for p in (a, b):                                                        # the form accepts sequence lengths from 128 up
        m = json.loads((tmp_path / p.rsplit("/", 1)[1] / "metadata.json").read_text())
        (tmp_path / p.rsplit("/", 1)[1] / "metadata.json").write_text(json.dumps({**m, "seq_len": 128}))
    seq = dict(seq_len=128)
    got = recipes.build(_form(tmp_path, train_cache=a, train_weight="70", mix=[{"path": b, "weight": "30"}], **seq), tmp_path)["data"]
    assert got["mix"] == [{"path": a, "weight": 70}, {"path": b, "weight": 30}] and "tokenized_path" not in got
    got = recipes.build(_form(tmp_path, train_cache=a, train_weight="", mix=[{"path": b, "weight": ""}], **seq), tmp_path)["data"]
    assert got["mix"] == [{"path": a}, {"path": b}]
    assert recipes.build(_form(tmp_path, train_cache=a, mix=[], **seq), tmp_path)["data"]["tokenized_path"] == a
    with pytest.raises(recipes.RecipeError, match="same one"):
        recipes.build(_form(tmp_path, train_cache=a, mix=[{"path": c}], **seq), tmp_path)
    with pytest.raises(recipes.RecipeError, match="every dataset a weight"):
        recipes.build(_form(tmp_path, train_cache=a, train_weight="1", mix=[{"path": b}], **seq), tmp_path)


def test_start_is_refused_when_a_dataset_is_gone(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text(yaml.safe_dump({"model": {"name": "/m"}, "data": {"mix": [cache(tmp_path, "a", 5, 1), str(tmp_path / "gone")]}}))
    with pytest.raises(launch.LaunchError, match="gone is not a tokenised folder"):
        launch.Launcher(tmp_path, runs=lambda: [])._check_data(f)


def test_command_prints_the_recipe_lines(tmp_path, capsys):
    a, b = cache(tmp_path, "a", 500, 1), cache(tmp_path, "b", 5, 2)
    assert data_tools.main(["mix", f"{a}=1", f"{b}=1"]) == 0
    out = capsys.readouterr().out
    assert "by heart" in out
    block = yaml.safe_load(out[out.index("data:\n  mix:"):])
    assert datamix.entries(block["data"]["mix"]) == [{"path": a, "weight": 1.0}, {"path": b, "weight": 1.0}]
    assert data_tools.main(["mix", a, str(tmp_path / "no")]) == 1


def test_ray_reads_the_same_rows(tmp_path):
    ray = pytest.importorskip("ray")
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    try:
        from bhaskera.data.registry import build_ray_dataset
        mix = datamix.entries([{"path": cache(tmp_path, "a", 900, 1), "weight": 1}, {"path": cache(tmp_path, "b", 100, 2), "weight": 1}])
        cfg = SimpleNamespace(data=SimpleNamespace(mix=mix, seq_len=4, num_workers=2, loss_on="all", name="local"), model=SimpleNamespace(name=""), training=SimpleNamespace(seed=1))
        ds = build_ray_dataset(cfg, world_size=2)
        shares = []
        for part in ds.split(2, equal=True):
            ids = [int(r["input_ids"][0]) for r in part.take_all()]
            shares.append(sum(i < 200000 for i in ids) / len(ids))
        assert ds.count() == 1000 and all(0.45 < s < 0.55 for s in shares)
    finally:
        ray.shutdown()


def test_a_dataset_found_from_two_folders_is_listed_once(tmp_path, monkeypatch):
    from bhaskera.launcher import recipes
    (tmp_path / "text" / "mine").mkdir(parents=True)
    monkeypatch.setattr(recipes, "cache_info", lambda p: {"path": str(p)})
    assert [c["path"] for c in recipes.find_caches([tmp_path, tmp_path / "text"])] == [str(tmp_path / "text" / "mine")]
