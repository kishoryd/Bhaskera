"""A cache made by an older version (named from file times) is still found for the same files."""
from __future__ import annotations

import os

from bhaskera.config import _dict_to_config
from bhaskera.data.tokenize import _cache_location


def test_old_cache_is_found_then_new_name_used(tmp_path):
    f = tmp_path / "train.jsonl"
    f.write_text('{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}\n')
    cfg = _dict_to_config({"model": {"name": "/m/Qwen"}, "data": {
        "name": "local", "train_path": str(f), "format": "chatml", "seq_len": 128, "cache_dir": str(tmp_path / "c")}})
    new_path, _, _, src = _cache_location(cfg, "local_train")
    from bhaskera.data.tokenize import _cache_version_hash, _source_signature
    legacy = _source_signature(cfg, "local_train", legacy=True)
    old_path = os.path.join(cfg.data.cache_dir, "local_train_" + _cache_version_hash(
        "/m/Qwen", 128, "local_train", "chatml", {"answers_only": True}, legacy))
    assert legacy and src and legacy != src and old_path != new_path
    os.makedirs(old_path)
    open(os.path.join(old_path, "metadata.json"), "w").write("{}")
    got, _, _, got_src = _cache_location(cfg, "local_train")
    assert got == old_path and got_src == legacy
    os.makedirs(new_path)
    open(os.path.join(new_path, "metadata.json"), "w").write("{}")
    assert _cache_location(cfg, "local_train")[0] == new_path              # the new name wins once it exists
