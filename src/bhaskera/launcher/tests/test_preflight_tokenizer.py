"""The tokenizer check reads tokenizer.json without importing transformers (it took about 20 s of the 22 s the page's check took)."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

from bhaskera.launcher import preflight

tokenizers = pytest.importorskip("tokenizers")


def _folder(tmp_path):
    from tokenizers import Tokenizer, models
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tok.add_special_tokens(["<|end|>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    return tmp_path


def _run(path, remote=False):
    rep = preflight._Report()
    preflight._check_tokenizer(NS(model=NS(name=str(path), trust_remote_code=remote)), rep)
    return rep.rows


def test_a_tokenizer_json_is_read_without_transformers(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)          # any import of transformers would now fail
    rows = _run(_folder(tmp_path))
    assert rows == [("PASS", "tokenizer", "tokenizer.json reads, vocab 4")]


def test_a_broken_tokenizer_json_still_fails(tmp_path, monkeypatch):
    (tmp_path / "tokenizer.json").write_text("{not json")
    monkeypatch.setitem(sys.modules, "transformers", None)
    status, check, _ = _run(tmp_path)[0]
    assert (status, check) == ("FAIL", "tokenizer")


def test_models_with_their_own_code_go_through_transformers(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    status, _, detail = _run(_folder(tmp_path), remote=True)[0]
    assert status == "FAIL" and "tokenizer.json reads" not in detail      # it went to transformers, which this test made unimportable


def test_a_kernel_that_imported_once_is_not_imported_again_until_it_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    key = ["k1"]
    monkeypatch.setattr(preflight, "_kernel_key", lambda *m: key[0])
    calls = []
    probe = lambda: calls.append(1) or "2.7.3"
    assert preflight._kernel_imports("flash_attn", ("flash_attn",), probe) == (True, "2.7.3")
    assert preflight._kernel_imports("flash_attn", ("flash_attn",), probe) == (True, "2.7.3")
    assert len(calls) == 1                                           # remembered
    key[0] = "k2"                                                    # torch or flash-attn reinstalled
    preflight._kernel_imports("flash_attn", ("flash_attn",), probe)
    assert len(calls) == 2


def test_a_kernel_that_fails_is_checked_every_time(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(preflight, "_kernel_key", lambda *m: "k")
    calls = []

    def probe():
        calls.append(1)
        raise ImportError("undefined symbol")
    assert preflight._kernel_imports("flash_attn", ("flash_attn",), probe) == (False, "undefined symbol")
    preflight._kernel_imports("flash_attn", ("flash_attn",), probe)
    assert len(calls) == 2


def test_the_cache_check_does_not_need_ray():
    import subprocess
    code = "import sys, bhaskera.cache_meta; print('ray' in sys.modules, 'pandas' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__('os').environ}).stdout.strip()
    assert out == "False False"
