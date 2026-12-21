import json

from bhaskera.launcher import preflight


def test_own_tokenizer_code_is_told_from_auto_map(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    assert preflight._own_tokenizer_code(str(tmp_path)) is False
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["tok.MyTok", None]}}))
    assert preflight._own_tokenizer_code(str(tmp_path)) is True
    assert preflight._own_tokenizer_code(str(tmp_path / "missing")) is True


def test_tokenizer_key_changes_with_the_files(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    k1 = preflight._tokenizer_key(str(tmp_path))
    (tmp_path / "tokenizer.json").write_text('{"x": 1}')
    assert k1 and preflight._tokenizer_key(str(tmp_path)) != k1
