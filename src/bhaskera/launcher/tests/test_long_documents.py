"""Long documents in chat: the chat server's text limit follows the served model's context length."""
import pytest

from bhaskera.launcher import serve


def ask(text):
    return {"messages": [{"role": "user", "content": text}]}


def test_limit_follows_the_context_length():
    assert serve.text_limit(131072) == 131072 * serve.CHARS_PER_TOKEN
    assert serve.text_limit(None) is None
    assert serve.text_limit(1000) == serve.MAX_CONTENT_CHARS       # never below the old limit
    assert serve.text_limit(10_000_000) == serve.MAX_DOC_CHARS     # never past what one request carries


def test_a_long_document_passes_when_the_model_reads_it():
    doc = "x" * 400_000                                             # about 100k tokens
    msgs = serve.parse_request(ask(doc), max_chars=serve.text_limit(131072))
    assert msgs


def test_too_long_names_the_numbers():
    with pytest.raises(serve.RequestError) as e:
        serve.parse_request(ask("x" * 200_000), max_chars=serve.text_limit(40960))
    assert "about 40,960 tokens" in str(e.value)


def test_the_limit_counts_the_whole_conversation():
    half = "x" * 90_000
    body = {"messages": [{"role": "user", "content": half}, {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": half}]}
    with pytest.raises(serve.RequestError):
        serve.parse_request(body, max_chars=serve.text_limit(40960))


def test_without_a_context_length_one_message_keeps_the_old_limit():
    with pytest.raises(serve.RequestError):
        serve.parse_request(ask("x" * (serve.MAX_CONTENT_CHARS + 1)))
    assert serve.parse_request(ask("x" * serve.MAX_CONTENT_CHARS))


def write_config(folder, **config):
    import json
    (folder / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], **config}))
    return str(folder)


def test_longer_than_trained_turns_on_yarn(tmp_path):
    import json
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=32768, rope_theta=1000000)
    cmd = serve_vllm.build_command("py", model, None, 1, max_model_len=131072)
    over = json.loads(cmd[cmd.index("--hf-overrides") + 1])
    assert over["max_position_embeddings"] == 131072
    assert over["rope_parameters"] == {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
                                       "rope_theta": 1000000.0}


def test_within_the_trained_length_nothing_changes(tmp_path):
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=40960, rope_theta=1000000)
    assert "--hf-overrides" not in serve_vllm.build_command("py", model, None, 1, max_model_len=40960)
    assert "--hf-overrides" not in serve_vllm.build_command("py", model, None, 1, max_model_len=serve_vllm.AUTO_LEN)


def test_an_already_stretched_model_is_left_alone(tmp_path):
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=32768, rope_theta=1e6,
                         rope_scaling={"rope_type": "yarn", "factor": 4.0})
    assert "--hf-overrides" not in serve_vllm.build_command("py", model, None, 1, max_model_len=131072)


def test_too_far_says_how_far(tmp_path):
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=32768, rope_theta=1e6)
    with pytest.raises(serve_vllm.VllmError, match="at most 131072"):
        serve_vllm.build_command("py", model, None, 1, max_model_len=262144)


SARVAM_ROPE = {"rope_type": "deepseek_yarn", "type": "deepseek_yarn", "factor": 40.0, "mscale": 1.0, "mscale_all_dim": 1.0,
               "original_max_position_embeddings": 4096, "rope_theta": 10000.0}


def test_a_deepseek_yarn_rope_is_passed_as_yarn(tmp_path):
    import json
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=163840, rope_parameters=SARVAM_ROPE)
    cmd = serve_vllm.build_command("py", model, None, 1, max_model_len=8192)
    rope = json.loads(cmd[cmd.index("--hf-overrides") + 1])["rope_parameters"]
    assert rope["rope_type"] == rope["type"] == "yarn"
    assert rope["factor"] == 40.0 and rope["mscale_all_dim"] == 1.0      # the rest is kept as the checkpoint has it


def test_own_overrides_win(tmp_path):
    from bhaskera.launcher import serve_vllm
    model = write_config(tmp_path, max_position_embeddings=163840, rope_parameters=SARVAM_ROPE)
    cmd = serve_vllm.build_command("py", model, None, 1, extra=["--hf-overrides", "{}"])
    assert cmd.count("--hf-overrides") == 1
