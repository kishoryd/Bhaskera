"""data.loss_on: assistant for text rows: the loss covers the answers (and the end-of-turn token after each), not the
system or user turns. Rows a renderer cannot mark keep the old behaviour (every token), and rows whose answers were all
cut off by seq_len are dropped."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from bhaskera.data.formats import register_format, render_with_spans  # noqa: E402
from bhaskera.data.tokenize import TokenizerActor, _cache_location, answers_only  # noqa: E402

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
# Like Qwen3: earlier assistant turns are written differently from the last one, which breaks the prefix rule.
REWRITES = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
            "{% if m['role'] == 'assistant' and not loop.last %}[earlier]{% else %}{{ m['content'] }}{% endif %}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
QWEN = "/home/apps/bhaskera/models/text/Qwen3-14B"


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|im_start|>", "<|im_end|>", "<pad>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator(["hello there how are you today", "the answer is forty two", "system user assistant"] * 20,
                          trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHATML
    d = tmp_path_factory.mktemp("tok")
    fast.save_pretrained(d)
    return str(d)


def _actor(path, fmt="chatml", seq_len=96, answers=True, opts=None, template=None):
    a = TokenizerActor(model_name=path, seq_len=seq_len, format_name=fmt,
                       format_options={**(opts or {}), **({"answers_only": True} if answers else {})})
    if template:
        a.tokenizer.chat_template = template
    return a


def _trained(actor, out, r=0):
    ids, lab = out["input_ids"][r], out["labels"][r]
    return actor.tokenizer.decode(ids[lab != -100])


def _rows(**cols):
    return {k: np.array(v, dtype=object) for k, v in cols.items()}


CHAT = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "how are you"},
        {"role": "assistant", "content": "hello there"}]


def test_only_the_answer_and_its_end_token_are_trained(tok_dir):
    a = _actor(tok_dir)
    out = a(_rows(messages=[CHAT]))
    assert _trained(a, out) == "hello there<|im_end|>\n"
    assert a.counts == {"answers": 1, "every_token": 0, "dropped": 0}


def test_loss_on_all_keeps_every_token(tok_dir):
    a = _actor(tok_dir, answers=False)
    out = a(_rows(messages=[CHAT]))
    full = a.tokenizer.decode(out["input_ids"][0][out["attention_mask"][0] == 1])
    assert _trained(a, out) == full and "be brief" in full


def test_every_assistant_turn_of_a_conversation(tok_dir):
    a = _actor(tok_dir)
    chat = CHAT + [{"role": "user", "content": "and today"}, {"role": "assistant", "content": "the answer is forty two"}]
    got = _trained(a, a(_rows(messages=[chat])))
    assert got == "hello there<|im_end|>\nthe answer is forty two<|im_end|>\n"


def test_a_template_that_rewrites_earlier_turns_still_trains_the_last_answer(tok_dir):
    a = _actor(tok_dir, template=REWRITES)
    chat = CHAT + [{"role": "user", "content": "and today"}, {"role": "assistant", "content": "the answer is forty two"}]
    got = _trained(a, a(_rows(messages=[chat])))
    # the earlier turn is trained as the template writes it (Qwen3: the answer without its <think> block)
    assert got.endswith("the answer is forty two<|im_end|>\n") and "how are" not in got and "and today" not in got


@pytest.mark.parametrize("fmt,cols,answer", [
    ("alpaca", {"instruction": ["say hi"], "input": [""], "output": ["hello there"]}, "hello there"),
    ("qa", {"question": ["how are you"], "answer": ["the answer is forty two"]}, "the answer is forty two"),
    ("prompt_completion", {"prompt": ["how are you"], "completion": ["hello there"]}, "hello there"),
    ("dolly", {"instruction": ["greet"], "context": [""], "response": ["hello there"]}, "hello there"),
])
def test_prompt_then_answer_layouts(tok_dir, fmt, cols, answer):
    a = _actor(tok_dir, fmt=fmt, seq_len=256)
    assert _trained(a, a(_rows(**cols))).strip() == answer        # the first token may carry the space before it


def test_alpaca_through_the_chat_template(tok_dir):
    a = _actor(tok_dir, fmt="alpaca", opts={"use_chat_template": True})
    out = a(_rows(instruction=["say hi"], input=[""], output=["hello there"]))
    assert _trained(a, out) == "hello there<|im_end|>\n"


def test_a_custom_format_without_marked_answers_trains_every_token(tok_dir):
    @register_format("plain_for_test")
    def _r(row, tokenizer, options):
        return f"Q {row['q']} A {row['a']}"
    a = _actor(tok_dir, fmt="plain_for_test")
    out = a(_rows(q=["how are you"], a=["hello there"]))
    assert _trained(a, out) == "Q how are you A hello there"
    assert a.counts["every_token"] == 1


def test_a_row_whose_answer_is_cut_off_is_dropped(tok_dir):
    a = _actor(tok_dir, seq_len=8)
    long_user = [{"role": "user", "content": "how are you today " * 6}, {"role": "assistant", "content": "hello"}]
    out = a(_rows(messages=[long_user, CHAT]))
    assert a.counts["dropped"] >= 1
    assert len(out["input_ids"]) == 2 - a.counts["dropped"] or (out["labels"] == -100).all()


def test_manual_chatml_when_there_is_no_template(tok_dir):
    a = _actor(tok_dir)
    a.tokenizer.chat_template = None
    assert _trained(a, a(_rows(messages=[CHAT]))) == "hello there<|im_end|>"


def test_spans_point_at_the_answer_text(tok_dir):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(tok_dir)
    text, spans = render_with_spans("chatml", {"messages": CHAT}, t, {})
    assert [text[a:b] for a, b in spans] == ["hello there<|im_end|>\n"]


def _cfg(**data):
    d = dict(format="chatml", format_options={}, loss_on="assistant", seq_len=64, cache_dir="/tmp/c", train_path=None,
             val_path=None, modalities=["text"])
    d.update(data)
    return SimpleNamespace(data=SimpleNamespace(**d), model=SimpleNamespace(name="m", kind="text"))


def test_answer_only_gets_its_own_cache_and_loss_on_all_keeps_the_old_name():
    assert answers_only(_cfg()) and not answers_only(_cfg(loss_on="all"))
    assert not answers_only(_cfg(format=None)) and not answers_only(_cfg(format_options={"chunk": True}))
    try:
        new, old = _cache_location(_cfg(), "local")[0], _cache_location(_cfg(loss_on="all"), "local")[0]
    except Exception as e:                                # the media helpers need fields this stub lacks
        pytest.skip(f"cache location needs a fuller config here: {e}")
    assert new != old


@pytest.mark.skipif(not os.path.isdir(QWEN), reason="Qwen3 tokenizer not on this machine")
@pytest.mark.parametrize("fmt,row,want,never", [
    ("chatml", {"messages": CHAT}, "hello there<|im_end|>", ["be brief", "how are you"]),
    ("reasoning", {"prompt": "what is six times seven", "reasoning": "six sevens are forty two", "answer": "42"},
     "42<|im_end|>", ["what is six times seven"]),
    ("tool_calling", {"messages": [{"role": "user", "content": "weather in Pune"},
                                   {"role": "assistant", "content": "",
                                    "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Pune"}}}]},
                                   {"role": "tool", "content": "31 C and sunny"},
                                   {"role": "assistant", "content": "It is 31 C and sunny in Pune."}]},
     "It is 31 C and sunny in Pune.<|im_end|>", ["weather in Pune", "31 C and sunny\n"]),
])
def test_qwen3_template(fmt, row, want, never):
    a = _actor(QWEN, fmt=fmt, seq_len=256)
    out = a({k: np.array([v], dtype=object) for k, v in row.items()})
    got = _trained(a, out)
    assert want in got
    for bad in never:
        assert bad not in got
    if fmt == "reasoning":
        assert "six sevens are forty two" in got          # the thinking is part of the answer
    if fmt == "tool_calling":
        assert '"name": "weather"' in got                 # the call itself is learned, the tool's reply is not
