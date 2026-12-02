"""Held-out scoring for models that read pictures, video or audio (launcher/mm_eval.py)."""
import base64
import json
from pathlib import Path

import pytest

from bhaskera.launcher import mm_eval as me


def test_scores_follow_the_usual_definitions():
    assert me.normalize("The Answer is: 42.") == "answer is 42"
    assert me.relaxed("41.5", "42") == 1.0 and me.relaxed("39", "42") == 0.0 and me.relaxed("Red", "red.") == 1.0
    assert me.anls("hello world", "hello word") > 0.9 and me.anls("abc", "xyz") == 0.0
    assert me.token_f1("a red square", "red square moves") == pytest.approx(0.8)
    assert me.wer("the cat sat", "the cat sat down") == pytest.approx(0.25)
    assert set(me.scores("x", "y", transcription=True)) == {"wer"}
    assert set(me.scores("x", "y", transcription=False)) == {"exact_match", "relaxed", "anls", "token_f1"}


def test_summary_has_a_standard_error():
    s = me.summarize("val", [{"exact_match": 1.0}, {"exact_match": 0.0}, {"exact_match": 1.0}, {"exact_match": 1.0}])
    e = s["val:exact_match"]
    assert e["value"] == 0.75 and e["n"] == 4 and e["stderr"] == pytest.approx(0.25)


def _png(path):
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    return path


def test_rows_of_each_layout_become_questions_with_files(tmp_path):
    _png(tmp_path / "a.png")
    msgs, ref, tr = me.example({"image": "a.png", "question": "What colour?", "answer": "red"}, "vqa", {}, tmp_path)
    part = msgs[-1]["content"][0]
    assert part["type"] == "image" and base64.b64decode(part["data"]).startswith(b"\x89PNG") and ref == "red" and not tr
    (tmp_path / "s.wav").write_bytes(b"RIFF0000WAVE")
    _, ref, tr = me.example({"audio": str(tmp_path / "s.wav"), "text": "hello there"}, "transcription", {}, tmp_path)
    assert ref == "hello there" and tr
    said = {"messages": [{"role": "user", "content": [{"type": "audio", "audio": str(tmp_path / "s.wav")}, {"type": "text", "text": "Transcribe this audio."}]},
                         {"role": "assistant", "content": "hello"}]}
    assert me.example(said, None, {}, tmp_path)[2], "a chat row that asks for a transcript is scored by word error rate"
    chat = {"messages": [{"role": "user", "content": [{"type": "image", "image": "a.png"}, {"type": "text", "text": "Q1"}]},
                         {"role": "assistant", "content": [{"type": "text", "text": "A1"}]},
                         {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]}
    msgs, ref, _ = me.example(chat, None, {}, tmp_path)
    assert ref == "A2" and len(msgs) == 3, "only the last answer is scored; earlier turns are context"
    with pytest.raises(me.MediaEvalError, match="no assistant"):
        me.example({"messages": [{"role": "user", "content": "hi"}]}, None, {}, tmp_path)


class _Host:
    """Answers 'red' with the adapter and 'blue' without it."""
    media = ["image"]

    def generate(self, req):
        yield "red" if req["use_adapter"] else "blue"


def test_base_and_tuned_are_compared(tmp_path):
    _png(tmp_path / "a.png")
    rows = [{"image": "a.png", "question": "colour?", "answer": "red"}] * 6
    keep = []
    r = me.evaluate(_Host(), rows, name="val", fmt="vqa", opts={}, base_dir=tmp_path, has_adapter=True, keep=keep)
    em = next(c for c in r["comparison"] if c["metric"] == "exact_match")
    assert em["base"] == 0.0 and em["tuned"] == 1.0 and em["verdict"] in ("better", "no clear change")
    assert len(keep) == 12 and {k["side"] for k in keep} == {"base", "tuned"}


def test_the_command_writes_results_and_answers(tmp_path, monkeypatch):
    from bhaskera.launcher import evaluate as ev, serve
    _png(tmp_path / "a.png")
    data = tmp_path / "val.jsonl"
    data.write_text("\n".join(json.dumps({"image": "a.png", "question": "c?", "answer": "red"}) for _ in range(3)))
    monkeypatch.setattr(serve, "ModelHost", lambda model, adapter: _Host())
    out = tmp_path / "res.json"
    assert ev.main(["media", "--model", "/m", "--adapter", "/a", "--data", str(data), "--format", "vqa", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["examples"] == 3 and res["tuned"]["val:exact_match"]["value"] == 1.0
    assert out.with_suffix(".answers.jsonl").read_text().count("\n") == 6
