"""Multimodal row layouts: every one becomes chat messages with media parts, in the same form the tokenizer already reads."""
from __future__ import annotations

import json

import pytest

from bhaskera.data import mm_formats as mf


def kinds(messages):
    return [(m["role"], [p["type"] for p in m["content"]]) for m in messages]


def test_chatml_passes_through_and_can_be_renamed():
    msgs = [{"role": "user", "content": [{"type": "image", "image": "a.png"}]}]
    assert mf.row_to_messages({"messages": msgs}, "chatml") == msgs
    assert mf.row_to_messages({"chat": msgs}, None, {"messages_field": "chat"}) == msgs
    with pytest.raises(mf.FormatError, match="no 'messages'"):
        mf.row_to_messages({"x": 1}, "chatml")


def test_llava_markers_place_the_files():
    row = {"image": "a.png", "conversations": [{"from": "human", "value": "<image>\nWhat is this?"}, {"from": "gpt", "value": "A cat."},
                                              {"from": "human", "value": "Colour?"}, {"from": "gpt", "value": "Grey."}]}
    msgs = mf.row_to_messages(row, "llava")
    assert kinds(msgs) == [("user", ["image", "text"]), ("assistant", ["text"]), ("user", ["text"]), ("assistant", ["text"])]
    assert msgs[0]["content"][0] == {"type": "image", "image": "a.png"} and msgs[0]["content"][1]["text"] == "What is this?"
    # text before the marker, two files, and a file without any marker
    two = {"images": ["1.png", "2.png"], "conversations": [{"from": "human", "value": "Compare <image> with <image> please"}, {"from": "gpt", "value": "Same."}]}
    parts = mf.row_to_messages(two, "llava")[0]["content"]
    assert [p["type"] for p in parts] == ["text", "image", "text", "image", "text"] and parts[1]["image"] == "1.png" and parts[3]["image"] == "2.png"
    nomark = {"video": "v.mp4", "conversations": [{"from": "human", "value": "What happens?"}, {"from": "gpt", "value": "A dog runs."}]}
    assert kinds(mf.row_to_messages(nomark, "llava"))[0] == ("user", ["video", "text"])
    with pytest.raises(mf.FormatError, match="speaker"):
        mf.row_to_messages({"image": "a", "conversations": [{"from": "alien", "value": "x"}]}, "llava")
    with pytest.raises(mf.FormatError, match="conversations"):
        mf.row_to_messages({"image": "a"}, "llava")


def test_caption_vqa_and_transcription():
    cap = mf.row_to_messages({"image": "a.png", "caption": "a green dragon"}, "caption")
    assert kinds(cap) == [("user", ["image", "text"]), ("assistant", ["text"])] and cap[0]["content"][1]["text"] == "Describe this image."
    assert cap[1]["content"][0]["text"] == "a green dragon"
    custom = mf.row_to_messages({"video": "v.mp4", "text": "x"}, "caption", {"prompt": "Summarise.", "system": "Be brief."})
    assert custom[0]["role"] == "system" and custom[1]["content"][1]["text"] == "Summarise."
    vqa = mf.row_to_messages({"image": "a.png", "question": "How many?", "answer": "Two", "context": "A zoo photo."}, "vqa")
    assert vqa[0]["content"][1]["text"] == "A zoo photo.\n\nHow many?" and vqa[1]["content"][0]["text"] == "Two"
    renamed = mf.row_to_messages({"pic": "a.png", "q": "Why?", "a": "Because"}, "vqa", {"image_field": "pic", "question_field": "q", "answer_field": "a"})
    assert renamed[1]["content"][0]["text"] == "Because" and renamed[0]["content"][0] == {"type": "image", "image": "a.png"}
    asr = mf.row_to_messages({"audio": "s.wav", "sentence": "hello world"}, "transcription")
    assert asr[0]["content"][1]["text"] == "Transcribe the audio." and asr[1]["content"][0]["text"] == "hello world"
    with pytest.raises(mf.FormatError, match="audio file"):
        mf.row_to_messages({"image": "a.png", "text": "x"}, "transcription")
    with pytest.raises(mf.FormatError, match="no media"):
        mf.row_to_messages({"caption": "x"}, "caption")
    with pytest.raises(mf.FormatError, match="no answer"):
        mf.row_to_messages({"image": "a.png", "question": "q"}, "vqa")


def test_media_columns_from_csv_and_numpy():
    import numpy as np
    row = {"images": json.dumps(["1.png", "2.png"]), "caption": np.str_("two things")}               # a CSV cell holds the list as JSON text
    parts = mf.row_to_messages(row, "caption")[0]["content"]
    assert [p["type"] for p in parts] == ["image", "image", "text"]
    both = {"image": "a.png", "audio": "a.wav", "caption": "talking dog"}
    assert [p["type"] for p in mf.row_to_messages(both, "caption")[0]["content"]] == ["image", "audio", "text"]
    assert mf.batch_rows({"a": np.array([1, 2]), "b": np.array(["x", "y"])})[1] == {"a": 2, "b": "y"}
    assert mf.batch_rows({}) == []


def test_openai_style_parts():
    row = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/data/a.png"}}, {"type": "text", "text": "What?"}]},
                        {"role": "assistant", "content": "A cat."}]}
    msgs = mf.row_to_messages(row, "openai")
    assert msgs[0]["content"][0] == {"type": "image", "image": "/data/a.png"} and msgs[1]["content"] == [{"type": "text", "text": "A cat."}]
    vid = {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": "v.mp4"}]}]}
    assert mf.row_to_messages(vid, "openai")[0]["content"][0] == {"type": "video", "video": "v.mp4"}
    with pytest.raises(mf.FormatError, match="data: URLs"):
        mf.row_to_messages({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}, "openai")
    with pytest.raises(mf.FormatError, match="not text, image_url"):
        mf.row_to_messages({"messages": [{"role": "user", "content": [{"type": "tool_use"}]}]}, "openai")


def test_unknown_format_and_the_tokenizer_still_reads_the_result():
    with pytest.raises(mf.FormatError, match="unknown multimodal format"):
        mf.row_to_messages({"image": "a.png"}, "banana")
    pytest.importorskip("numpy")
    from bhaskera.data import multimodal as mm
    msgs, media = mm.normalize_messages(mf.row_to_messages({"image": "a.png", "caption": "x"}, "caption"), "/root")
    assert media == [{"type": "image", "path": "/root/a.png"}] and msgs[1]["content"][0]["text"] == "x"


def test_dashboard_prepare_data_accepts_the_multimodal_formats(tmp_path):
    from bhaskera.launcher import recipes
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text("{}")
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    form = {"name": "vqa-prep", "model": str(model), "train_path": str(data), "model_kind": "multimodal", "modalities": ["image"], "format": "vqa"}
    _name, text = recipes.tokenize_recipe(form, tmp_path)
    assert "format: vqa" in text and "- image" in text
    with pytest.raises(recipes.RecipeError, match="multimodal model is one of"):
        recipes.tokenize_recipe({**form, "format": "alpaca"}, tmp_path)
    with pytest.raises(recipes.RecipeError, match="data format is one of"):
        recipes.tokenize_recipe({**form, "model_kind": "text", "format": "llava"}, tmp_path)


def test_dashboard_recipe_for_images_sets_the_pixel_budget_and_refuses_no_modality(tmp_path):
    from bhaskera.launcher import recipes
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text("{}")
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    base = {"name": "img", "model": str(model), "train_path": str(data), "model_kind": "multimodal", "format": "caption"}
    _n, text = recipes.tokenize_recipe({**base, "modalities": ["image"]}, tmp_path)
    assert "image_max_pixels: 1048576" in text                                   # full-size images would overflow seq_len and rows would be dropped
    _n, audio = recipes.tokenize_recipe({**base, "modalities": ["audio"], "format": "transcription"}, tmp_path)
    assert "image_max_pixels" not in audio
    with pytest.raises(recipes.RecipeError, match="choose what the data holds"):
        recipes.tokenize_recipe({**base, "modalities": []}, tmp_path)
    _n, default = recipes.tokenize_recipe(base, tmp_path)                       # no modalities given at all: images
    assert "- image" in default


def test_a_multimodal_model_is_refused_by_sglang_only(tmp_path, capsys):
    """vLLM reads pictures, video and audio (serve_vllm); SGLang is text only here and says so before starting."""
    from bhaskera.launcher import serve
    folder = tmp_path / "vl"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"architectures": ["Qwen3VLForConditionalGeneration"], "vision_config": {}}))
    assert serve.main(["--model", str(folder), "--engine", "sglang"]) == 1
    out = capsys.readouterr().out
    assert "takes images, video or audio" in out and "sglang" in out
