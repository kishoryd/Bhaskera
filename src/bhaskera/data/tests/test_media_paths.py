"""Media files are found again after the data folder moves (bhaskera.media_paths), in tokenising and in training."""
from __future__ import annotations

import json
from types import SimpleNamespace

from bhaskera import media_paths


def _tree(tmp_path):
    root = tmp_path / "multimodal" / "samples"
    (root / "pics" / "images").mkdir(parents=True)
    (root / "pics" / "images" / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "mixed").mkdir()
    return root


def test_find_moved_absolute_and_relative(tmp_path):
    root = _tree(tmp_path)
    want = str(root / "pics" / "images" / "a.png")
    stale = "/old/place/samples/pics/images/a.png"
    assert media_paths.find(want, []) == want                                  # present: unchanged
    assert media_paths.find(stale, [str(root / "pics")]) == want              # next to the data
    assert media_paths.find(stale, [str(root / "mixed")]) == want             # media shared one level up
    assert media_paths.find("images/a.png", [str(root / "pics")]) == want     # relative to the data folder
    assert media_paths.find("/old/nowhere.png", [str(root / "pics")]) == "/old/nowhere.png"   # not found: the row's own path
    assert media_paths.find("https://x/y.png", [str(root)]) == "https://x/y.png"
    # a relative path is looked up in the data folder and, for split layouts (pictures beside _splits/held), up to two
    # folders above it -- never anywhere else
    import os
    top = os.path.dirname(os.path.dirname(str(root)))
    assert all(os.path.normpath(c).startswith(top) for c in media_paths.candidates("x/../a.png", [str(root)]))
    assert media_paths.candidates("x/../a.png", [str(root)])[0] == os.path.join(str(root), "x/../a.png")


def test_find_media_two_folders_deep_after_the_data_moved(tmp_path):
    # data/multimodal-bench moved to data/multimodal/multimodal-bench; its rows still name the old place
    root = tmp_path / "data" / "multimodal" / "multimodal-bench"
    (root / "images" / "vqav2").mkdir(parents=True)
    (root / "images" / "vqav2" / "1.jpg").write_bytes(b"\xff\xd8")
    stale = str(tmp_path / "data" / "multimodal-bench" / "images" / "vqav2" / "1.jpg")
    assert media_paths.find(stale, [str(root)]) == str(root / "images" / "vqav2" / "1.jpg")


def test_search_roots_from_config(tmp_path):
    root = _tree(tmp_path)
    (root / "pics" / "train.jsonl").write_text("")
    d = SimpleNamespace(media_root=None, image_root=None, train_path=str(root / "pics" / "train.jsonl"),
                        val_path=str(root / "mixed"), )
    assert media_paths.search_roots(SimpleNamespace(data=d)) == [str(root / "pics"), str(root / "mixed")]
    d.media_root, d.train_path, d.val_path = "/m", str(root / "pics" / "*.jsonl"), "hf://a/b"
    assert media_paths.search_roots(SimpleNamespace(data=d)) == ["/m", str(root / "pics")]


def test_normalize_messages_uses_search(tmp_path):
    from bhaskera.data.multimodal import normalize_messages
    root = _tree(tmp_path)
    msgs = [{"role": "user", "content": [{"type": "image", "image": "/gone/samples/pics/images/a.png"}, {"type": "text", "text": "hi"}]}]
    _m, media = normalize_messages(json.dumps(msgs), None, [str(root / "mixed")])
    assert media == [{"type": "image", "path": str(root / "pics" / "images" / "a.png")}]
    _m, media = normalize_messages(json.dumps(msgs), None)                     # no search folders: as before
    assert media[0]["path"] == "/gone/samples/pics/images/a.png"


def test_missing_messages_column_names_the_layout():
    # rows in another layout without data.format: the error says which format to set
    import pytest
    from bhaskera.data.multimodal import MultimodalTokenizerActor
    actor = object.__new__(MultimodalTokenizerActor)                       # no model needed for this check
    actor.opts = {}
    with pytest.raises(KeyError, match="set data.format: llava"):
        actor._messages_of({"image": ["a.jpg"], "conversations": [[]]})
    with pytest.raises(KeyError, match="set data.format: vqa"):
        actor._messages_of({"image": ["a.jpg"], "question": ["q"], "answer": ["a"]})
    with pytest.raises(KeyError, match="one of chatml, llava"):
        actor._messages_of({"foo": [1]})
