"""Labelled pictures for image classifiers (data/images.py)."""
import json

import pytest

from bhaskera.data import images as imgdata


def _pic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_jsonl_rows_resolve_relative_pictures_against_the_file(tmp_path):
    _pic(tmp_path / "pics" / "a.jpg")
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps({"image": "pics/a.jpg", "label": "cat"}) + "\n\n" + json.dumps({"path": "/abs/b.png", "class": 3}) + "\n")
    rows = imgdata.read_rows(str(f))
    assert rows == [{"image": str(tmp_path / "pics" / "a.jpg"), "label": "cat"}, {"image": "/abs/b.png", "label": "3"}]


def test_media_root_wins_over_the_file_folder(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"image": "a.jpg", "label": "x"}) + "\n")
    assert imgdata.read_rows(str(f), media_root="/data/pics")[0]["image"] == "/data/pics/a.jpg"


def test_a_folder_per_class(tmp_path):
    _pic(tmp_path / "dog" / "1.jpg"); _pic(tmp_path / "cat" / "2.PNG"); _pic(tmp_path / "cat" / "notes.txt"); _pic(tmp_path / ".hidden" / "3.jpg")
    rows = imgdata.read_rows(str(tmp_path))
    assert [(r["label"], r["image"].rsplit("/", 1)[1]) for r in rows] == [("cat", "2.PNG"), ("dog", "1.jpg")]


@pytest.mark.parametrize("text,msg", [("not json\n", "not JSON"), ('{"image": "a.jpg"}\n', "label"), ("", "no rows")])
def test_bad_files_say_why(tmp_path, text, msg):
    f = tmp_path / "t.jsonl"
    f.write_text(text)
    with pytest.raises(imgdata.ImageDataError, match=msg):
        imgdata.read_rows(str(f))


def test_missing_and_empty_sources(tmp_path):
    with pytest.raises(imgdata.ImageDataError, match="does not exist"):
        imgdata.read_rows(str(tmp_path / "nope.jsonl"))
    with pytest.raises(imgdata.ImageDataError, match="class sub-folders"):
        imgdata.read_rows(str(tmp_path))
    with pytest.raises(imgdata.ImageDataError, match="empty"):
        imgdata.read_rows("")


def test_class_names_are_sorted_or_taken_as_given():
    rows = [{"image": "a", "label": "b"}, {"image": "c", "label": "a"}, {"image": "d", "label": "b"}]
    assert imgdata.class_names(rows) == ["a", "b"]
    assert imgdata.class_names(rows, ["b", "a", "z"]) == ["b", "a", "z"]
    with pytest.raises(imgdata.ImageDataError, match="not in data.class_names"):
        imgdata.class_names(rows, ["a"])
    with pytest.raises(imgdata.ImageDataError, match="at least 2"):
        imgdata.class_names([{"image": "a", "label": "only"}])
    assert imgdata.with_ids(rows, ["b", "a"]) == [{"image": "a", "label": 0}, {"image": "c", "label": 1}, {"image": "d", "label": 0}]


def test_missing_pictures_are_found_before_the_queue(tmp_path):
    ok = _pic(tmp_path / "a.jpg")
    imgdata.check_pictures([{"image": str(ok), "label": "x"}])
    with pytest.raises(imgdata.ImageDataError, match="missing"):
        imgdata.check_pictures([{"image": str(ok), "label": "x"}, {"image": str(tmp_path / "gone.jpg"), "label": "y"}])


def test_pictures_open_as_rgb(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    p = tmp_path / "g.png"
    Image.new("L", (4, 3), 128).save(p)
    im = imgdata.load_picture(str(p))
    assert im.mode == "RGB" and im.size == (4, 3)


def test_class_sorted_rows_are_mixed_the_same_way_every_time():
    rows = [{"image": f"{c}{i}", "label": c} for c in "abcd" for i in range(25)]
    a, b = imgdata.shuffled(rows, 42), imgdata.shuffled(rows, 42)
    assert a == b and sorted(map(str, a)) == sorted(map(str, rows))
    first_batch = {r["label"] for r in a[:16]}
    assert len(first_batch) >= 3, "a batch of a class-sorted file must hold several classes"
    quarter = {r["label"] for r in a[:25]}
    assert quarter == set("abcd"), "each GPU's block must see every class"
