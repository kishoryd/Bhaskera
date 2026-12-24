"""The data tools read every file type, and ``clean`` repairs, filters, deduplicates and masks in one pass."""
from __future__ import annotations

import csv
import gzip
import json

import pytest

from bhaskera.launcher import data_tools as dt
from bhaskera.launcher import rows_io


def _chat(user, assistant="ok"):
    msgs = [{"role": "user", "content": user}]
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return {"messages": msgs}


def _rows(path):
    return [json.loads(line) for line in open(path).read().splitlines()]


def test_every_file_type_gives_the_same_rows(tmp_path):
    data = [_chat("one", "a"), _chat("two", "b")]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in data) + "\n")
    (tmp_path / "b.json").write_text(json.dumps(data))
    with gzip.open(tmp_path / "c.jsonl.gz", "wt") as f:
        f.write("\n".join(json.dumps(r) for r in data) + "\n")
    for name in ("a.jsonl", "b.json", "c.jsonl.gz"):
        got = [row for _n, row, _raw in dt.read_rows(tmp_path / name)]
        assert got == data, name


def test_csv_and_tsv_decode_list_cells(tmp_path):
    msgs = json.dumps([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
    for name, delim in (("d.csv", ","), ("d.tsv", "\t")):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.writer(f, delimiter=delim)
            w.writerow(["messages", "id"])
            w.writerow([msgs, "7"])
        (_n, row, _raw), = list(dt.read_rows(tmp_path / name))
        assert row["messages"][1]["content"] == "yo" and row["id"] == "7"


def test_plain_text_rows_and_folder(tmp_path):
    (tmp_path / "x.txt").write_text("para one\n\npara two\n")
    (tmp_path / "README.md").write_text("ignored when data files are present")
    (tmp_path / "d.jsonl").write_text(json.dumps({"text": "from jsonl"}) + "\n")
    with pytest.raises(rows_io.RowsError, match="mixes plain text"):    # as the trainer: plain text next to structured data is refused
        list(rows_io.iter_rows(tmp_path))
    (tmp_path / "x.txt").unlink()
    rows = [row for _n, row, _r in rows_io.iter_rows(tmp_path)]
    assert rows == [{"text": "from jsonl"}]                      # the README is documentation, not data
    only_text = tmp_path / "t"
    only_text.mkdir()
    (only_text / "x.txt").write_text("a\n\nb\n\nc")
    assert [r["text"] for _n, r, _x in rows_io.iter_rows(only_text, "paragraphs")] == ["a", "b", "c"]
    assert len(list(rows_io.iter_rows(only_text, "file"))) == 1


def test_parquet_and_arrow(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    table = pa.table({"instruction": ["Say hi"], "output": ["hi"]})
    pq.write_table(table, tmp_path / "d.parquet")
    (_n, row, _r), = list(dt.read_rows(tmp_path / "d.parquet"))
    assert row == {"instruction": "Say hi", "output": "hi"}
    with pa.OSFile(str(tmp_path / "d.arrow"), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table)
    assert [r for _n, r, _x in dt.read_rows(tmp_path / "d.arrow")] == [row]


def test_unsupported_and_missing(tmp_path):
    (tmp_path / "a.pdf").write_text("x")
    with pytest.raises(rows_io.RowsError):
        list(rows_io.iter_rows(tmp_path))                      # a folder with nothing supported
    with pytest.raises(rows_io.RowsError):
        list(rows_io.iter_rows(tmp_path / "nothing*.csv"))
    assert dt.main(["convert", str(tmp_path / "missing*.csv"), str(tmp_path / "o.jsonl")]) == 1


def test_mask_pii():
    counts = {}
    text = ("mail me at jo.smith@example.org or +91 98765 43210, card 4111 1111 1111 1111 (not 1234 5678 9012 3456), "
            "host 10.0.12.7, key hf_abcdefghijklmnopqrstuvwxyz0123")
    out = dt.mask_pii(text, counts)
    for secret in ("jo.smith@example.org", "98765 43210", "4111 1111 1111 1111", "10.0.12.7", "hf_abcdefghijkl"):
        assert secret not in out
    assert "1234 5678 9012 3456" in out                          # fails the Luhn check: not a card
    assert counts == {"EMAIL": 1, "PHONE": 1, "CARD": 1, "IP": 1, "SECRET": 1}
    assert dt.mask_pii("version 1.2.3.4.5 and 12 apples") == "version 1.2.3.4.5 and 12 apples"


def test_clean_text_repairs():
    assert dt.clean_text("a\u200bb \x00c  \r\nline  \n\n\n\nend ") == "ab c\nline\n\nend"


@pytest.mark.parametrize("word", ["\u0926\u0930\u094d\u200d\u092f\u093e", "\u0cb0\u0ccd\u200c\u0caf\u0cbe\u0c82\u0c95\u0ccd", "\u0d05\u0d35\u0d28\u0d4d\u200d", "\u09b0\u200d\u09cd\u09af\u09be\u09ac"])
def test_marathi_kannada_malayalam_and_bengali_words_keep_their_joiners(word):
    assert dt.clean_text(word) == word
    assert dt.clean_text("café") == "café"            # composed form


def test_clean_one_pass_from_csv(tmp_path):
    src = tmp_path / "raw.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["messages"])
        for r in (_chat("What is HPC?", "Computing   at scale."), _chat("what is  HPC?", "computing at scale."),
                  _chat("No reply", None), _chat("Mail jo@example.org", "Sure"), _chat("x" * 4000, "long"),
                  _chat("Broken ����", "bad")):
            w.writerow([json.dumps(r["messages"])])
    out = tmp_path / "clean.jsonl"
    c = dt.clean(str(src), str(out), "chatml", max_tokens=200, mask=True)
    assert c["read"] == 6 and c["kept"] == 2 and c["duplicates"] == 1 and c["no_answer"] == 1 and c["too_long"] == 1 and c["damaged"] == 1
    kept = _rows(out)
    assert kept[0]["messages"][1]["content"] == "Computing at scale." or "scale" in kept[0]["messages"][1]["content"]
    assert "jo@example.org" not in out.read_text() and "[EMAIL]" in out.read_text()
    assert c["masked"] == {"EMAIL": 1}
    assert "kept 2" in dt.clean_report(c)


def test_clean_plain_text_and_cli(tmp_path, capsys):
    (tmp_path / "t.txt").write_text("alpha beta\n\nalpha  beta\n\nreach me: ann@example.com\n\n")
    out = tmp_path / "o.jsonl"
    assert dt.main(["clean", str(tmp_path / "t.txt"), str(out), "--format", "text", "--mask-pii"]) == 0
    assert "kept 2" in capsys.readouterr().out
    assert [r["text"] for r in _rows(out)] == ["alpha beta", "reach me: [EMAIL]"]
    assert dt.main(["convert", str(tmp_path / "t.txt"), str(tmp_path / "c.jsonl"), "--text-split", "lines"]) == 0
    assert dt.main(["inspect", str(tmp_path / "t.txt"), "--format", "text"]) == 0
    assert "rows" in capsys.readouterr().out


def test_dedupe_filter_split_accept_other_types(tmp_path):
    (tmp_path / "d.json").write_text(json.dumps([_chat("a q", "a"), _chat("a  q", "a"), _chat("b q", "b")]))
    assert dt.dedupe(str(tmp_path / "d.json"), str(tmp_path / "o.jsonl"), "chatml")["kept"] == 2
    assert dt.filter_rows(str(tmp_path / "d.json"), str(tmp_path / "f.jsonl"), "chatml")["kept"] == 3
    assert sum(dt.split(str(tmp_path / "d.json"), str(tmp_path / "t"), str(tmp_path / "v"), 0.5, 1).values()) == 3


def test_phone_at_end_of_sentence_is_masked():
    from bhaskera.launcher import data_tools
    assert "548-857-1959" not in data_tools.mask_pii("Please see 548-857-1959.")


def test_card_needs_issuer_and_luhn_and_keeps_neighbours():
    from bhaskera.launcher import data_tools
    out = data_tools.mask_pii("pay 4111 1111 1111 1111 thanks")
    assert "4111" not in out and " thanks" in out                 # the space after the card is kept
    assert "9780306406157" in data_tools.mask_pii("isbn 9780306406157 here")      # an ISBN-13 is not a card
    assert "1.2.3.4" in data_tools.mask_pii("version v1.2.3.4 released")


@pytest.mark.parametrize("text,gone,kept", [
    ("login with password=hunter2, ok", "hunter2", "password="),
    ("Authorization: Bearer abcdefghijklmnop1234567890", "abcdefghijklmnop", "Bearer"),
    ("server 2001:db8:85a3::8a2e:370:7334 now", "2001:db8", "server"),
    ("my aadhaar 2341 2341 2346", "2341 2341 2346", "aadhaar"),
    ("ssn 123-45-6789", "123-45-6789", "ssn"),
    ("call +91 98765 43210.", "98765", "call"),
    ("call 9876543210 now", "9876543210", "now"),
    ("US 555.123.4567", "555.123.4567", "US"),
])
def test_more_pii_kinds_are_masked(text, gone, kept):
    from bhaskera.launcher import data_tools
    out = data_tools.mask_pii(text)
    assert gone not in out and kept in out


@pytest.mark.parametrize("text", ["meet at 12:30:45 today", "use std::vector here", "random 2341 2341 2345", "bad ssn 000-12-3456", "order 1234567890"])
def test_lookalikes_are_left_alone(text):
    from bhaskera.launcher import data_tools
    assert data_tools.mask_pii(text) == text


def test_a_json_array_is_streamed_item_by_item(tmp_path):
    import json
    from bhaskera.launcher import rows_io
    rows = [{"text": "x" * (i * 37 % 500), "s": 'a,]b["c', "n": i} for i in range(300)]
    p = tmp_path / "a.json"
    p.write_text(" \n[ " + " ,\n".join(json.dumps(r) for r in rows) + " ]\n")
    assert [r for _, r, _ in rows_io.iter_rows(p)] == rows
    with open(p) as f:
        f.read(4)
        assert len(list(rows_io._array_items(f, p, chunk=7))) == 300            # tiny chunks: items cross chunk edges
    nums = tmp_path / "n.json"
    nums.write_text("[" + ",".join(str(10 ** i) for i in range(1, 30)) + "]")
    with open(nums) as f:
        f.read(1)
        assert list(rows_io._array_items(f, nums, chunk=3)) == [10 ** i for i in range(1, 30)]
    bad = tmp_path / "b.json"
    bad.write_text('[{"a": 1}, {"b":')
    with pytest.raises(rows_io.RowsError):
        list(rows_io.iter_rows(bad))


def test_clean_makes_the_output_folder_and_errors_are_one_line(tmp_path, capsys):
    from bhaskera.launcher import data_tools
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "hello there"}\n')
    out = tmp_path / "new" / "deeper" / "out.jsonl"
    assert data_tools.main(["clean", str(src), str(out), "--format", "text"]) == 0 and out.is_file()
    assert data_tools.main(["clean", str(tmp_path / "missing.jsonl"), str(out), "--format", "text"]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("error:")


def test_clean_that_keeps_nothing_names_the_likely_layout(tmp_path, capsys):
    from bhaskera.launcher import data_tools
    src = tmp_path / "chat.jsonl"
    src.write_text('{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}\n')
    assert data_tools.main(["clean", str(src), str(tmp_path / "o.jsonl"), "--format", "text"]) == 1
    assert "look like chatml" in capsys.readouterr().out


def test_clean_can_register_what_it_wrote(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from bhaskera import dataversions
    from bhaskera.launcher import data_tools
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    (tmp_path / "home").mkdir()
    src = tmp_path / "in.jsonl"
    src.write_text('{"text": "hello there"}\n{"text": "hello there"}\n')
    out = tmp_path / "clean" / "in-cleaned.jsonl"
    assert data_tools.main(["clean", str(src), str(out), "--format", "text", "--register", "in-cleaned"]) == 0
    assert "registered as in-cleaned v1" in capsys.readouterr().out
    v = dataversions.get("in-cleaned")
    assert v["path"] == str(out.resolve()) and v["rows"] == 1 and "Cleaned from" in v["note"]


def test_pictures_inside_the_data_file_are_written_out_once(tmp_path):
    from bhaskera.data import mm_formats
    png = b"\x89PNG\r\n\x1a\n" + b"x" * 50
    row = {"image": {"bytes": png, "path": None}, "text": "a green dragon"}
    opts = {"media_dir": str(tmp_path / "media")}
    m1 = mm_formats.row_to_messages(row, "caption", opts)
    m2 = mm_formats.row_to_messages(dict(row), "caption", opts)
    p = m1[0]["content"][0]["image"]
    assert p.endswith(".png") and open(p, "rb").read() == png and m2[0]["content"][0]["image"] == p
    assert m1[-1]["content"][-1]["text"] == "a green dragon"
    import pytest
    with pytest.raises(mm_formats.FormatError, match="media_dir"):
        mm_formats.row_to_messages(row, "caption", {})
