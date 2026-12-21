"""
bhaskera.data.mm_formats
========================
Row layouts for multimodal data (images, video, audio) beyond the chat-with-parts layout.

The multimodal tokenizer works on chat messages whose content is a list of parts (see multimodal.py). Real datasets come in other shapes, so
``data.format`` names one of these layouts and each row is turned into that chat form first:

    chatml        (default) {"messages": [{"role", "content": [{"type": "image", "image": path}, {"type": "text", ...}]}]}
    llava         LLaVA / ShareGPT-style: {"image": path, "conversations": [{"from": "human", "value": "<image>\\nWhat is this?"}, {"from": "gpt", "value": "..."}]}
    caption       a media file and its caption:       {"image": path, "caption": "a green dragon"}           (prompt: format_options.prompt)
    vqa           a media file, a question, an answer: {"image": path, "question": "...", "answer": "..."}   (optional "context")
    transcription speech to text:                      {"audio": path, "text": "what was said"}              (prompt: "Transcribe the audio.")
    openai        OpenAI-style chat: {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": path}}, {"type": "text", ...}]}, ...]}

Media columns: ``image``, ``video`` or ``audio`` hold one path; ``images``, ``videos`` or ``audios`` hold a list (in a CSV or TSV cell, as JSON
text). In ``llava`` a ``<image>``, ``<video>`` or ``<audio>`` marker in the first user turn says where the file goes; without a marker the files
come first. Relative paths are resolved against ``data.media_root``. ``data.format_options`` can rename the columns
(``image_field``, ``video_field``, ``audio_field``, ``question_field``, ``answer_field``, ``caption_field``, ``text_field``, ``conversations_field``,
``messages_field``) and set ``prompt`` and ``system``; ``label_names`` turns a class number in ``caption`` into its name. Every layout may be stored as JSONL, JSON, CSV, TSV, Parquet or Arrow.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Optional

FORMATS = ("chatml", "llava", "caption", "vqa", "transcription", "openai")
MEDIA = ("image", "video", "audio")
_DEFAULT_PROMPT = {"image": "Describe this image.", "video": "Describe this video.", "audio": "Describe this audio."}
_MARKER = re.compile(r"<(image|video|audio)>")
_ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant", "system": "system"}


class FormatError(ValueError):
    """A row that does not fit the layout, in words."""


def _plain(v: Any) -> Any:
    """numpy arrays and scalars as plain Python (Ray's numpy batches hold them)."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, str) and v.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


_MAGIC = ((b"\xff\xd8\xff", ".jpg"), (b"\x89PNG", ".png"), (b"GIF8", ".gif"), (b"RIFF", None), (b"ID3", ".mp3"), (b"\xff\xfb", ".mp3"),
          (b"fLaC", ".flac"), (b"OggS", ".ogg"), (b"\x1aE\xdf\xa3", ".webm"), (b"BM", ".bmp"))


def _suffix(data: bytes, name: str, kind: str) -> str:
    ext = os.path.splitext(name or "")[1].lower()
    if ext and len(ext) <= 6:
        return ext
    for magic, e in _MAGIC:
        if data.startswith(magic):
            if magic == b"RIFF":
                return ".webp" if data[8:12] == b"WEBP" else ".avi" if data[8:12] == b"AVI " else ".wav"
            return e
    if data[4:8] == b"ftyp":
        return ".mp4"
    return {"image": ".png", "video": ".mp4", "audio": ".wav"}.get(kind, ".bin")


def _save_embedded(item: dict, kind: str, opts: dict) -> str:
    """Write a media file stored inside a row ({"bytes": ..., "path": name}) to the media folder; return its path. The same file is written once."""
    folder = opts.get("media_dir")
    if not folder:
        raise FormatError("this data keeps its pictures, video or audio inside the data file; set data.format_options.media_dir to a folder "
                          "they can be written to (the dashboard's Tokenize data does this for you)")
    data = bytes(item["bytes"])
    name = hashlib.sha1(data).hexdigest()[:20] + _suffix(data, str(item.get("path") or ""), kind)
    path = os.path.join(folder, name[:2], name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


def _paths(row: dict, kind: str, opts: dict) -> list[str]:
    """The files of one kind in a row: from ``<kind>`` (one) or ``<kind>s`` (a list), or the configured column."""
    cols = [opts.get(f"{kind}_field"), kind, f"{kind}s"]
    out: list[str] = []
    for col in cols:
        if not col or col not in row:
            continue
        v = _plain(row[col])
        if v in (None, "", []):
            continue
        for item in (v if isinstance(v, list) else [v]):
            item = _plain(item)
            if isinstance(item, dict) and isinstance(item.get("bytes"), (bytes, bytearray)) and item["bytes"]:
                item = _save_embedded(item, kind, opts)                  # Hugging Face Parquet: the file itself is in the row
            elif isinstance(item, dict):                                 # {"path": ...} or {"url": ...}
                item = item.get("path") or item.get("url") or item.get(kind)
            if item:
                out.append(str(item))
        break
    return out


def _all_media(row: dict, opts: dict, allowed: Optional[set] = None) -> list[dict]:
    parts = []
    for kind in MEDIA:
        if allowed is not None and kind not in allowed and not _paths(row, kind, opts):
            continue
        parts += [{"type": kind, kind: p} for p in _paths(row, kind, opts)]
    return parts


def _text(row: dict, names: list, what: str) -> str:
    for n in names:
        if n and n in row and row[n] is not None and str(_plain(row[n])).strip() != "":
            return str(_plain(row[n]))
    raise FormatError(f"row has no {what} (looked for: {', '.join(n for n in names if n)}); name the column in data.format_options")


def _msg(role: str, *parts) -> dict:
    out = []
    for p in parts:
        out.append({"type": "text", "text": p} if isinstance(p, str) else p)
    return {"role": role, "content": out}


def _prompt(opts: dict, media: list[dict], default: Optional[str] = None) -> str:
    if opts.get("prompt"):
        return str(opts["prompt"])
    if default:
        return default
    kinds = [m["type"] for m in media]
    return _DEFAULT_PROMPT[kinds[0]] if kinds else "Describe the input."


def _system(opts: dict) -> list[dict]:
    return [_msg("system", str(opts["system"]))] if opts.get("system") else []


def row_to_messages(row: dict, fmt: Optional[str], opts: Optional[dict] = None) -> list[dict]:
    """The chat messages (content as parts) for one row of layout ``fmt``."""
    opts = opts or {}
    fmt = (fmt or "chatml").lower()
    if fmt == "chatml":
        field = opts.get("messages_field", "messages")
        if field not in row:
            raise FormatError(f"row has no '{field}' column")
        return _plain(row[field])
    if fmt == "openai":
        field = opts.get("messages_field", "messages")
        if field not in row:
            raise FormatError(f"row has no '{field}' column")
        return _openai(_plain(row[field]))
    media = _all_media(row, opts)
    if fmt == "llava":
        return _llava(row, opts, media)
    if fmt == "caption":
        if not media:
            raise FormatError("row has no media file (image, video, audio, or their plural list columns)")
        answer = _text(row, [opts.get("caption_field"), "caption", "text", "description", "answer"], "caption")
        names = opts.get("label_names")             # a class number (Hugging Face ClassLabel) shown as its name
        if names and re.fullmatch(r"\d+", answer) and int(answer) < len(names):
            answer = str(names[int(answer)])
        return _system(opts) + [_msg("user", *media, _prompt(opts, media)), _msg("assistant", answer)]
    if fmt == "vqa":
        if not media:
            raise FormatError("row has no media file (image, video, audio, or their plural list columns)")
        q = _text(row, [opts.get("question_field"), "question", "prompt", "instruction"], "question")
        ctx = row.get("context")
        if ctx not in (None, "") and str(_plain(ctx)).strip():
            q = f"{_plain(ctx)}\n\n{q}"
        return _system(opts) + [_msg("user", *media, q), _msg("assistant", _text(row, [opts.get("answer_field"), "answer", "response", "output"], "answer"))]
    if fmt == "transcription":
        if not any(m["type"] == "audio" for m in media):
            raise FormatError("row has no audio file")
        prompt = _prompt(opts, media, "Transcribe the audio.")
        text = _text(row, [opts.get("text_field"), "text", "transcript", "transcription", "sentence", "caption"], "transcript")
        return _system(opts) + [_msg("user", *media, prompt), _msg("assistant", text)]
    raise FormatError(f"unknown multimodal format '{fmt}'; use one of {', '.join(FORMATS)}")


def _llava(row: dict, opts: dict, media: list[dict]) -> list[dict]:
    conv = _plain(row.get(opts.get("conversations_field") or "conversations"))
    if not isinstance(conv, list) or not conv:
        raise FormatError("row has no 'conversations' list (set format_options.conversations_field)")
    queue = {k: [m for m in media if m["type"] == k] for k in MEDIA}
    out = _system(opts)
    first_user = True
    for turn in conv:
        role = _ROLE.get(str(turn.get("from", turn.get("role", ""))).lower())
        if role is None:
            raise FormatError(f"unknown speaker '{turn.get('from', turn.get('role'))}' (expected human or gpt)")
        value = str(turn.get("value", turn.get("content", "")))
        if role != "user" or not first_user:
            out.append(_msg(role, _MARKER.sub("", value).strip() if role != "assistant" else value))
            continue
        first_user = False
        parts: list = []
        used = False
        pos = 0
        for m in _MARKER.finditer(value):                         # a marker puts the next file of its kind here
            if value[pos:m.start()].strip():
                parts.append(value[pos:m.start()].strip())
            if queue[m.group(1)]:
                parts.append(queue[m.group(1)].pop(0))
                used = True
            pos = m.end()
        if value[pos:].strip():
            parts.append(value[pos:].strip())
        rest = [m for k in MEDIA for m in queue[k]]               # files without a marker come first
        parts = rest + parts if rest else parts
        if not parts:
            raise FormatError("the first user turn is empty")
        out.append(_msg("user", *parts))
    return out


def _openai(messages: Any) -> list[dict]:
    """OpenAI-style content parts (image_url, video_url, input_audio with a path) as ExaAI parts."""
    if not isinstance(messages, list):
        raise FormatError("'messages' must be a list")
    out = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for p in content:
            p = _plain(p)
            kind = p.get("type", "text")
            if kind == "text":
                parts.append({"type": "text", "text": p.get("text", "")})
                continue
            base = {"image_url": "image", "video_url": "video", "input_audio": "audio", "audio_url": "audio"}.get(kind, kind)
            if base not in MEDIA:
                raise FormatError(f"content part type '{kind}' is not text, image_url, video_url or audio_url")
            ref = p.get(kind) if kind in p else p.get(base)
            ref = ref.get("url") or ref.get("path") or ref.get("data") if isinstance(ref, dict) else ref
            if not ref:
                raise FormatError(f"{kind} part without a path")
            if str(ref).startswith("data:"):
                raise FormatError("embedded base64 media (data: URLs) are not supported: store the files on disk and give their paths")
            parts.append({"type": base, base: str(ref)})
        out.append({"role": m["role"], "content": parts})
    return out


def batch_rows(batch: dict) -> list[dict]:
    """A Ray numpy batch (column -> array) as a list of row dicts."""
    cols = list(batch)
    n = len(batch[cols[0]]) if cols else 0
    return [{c: batch[c][i] for c in cols} for i in range(n)]
