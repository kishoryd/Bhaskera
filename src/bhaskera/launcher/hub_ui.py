"""The ExaAI dashboard page, put together from the files in ``page/``.

The page is sent as one HTML document with nothing fetched from outside, because it is opened through an SSH tunnel and must
work on any laptop. It reads /api/state every few seconds (see hub_state.py).

``page/index.html`` is the frame; ``page/css`` and ``page/js`` hold one subject per file. The order below matters: a later style
overrides an earlier one, and all scripts share one scope and run from top to bottom.
"""
from __future__ import annotations

from pathlib import Path

PAGE = Path(__file__).with_name("page")

STYLES = (
    "base", "shell-base", "shell", "tables", "menus-and-panels", "theme", "home", "inference-and-access",
    "home-layout", "uploads", "forms", "spacing", "job-drawing", "side-menu", "lists",
)

SCRIPTS = (
    "core", "job-cards", "runs", "data", "data-lineage", "data-jobs", "analyse", "record-panel", "models", "lists", "list-filters", "uploads",
    "navigation", "account-menu", "evaluation", "run-panel", "refresh", "log-window", "chat", "api-access",
    "home-charts", "monitoring", "scaling", "chat-window", "cancel", "start", "start-serve", "path-boxes", "start-nodes", "start-dialog",
    "start-train", "start-tools", "start-send", "start-steps", "jobs-page", "nodes", "job-panel", "job-drawing",
    "side-menu", "job-metrics", "menus", "search", "startup",
)


def _joined(kind: str, names: tuple) -> str:
    return "".join((PAGE / kind / f"{name}.{kind}").read_text(encoding="utf-8") for name in names)


def _put(page: str, mark: str, text: str) -> str:
    before, after = page.split(mark)                           # fails when the mark is missing or there twice
    return before + text + after


def build() -> str:
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    page = _put(page, "/* {styles} */\n", _joined("css", STYLES))
    return _put(page, "/* {scripts} */\n", _joined("js", SCRIPTS))


INDEX_HTML = build()
PORTAL_HTML = _put(INDEX_HTML, "var PROXY = false;", "var PROXY = true;")      # the same page behind a web portal
