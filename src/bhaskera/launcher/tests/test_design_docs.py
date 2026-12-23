"""The architecture page and the decision notes must keep up with the code: their links work, and the rules they state hold."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "src" / "bhaskera"
NOTES = sorted((ROOT / "docs" / "decisions").glob("[0-9]*.md"))
PAGES = [ROOT / "docs" / "architecture.md", ROOT / "docs" / "decisions" / "README.md", *NOTES]
CORE = ("data", "distributed", "models", "trainer", "utils", "inference", "plugins")
USES_LAUNCHER = {"trainer/pipeline_loop.py"}               # named in architecture.md; do not add to it


def _named_files(text: str) -> set:
    """Paths written as code in the tables, such as `launcher/page/`."""
    return {p for p in re.findall(r"`([\w./-]+)`", text) if re.match(rf"({'|'.join(CORE)}|launcher)/", p) or p in ("config.py", "paths.py")}


def _launcher_imports(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(a.name.startswith("bhaskera.launcher") for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            module, names = node.module or "", {a.name for a in node.names}
            if module.startswith("bhaskera.launcher") or (module == "bhaskera" and "launcher" in names):
                return True
            if node.level and (module.split(".")[0] == "launcher" or (not module and "launcher" in names)):
                return True
    return False


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_point_to_files_that_exist(page):
    links = [x for x in re.findall(r"\]\(([^)#\s]+)", page.read_text()) if "://" not in x]
    assert links or page in NOTES
    missing = [x for x in links if not (page.parent / x).exists()]
    assert not missing, f"{page.name} links to files that are gone: {missing}"


def test_files_named_in_the_architecture_page_exist():
    named = _named_files((ROOT / "docs" / "architecture.md").read_text())
    assert len(named) > 20
    missing = sorted(p for p in named if not (PACKAGE / p).exists())
    assert not missing, f"architecture.md names files that are gone: {missing}"


def test_every_note_is_listed_and_has_the_same_parts():
    index = (ROOT / "docs" / "decisions" / "README.md").read_text()
    assert [int(n.name[:4]) for n in NOTES] == list(range(1, len(NOTES) + 1)), "notes are numbered without gaps"
    for note in NOTES:
        text = note.read_text()
        assert f"({note.name})" in index, f"{note.name} is missing from docs/decisions/README.md"
        assert text.startswith(f"# {int(note.name[:4])}. "), f"{note.name}: the title starts with its number"
        assert re.findall(r"^## (.+)$", text, re.M)[:3] == ["Decision", "Why", "What it costs"], note.name


def test_training_code_does_not_call_the_launcher():
    users = {str(f.relative_to(PACKAGE)) for part in CORE for f in (PACKAGE / part).rglob("*.py")
             if "tests" not in f.parts and _launcher_imports(f.read_text())}
    assert users == USES_LAUNCHER, "training code should not import bhaskera.launcher (see docs/architecture.md)"
