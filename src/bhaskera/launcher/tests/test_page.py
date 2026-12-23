"""The dashboard page is put together from the files in launcher/page (hub_ui.py)."""
from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from bhaskera.launcher import hub_ui


@pytest.mark.parametrize("kind, names", [("css", hub_ui.STYLES), ("js", hub_ui.SCRIPTS)])
def test_every_file_is_used_once(kind, names):
    on_disk = {p.name for p in (hub_ui.PAGE / kind).iterdir()}
    assert len(set(names)) == len(names) and on_disk == {f"{n}.{kind}" for n in names}


def test_the_page_is_complete_and_fetches_nothing_from_outside():
    page = hub_ui.INDEX_HTML
    assert page.startswith("<!doctype html>") and page.endswith("</html>\n")
    assert "{styles}" not in page and "{scripts}" not in page
    for kind, names in (("css", hub_ui.STYLES), ("js", hub_ui.SCRIPTS)):
        assert all((hub_ui.PAGE / kind / f"{n}.{kind}").read_text(encoding="utf-8") in page for n in names)
    assert not re.search(r"""<script[^>]+src=|<link[^>]+href=["']https?:|@import|url\(["']?https?:""", page)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_scripts_have_no_syntax_errors(tmp_path):
    whole = tmp_path / "page.js"
    whole.write_text("\n;\n".join(re.findall(r"<script>(.*?)</script>", hub_ui.INDEX_HTML, re.S)), encoding="utf-8")
    for path in [whole, *(hub_ui.PAGE / "js" / f"{n}.js" for n in hub_ui.SCRIPTS)]:
        done = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[:600]
