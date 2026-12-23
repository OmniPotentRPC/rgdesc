"""The Python blocks of a documentation page run in the order in which a reader meets them."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

DOCS = Path(__file__).parents[2] / "docs" / "orgmode"
BLOCK = re.compile(r"^#\+begin_src python.*\n((?s:.*?))^#\+end_src", re.MULTILINE)
PAGES = [page for page in sorted(DOCS.rglob("*.org")) if BLOCK.search(page.read_text())]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_python_blocks_run_in_order(page: Path) -> None:
    text = page.read_text()
    if "from ase" in text:
        pytest.importorskip("ase")
    scope: dict[str, object] = {}
    for block in BLOCK.finditer(text):
        # The empty lines give a traceback the line numbers of the page.
        lines_before = text.count("\n", 0, block.start(1))
        exec(compile("\n" * lines_before + block[1], str(page), "exec"), scope)
