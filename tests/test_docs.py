"""Execute every Python block in the documentation."""

import re
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "page",
    [
        page
        for page in sorted(Path("docs").rglob("*.md"))
        if "```python" in page.read_text(encoding="utf8")
    ],
    ids=str,
)
def test_examples(page):
    namespace = {}
    for snippet in re.findall(
        r"```python\n(.*?)```", page.read_text(encoding="utf8"), re.DOTALL
    ):
        exec(compile(snippet, str(page), "exec"), namespace)
