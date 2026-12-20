"""Run each trusted in-repository tutorial example in a fresh namespace."""

import re
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "learning-guide.md"
TEXT = SOURCE.read_text() if SOURCE.is_file() else ""
SECTIONS = re.split(r"(?m)^## \d+\. ", TEXT)[1:]


@pytest.mark.skipif(not TEXT, reason="full guide in the source repository")
def test_guide_has_twenty_topics():
    assert len(SECTIONS) == 20


@pytest.mark.parametrize("section", SECTIONS, ids=lambda x: x.splitlines()[0])
def test_executable_lesson(section):
    for part in (
        "Intuition",
        "Math",
        "Worked example",
        "In Blindspot",
        "Common mistakes",
        "Exercises",
        "Interview",
    ):
        assert "**" + part + "." in section
    snippets = re.findall(r"```python\n(.*?)\n```", section, flags=re.S)
    assert len(snippets) == 1
    exec(compile(snippets[0], str(SOURCE), "exec"), {})
