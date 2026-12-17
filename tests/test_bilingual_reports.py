"""Check navigation and paired report tables without private runs or models."""
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    "supervision_design", "positional_shortcuts", "generalization_evaluation",
    "seed_sensitivity", "causal_interventions",
)


def result_rows(text):
    """Compare result values independently of translated headings and notes."""
    rows = []
    for table in re.findall(r"(?m)(?:^\|[^\n]*\|[ \t]*$\n?)+", text):
        lines = re.sub(r"(?<=\d) */ *(?=\d)", "/", table).splitlines()
        assert len(lines) >= 3 and all(line.count("|") == lines[0].count("|") for line in lines), lines[0]
        data = lines[2:]
        rows.append([
            re.findall(r"[+-]?\d+\.\d+%?|[+-]?\d+%|\d+/\d+", line.replace("−", "-"))
            for line in data
        ])
    return rows


@pytest.mark.parametrize("name", REPORTS)
def test_bilingual_report(name):
    pages = []
    for suffix, other in (("", ".en"), (".en", "")):
        path = ROOT / "reports" / f"{name}{suffix}.md"
        home = ROOT / f"README{suffix}.md"
        assert f"(reports/{path.name})" in home.read_text(encoding="utf-8")
        text = path.read_text(encoding="utf-8")
        headings = re.findall(r"^#+ .+$", text, re.M)
        assert headings and not any(
            re.search(r"\b(?:[vV]\d+|[MP]\d+|Class [ABC])\b|验收门禁|交付物", h) for h in headings
        )
        nav = text.splitlines()[2]
        assert f"({name}{other}.md)" in nav and f"(../{home.name})" in nav
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("https:", "http:", "#")):
                assert (path.parent / target.split("#")[0]).is_file(), target
        pages.append(text)
    zh, en = pages
    figures = r"\]\((figures/[^)]+\.svg)\)"
    assert re.findall(figures, zh) == re.findall(figures, en)
    assert result_rows(zh) and result_rows(zh) == result_rows(en)
    if name == "positional_shortcuts":
        blocks = r"<!-- AUTO_TABLE:.*?:END -->"
        assert re.findall(blocks, zh, re.S) == re.findall(blocks, en, re.S)
