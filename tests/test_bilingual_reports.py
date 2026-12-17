"""Check navigation and paired report tables without private runs or models."""
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    "v1_report", "v2_report", "v2_1_m0_execution_report",
    "v3_m0_1_anomaly_diagnosis", "v3_m1_report",
)


def result_rows(text):
    """Compare result values independently of translated headings and notes."""
    rows = []
    for table in re.findall(r"(?m)(?:^\|[^\n]*\|[ \t]*$\n?)+", text):
        data = re.sub(r"(?<=\d) */ *(?=\d)", "/", table).splitlines()[2:]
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
    if name == "v2_report":
        blocks = r"<!-- AUTO_TABLE:.*?:END -->"
        assert re.findall(blocks, zh, re.S) == re.findall(blocks, en, re.S)
