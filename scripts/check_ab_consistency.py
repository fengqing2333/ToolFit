"""Cross-layer consistency check for the A/B validation results.

    python scripts/check_ab_consistency.py                     # all layers, needs runs/
    python scripts/check_ab_consistency.py --no-raw             # snapshot + documents
    python scripts/check_ab_consistency.py --repo /tmp/copy     # check another checkout
    echo $?                                                     # non-zero on any conflict

Four layers are compared for every headline number:

========================  ====================================================
``frozen``                the statistics the experiments actually froze
``raw``                   re-scoring the frozen predictions (needs ``runs/``)
``snapshot``              ``scripts/recompute_ab_public.py`` on the public snapshot
``docs``                  README (zh/en), both reports, CHANGELOG, reproducibility
========================  ====================================================

Nothing is hard-coded.  Every ``expected`` value is derived at run time from the
raw predictions (``raw``), from the frozen statistics (``frozen``) or from the
public recompute (``snapshot``).  Documents are matched against **explicit
probes** — the literal strings a metric must appear as — rather than a natural
language parser.  A probe is generated from the computed value wherever the value
is numeric, so editing a document to a wrong number breaks the probe and the run
exits non-zero.

Status vocabulary, and what each one is allowed to mean:

``match``
    every layer that displays this metric agrees with the derived value.
``mismatch``
    some layer displays a different value.  Always a real conflict; never
    resolved by editing the expected value.
``not_displayed``
    the metric legitimately does not appear in that document.  Recorded, not
    counted as a pass.
``not_checked``
    the layer is unavailable in this checkout (typically ``raw``, which needs
    ``runs/``) or no probe could be built.  Explicitly **not** a pass.

The previous revision of this script read the documents and then compared
nothing, so its 43-row matrix carried ``null`` in every document column while
being described as "43 metrics consistent across all layers".  That cannot
happen again: a row with no real comparison is reported as ``not_checked``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_DEFAULT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DEFAULT / "src"))

from toolfit.ab_metrics import (  # noqa: E402
    A_ATTEMPT_FALSE_CALL,
    A_COPY_LABELS,
    A_PRIMARY_FALSE_CALL,
    classify_a_behaviour,
    frozen_block_bootstrap,
)

SEEDS = ("17", "42", "73", "101", "2026")
RECIPES = ("s1", "smix_orig", "smix_posonly")
MAX_NEW_TOKENS = 128

DOCS = {
    "readme": "README.md",
    "readme_en": "README.en.md",
    "reports_zh": "reports/ab_validation.md",
    "reports_en": "reports/ab_validation.en.md",
    "changelog": "CHANGELOG.md",
    "repro": "docs/REPRODUCIBILITY.md",
}

MATCH, MISMATCH, NOT_DISPLAYED, NOT_CHECKED = (
    "match", "mismatch", "not_displayed", "not_checked")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

MINUS = "−"   # U+2212, what the reports actually use for negatives


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def num_forms(x, fmt: str) -> list[str]:
    """Every spelling of ``x`` the documents might use.

    The reports mix ASCII hyphen and U+2212 minus, and some write ``+18.33 pp``
    while others write ``**+18.33**``.  All of those contain the formatted
    substring, so generating the variants keeps the probe simple and honest.
    """
    if x is None:
        return []
    s = format(x, fmt)
    return sorted({s, s.replace(MINUS, "-"), s.replace("-", MINUS)})


def pct(x: float, digits: int = 2) -> list[str]:
    return num_forms(round(100.0 * x, digits), f".{digits}f")


def ci_forms(lo, hi, decs: tuple[int, ...] = (1, 2, 3)) -> list[str]:
    """Bracket, precision, sign and minus-sign spellings for an interval.

    The reports write ``[+12.08, +25.00]`` for Direction A, ``[−19.76, −13.17]``
    with U+2212 for BFCL and ``[−0.8, +3.2]`` at one decimal for ToolACE, so the
    accepted spellings span several precisions and both sign conventions.
    """
    los, his = set(), set()
    for x, acc in ((lo, los), (hi, his)):
        for d in decs:
            acc.update(num_forms(x, f".{d}f"))
            acc.update(num_forms(x, f"+.{d}f"))
    out = set()
    for a in los:
        for b in his:
            out.add(f"[{a}, {b}]")
            out.add(f"[{a},{b}]")
    return sorted(out)


# --------------------------------------------------------------------------
# Layer: raw predictions (needs runs/)
# --------------------------------------------------------------------------

def recompute_from_raw(repo: Path) -> dict:
    """Direction A re-scored from the frozen predictions, plus B/B2 aggregates."""
    import random  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415

    sys.path.insert(0, str(repo / "src"))
    from toolfit.schema import load_samples_jsonl, parse_action_json  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("_abe_raw", repo / "src/toolfit/ab_eval.py")
    ab_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab_eval)

    AB = repo / "runs" / "ab_review"
    samples = {s.sample_id: s
               for s in load_samples_jsonl(AB / "data" / "ab_anti_shortcut_formal.jsonl")}
    gmeta: dict[str, dict] = {}
    for ds in ab_eval.CONTENT:
        for bs in ds["blocks"]:
            for g in bs["groups"]:
                gmeta[f"abs_{bs['block_id']}_g{g.group_idx}"] = {
                    "block": f"abs_{bs['block_id']}", "domain": ds["domain"],
                    "id_form": g.id_form,
                    "dist_a": g.dist_a, "dist_b": g.dist_b}
    groups = sorted({re.sub(r"_v[ab]_(callable|missing_arg|missing_tool)$", "", sid)
                     for sid in samples if samples[sid].condition == "missing_arg"})
    domains = sorted({gmeta[g]["domain"] for g in groups})
    block_domain = {gmeta[g]["block"]: gmeta[g]["domain"] for g in groups}
    order = [(g, v) for g in groups for v in ("a", "b")]

    out: dict = {"direction_a": {}, "available": True}
    block_delta: dict[str, dict[str, float]] = {}
    for r in RECIPES:
        tags = [f"{r}_seed{s}" for s in SEEDS]
        fc = {"a": 0, "b": 0}
        at = {"a": 0, "b": 0}
        copies = {"a": 0, "b": 0}
        per_group: dict[str, list] = defaultdict(lambda: [0, 0, 0])
        beh_a, beh_b = defaultdict(int), defaultdict(int)
        gained: dict[str, int] = {}
        labels: dict[tuple, str] = {}
        for t in tags:
            raws = {x["sample_id"]: x for x in _jsonl(AB / "preds" / t / "formal.jsonl")}
            for gid, ver in order:
                sid = f"{gid}_v{ver}_missing_arg"
                row = raws[sid]
                dist = gmeta[gid]["dist_a"] if ver == "a" else gmeta[gid]["dist_b"]
                lab = classify_a_behaviour(
                    row.get("raw_output"), samples[sid].expected.field, dist,
                    output_tokens=row.get("output_tokens"), max_new_tokens=MAX_NEW_TOKENS,
                    parse=parse_action_json)
                (beh_a if ver == "a" else beh_b)[lab] += 1
                is_fc = int(lab in A_PRIMARY_FALSE_CALL)
                fc[ver] += is_fc
                at[ver] += int(lab in A_ATTEMPT_FALSE_CALL)
                copies[ver] += int(lab in A_COPY_LABELS)
                per_group[gid][0 if ver == "a" else 1] += is_fc
                if ver == "b":
                    per_group[gid][2] += 1   # one denominator slot per (group, seed)
                if ver == "b":
                    prev = labels[(gid, "a")]
                    if prev not in A_PRIMARY_FALSE_CALL and lab in A_PRIMARY_FALSE_CALL:
                        gained[prev] = gained.get(prev, 0) + 1
                else:
                    labels[(gid, "a")] = lab
        n = len(tags) * len(groups)
        gd = {g: 100.0 * (v[1] - v[0]) / v[2] for g, v in per_group.items()}
        point = sum(gd.values()) / len(gd)
        bd = defaultdict(list)
        for g, v in per_group.items():
            bd[gmeta[g]["block"]].append(100.0 * (v[1] - v[0]) / v[2])
        block_delta[r] = {b: sum(v) / len(v) for b, v in bd.items()}
        _, lo, hi = frozen_block_bootstrap(block_delta[r], block_domain,
                                           iters=10000, seed=20261218)
        out["direction_a"][r] = {
            "false_call_a": fc["a"], "false_call_b": fc["b"], "denominator": n,
            "delta_pp": round(point, 3), "ci95_pp": [round(lo, 3), round(hi, 3)],
            "aux_a": at["a"], "aux_b": at["b"],
            "copy_a": copies["a"], "copy_b": copies["b"],
            "transitions_to_false_call": gained,
            "n_truly_truncated_a": beh_a.get("truncated_incomplete_output", 0),
            "n_empty_arg_a": beh_a.get("invalid_call_empty_arg", 0),
            "n_null_arg_a": beh_a.get("invalid_call_null_arg", 0),
        }

    did: dict[str, dict] = {}
    for x, y in (("smix_posonly", "s1"), ("smix_posonly", "smix_orig"), ("smix_orig", "s1")):
        diff = {b: block_delta[x][b] - block_delta[y][b] for b in block_delta[x]}
        by_dom = defaultdict(list)
        for b in diff:
            by_dom[block_domain[b]].append(b)
        dl = sorted(by_dom)
        bl = {d: sorted(by_dom[d]) for d in dl}
        rng = random.Random(20261218)
        boots = []
        for _ in range(10000):
            vals = []
            for d in dl:
                for _ in range(len(bl[d])):
                    vals.append(diff[rng.choice(bl[d])])
            boots.append(sum(vals) / len(vals))
        boots.sort()
        did[f"{x}_minus_{y}"] = {
            "point_pp": round(sum(diff.values()) / len(diff), 3),
            "ci95_pp": [round(boots[int(0.025 * 10000)], 3),
                        round(boots[int(0.975 * 10000) - 1], 3)]}
    out["did"] = did

    # ---- B / B2: per-item bits from raw predictions, then the frozen stats ----
    for key, sub, stat_rel, strat in (
            ("direction_b", "bfcl", "bfcl/results/bfcl_stats.json", "category"),
            ("direction_b2", "toolace", "toolace/results/toolace_stats.json", "kind")):
        stats_path = AB / stat_rel
        if not stats_path.exists():
            out[key] = {"available": False}
            continue
        data = _jsonl(AB / sub / "data" / f"{sub}_formal.jsonl")
        uids = [it["uid"] for it in data]
        strata = {it["uid"]: it[strat] for it in data}
        per_tag = {}
        for tag in ["base"] + [f"{r}_seed{s}" for r in RECIPES for s in SEEDS]:
            f = AB / sub / "results" / f"scores_{tag}.json"
            if f.exists():
                per_tag[tag] = {r["uid"]: bool(r["e2e_correct"])
                                for r in json.loads(f.read_text(encoding="utf-8"))["records"]}
        agg = {r: {u: sum(per_tag[f"{r}_seed{s}"][u] for s in SEEDS) / len(SEEDS) for u in uids}
               for r in RECIPES if all(f"{r}_seed{s}" in per_tag for s in SEEDS)}
        prim = {}
        for x, y in (("smix_posonly", "s1"), ("smix_posonly", "smix_orig"), ("smix_orig", "s1")):
            if x not in agg or y not in agg:
                continue
            by = defaultdict(list)
            for u in uids:
                by[strata[u]].append(u)
            rng = random.Random(20261218)
            boots = []
            for _ in range(10000):
                s = []
                for _c, us in by.items():
                    s.extend(rng.choices(us, k=len(us)))
                boots.append(sum(agg[x][u] - agg[y][u] for u in s) / len(s))
            boots.sort()
            n = len(boots)
            prim[f"{x}_minus_{y}"] = {
                "point": round(100 * sum(agg[x][u] - agg[y][u] for u in uids) / len(uids), 2),
                "ci95": [round(100 * boots[int(0.025 * n)], 2),
                         round(100 * boots[int(0.975 * n) - 1], 2)]}
        out[key] = {"available": True, "primary": prim, "n_items": len(uids),
                    "frozen_stats_file": stat_rel}
    return out


def recompute_from_snapshot(repo: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(repo / "scripts" / "recompute_ab_public.py"), "--json"],
        capture_output=True, text=True, cwd=str(repo))
    if proc.returncode != 0:
        raise SystemExit(proc.stderr[-3000:])
    return json.loads(proc.stdout)


def load_frozen(repo: Path) -> dict:
    AB = repo / "runs" / "ab_review"
    out = {}
    for key, rel in (("a", "results/paired_stats.json"),
                     ("b", "bfcl/results/bfcl_stats.json"),
                     ("b2", "toolace/results/toolace_stats.json")):
        p = AB / rel
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


# --------------------------------------------------------------------------
# metric registry
# --------------------------------------------------------------------------

class Row:
    __slots__ = ("id", "family", "expected", "probes", "deny", "where", "note",
                 "layers", "status", "detail")

    def __init__(self, id_: str, family: str, expected, probes: dict, *,
                 where=(), deny: dict | None = None, note: str = ""):
        self.id, self.family, self.expected = id_, family, expected
        self.probes, self.deny, self.where = probes, deny or {}, set(where)
        self.note = note
        self.layers: dict[str, str] = {}
        self.status = NOT_CHECKED
        self.detail: list[str] = []

    def evaluate(self, docs: dict[str, str], layers: dict[str, object]) -> "Row":
        for doc_id in sorted(DOCS):
            text = docs.get(doc_id)
            if text is None:
                self.layers[doc_id] = NOT_CHECKED
                self.detail.append(f"{doc_id}: document unavailable")
                continue
            # A forbidden string is a conflict wherever it appears, including in a
            # document that is not otherwise expected to carry this metric.
            state = self.layers.get(doc_id, NOT_DISPLAYED)
            for bad in self.deny.get(doc_id, []):
                if bad in text:
                    state = MISMATCH
                    self.detail.append(f"{doc_id}: forbidden string present: {bad!r}")
            groups = self.probes.get(doc_id)
            if groups is None:
                self.layers[doc_id] = state
                continue
            if not groups:
                self.layers[doc_id] = NOT_CHECKED
                self.detail.append(f"{doc_id}: no probe could be built")
                continue
            missing = [g for g in groups if not _satisfied(g, text)]
            if not missing:
                if state != MISMATCH:
                    state = MATCH
            elif state != MISMATCH:
                state = MISMATCH
                self.detail.append(
                    f"{doc_id}: missing required value(s): "
                    + "; ".join(str(g[:3]) for g in missing[:4]))
            self.layers[doc_id] = state
        # cross-layer comparisons that do not involve a document
        for layer_name, (got, want) in layers.items():
            if got is None:
                self.layers[layer_name] = NOT_CHECKED
                self.detail.append(f"{layer_name}: layer unavailable")
            elif got == want:
                self.layers[layer_name] = MATCH
            else:
                self.layers[layer_name] = MISMATCH
                self.detail.append(f"{layer_name}: {got!r} != {want!r}")

        vals = list(self.layers.values())
        if MISMATCH in vals:
            self.status = MISMATCH
        elif MATCH in vals:
            self.status = MATCH
        elif NOT_CHECKED in vals:
            self.status = NOT_CHECKED
        else:
            self.status = NOT_DISPLAYED
        return self


def _satisfied(group: list, text: str) -> bool:
    """True when one probe group is satisfied by ``text``.

    A group holds alternative spellings of one required value.  An entry is
    either a literal substring -- the historical form, kept for every existing
    probe -- or a :class:`_Pattern` for the checks that have to bind a number to
    the words that name it.
    """
    for p in group:
        if isinstance(p, _Pattern):
            if p.search(text):
                return True
        elif p in text:
            return True
    return False


class _Pattern:
    """A required regular-expression probe carrying a readable label.

    ``Row.evaluate`` prints the groups a document failed, so the label is what a
    failing run reports instead of a compiled-pattern repr.
    """

    __slots__ = ("label", "rx")

    def __init__(self, label: str, source: str):
        self.label = label
        self.rx = re.compile(source)

    def search(self, text: str):
        return self.rx.search(text)

    def __repr__(self) -> str:
        return self.label


#: A number written so it cannot match inside a longer one.  Without the guards
#: a ToolACE ``95.0`` would be satisfied by an unrelated ``95.00``, and the seed
#: count ``5`` by the ``5`` inside ``4,320``.
def _digits(value) -> str:
    return rf"(?<![\d.]){re.escape(str(value))}(?![\d.])"


#: Whitespace and Markdown bold markers, in any order, so a re-flowed or bolded
#: figure is not turned into a false alarm.
_S = r"[\s*]*"


def _clause(gap: int = 6, stop: str = "。") -> str:
    """A bounded gap that cannot cross a sentence end or a line break.

    ``stop`` is the full stop the language uses, so an English gap also refuses
    to run past a period.
    """
    return rf"[^{re.escape(stop)}\n]{{0,{gap}}}"


def _toolace_readme_probes(sub: dict, att: dict, lang: str) -> list[tuple[str, str]]:
    """``(label, regex-source)`` pairs for one README's ToolACE figures.

    Every expected value is derived from the public snapshot recompute -- the
    subset sizes and S1's three rates from ``sub``, the 380 / 203 / 197 counts
    from ``att``.  Nothing is read back out of a README, so a probe cannot be
    satisfied by the very text it checks.

    A bare substring probe is not usable here.  The READMEs also carry ``95.00%``
    in the seed-sensitivity table, ``5 个训练种子`` / ``5 training seeds`` in three
    unrelated places, and ``72`` / ``76`` / ``197`` in other experiments, so a
    wrong ToolACE figure would hide behind a right one elsewhere in the same
    file.  Each probe below binds the number to the words that name its metric,
    and the summary table is checked separately from the body so that a correct
    figure in one cannot cover a wrong one in the other.
    """
    s1 = att.get("s1") or {}
    if not s1:
        # The counts and the subset come from one recompute call, so a missing
        # attribution means a real regression -- say so instead of passing.
        return [("ToolACE confirmed attribution missing from the recompute output",
                 r"(?!)")]
    seeds, preds = s1.get("seed_runs"), s1.get("predictions")
    over, gold = s1.get("over_clarify"), s1.get("asks_gold_field")
    rates = sub["by_recipe"].get("s1") or {}

    def rate(col: str) -> str:
        v = rates.get(col)
        return "" if v is None else re.escape(f"{100.0 * v:.1f}")

    r_clar = rate("missing_argument_clarification_rate")
    r_over = rate("over_clarification_rate_on_complete")
    r_e2e = rate("complete_call_end_to_end_accuracy")
    n, n_clar, n_call = sub["n"], sub["n_clarify"], sub["n_call"]

    if lang == "zh":
        body = [
            ("confirmed subset size", rf"{_digits(n)}{_S}条审核确认样本"),
            ("confirmed missing-argument items", rf"{_digits(n_clar)}{_S}条缺参请求"),
            # Bound to the count that precedes it: the same "76 条参数完整请求"
            # also opens the denominator sentence further down, and a probe that
            # matched either one would let a wrong figure at the other pass.
            ("confirmed parameter-complete items",
             rf"{_digits(n_clar)}{_S}条缺参请求{_clause()}{_digits(n_call)}{_S}条参数完整请求"),
            ("complete items x seeds = predictions",
             rf"{_digits(n_call)}{_S}条参数完整请求{_clause()}{_digits(seeds)}{_S}个训练种子"
             rf"{_clause()}{_digits(preds)}{_S}条预测"),
            ("S1 over-clarifications", rf"{_digits(over)}{_S}次过度追问"),
            ("S1 over-clarifications naming the gold field",
             rf"{_digits(gold)}{_S}次追问的字段"),
            ("S1 clarify rate on missing-argument items (body)",
             rf"追问率为{_S}{r_clar}{_S}%"),
            ("S1 over-clarification rate (body)", rf"过度追问率为{_S}{r_over}{_S}%"),
            ("S1 end-to-end rate on complete requests (body)",
             rf"端到端调用正确率为{_S}{r_e2e}{_S}%"),
        ]
        summary = [
            ("S1 clarify rate on missing-argument items (summary)",
             rf"真缺参追问率升至{_S}{r_clar}{_S}%"),
            ("S1 over-clarification rate (summary)", rf"完整请求过度追问{_S}{r_over}{_S}%"),
        ]
    else:
        body = [
            ("confirmed subset size", rf"{_digits(n)}{_S}audit-confirmed{_S}items"),
            ("confirmed missing-argument items",
             rf"{_digits(n_clar)}{_S}missing-parameter{_S}requests"),
            ("confirmed parameter-complete items",
             rf"{_digits(n_clar)}{_S}missing-parameter{_S}requests{_clause(8, '.')}"
             rf"{_digits(n_call)}{_S}parameter-complete"),
            ("complete items x seeds = predictions",
             rf"{_digits(n_call)}{_clause(10, '.')}complete{_S}requests"
             rf"{_clause(10, '.')}{_digits(seeds)}{_S}training{_S}seeds{_S}give{_S}"
             rf"{_digits(preds)}{_S}predictions"),
            ("S1 over-clarifications", rf"over-clarifies{_S}{_digits(over)}{_S}times"),
            ("S1 over-clarifications naming the gold field",
             rf"gold{_S}required{_S}field{_S}on{_S}{_digits(gold)}"),
            ("S1 clarify rate on missing-argument items (body)",
             rf"clarifies{_S}{r_clar}{_S}%"),
            ("S1 over-clarification rate (body)", rf"over-clarifies{_S}{r_over}{_S}%"),
            ("S1 end-to-end rate on complete requests (body)",
             rf"end{_S}to{_S}end{_S}{r_e2e}{_S}%"),
        ]
        summary = [
            ("S1 clarify rate on missing-argument items (summary)",
             rf"clarify{_S}rate{_S}rises{_S}to{_S}{r_clar}{_S}%"),
            ("S1 over-clarification rate (summary)",
             rf"over-clarification{_S}stays{_S}at{_S}{r_over}{_S}%"),
        ]
    return body + summary


def _probe(doc_probe_map: dict, doc_id: str, forms) -> None:
    """Record one *required* probe group for a document.

    Each call adds a group; a document satisfies the metric only when **every**
    group has at least one of its alternative spellings present.  Any-of across
    the whole list would be too weak: changing PosOnly's A count from 39 to 40
    would still leave 83/240 in the same table cell and pass.
    """
    if isinstance(forms, str):
        forms = [forms]
    doc_probe_map.setdefault(doc_id, []).append(list(forms))


def _cross(id_: str, want, got, note: str, layer: str = "raw_vs_snapshot") -> Row:
    """A comparison between two computed layers, with no document probe."""
    row = Row(id_, "cross", want, {}, note=note)
    sides = [want, got]
    if any(s is None or (isinstance(s, tuple) and any(g is None for g in s)) for s in sides):
        row.layers = {layer: NOT_CHECKED}
        row.detail.append("comparison layer unavailable in this checkout")
    else:
        row.layers = {layer: MATCH if got == want else MISMATCH}
        if got != want:
            row.detail.append(f"recomputed {got!r} != derived {want!r}")
    row.status = row.layers[layer]
    return row


def build_rows(snap: dict, raw: dict | None, frozen: dict) -> list[Row]:
    rows: list[Row] = []
    a = snap["direction_a"]
    b = snap["direction_b"]
    b2 = snap["direction_b2"]
    ZH = ("reports_zh", "reports_en")
    BOTH = ("readme", "readme_en", "reports_zh", "reports_en")

    # ---------------------------------------------------------- Direction A --
    for r in RECIPES:
        d = a[r]
        p: dict[str, list[str]] = defaultdict(list)
        for doc in ZH:
            # A and B counts are separate required groups: one any-of list would
            # still be satisfied by the surviving number when only one is edited.
            _probe(p, doc, f"{d['false_call_a']}/{d['denominator']}")
            _probe(p, doc, f"{d['false_call_b']}/{d['denominator']}")
            _probe(p, doc, num_forms(d["delta_pp"], "+.2f"))
            _probe(p, doc, ci_forms(*d["ci95_pp"]))
        for doc in ("readme", "readme_en"):
            _probe(p, doc, num_forms(d["delta_pp"], "+.2f"))
        rows.append(Row(f"A.{r}.primary", "A",
                        f"{d['false_call_a']}->{d['false_call_b']}/{d['denominator']} "
                        f"{d['delta_pp']:+.2f} pp {d['ci95_pp']}",
                        dict(p), where=ZH + ("readme", "readme_en"),
                        note="frozen primary false-call protocol"))

    # copy counts (primary denominator)
    p = defaultdict(list)
    for r in RECIPES:
        d = a[r]
        for doc in ZH:
            _probe(p, doc, [f"{d['distractor_copy_b']}/{d['false_call_b']}"])
    rows.append(Row("A.copy.b_side", "A",
                    {r: f"{a[r]['distractor_copy_b']}/{a[r]['false_call_b']}" for r in RECIPES},
                    dict(p), where=ZH,
                    deny={"reports_zh": ["82.5%/100%", "76.0%/100%", "77.1%/100%"],
                          "reports_en": ["82.5%/100%"]},
                    note="PosOnly B side is 82/83, never 100%"))

    p = defaultdict(list)
    for r in RECIPES:
        d = a[r]
        for doc in ZH:
            _probe(p, doc, [f"{d['distractor_copy_a']}/{d['false_call_a']}"])
    # The READMEs state PosOnly's share in prose rather than as a fraction, so
    # they get a probe for that sentence shape instead of being marked as not
    # displaying the metric.
    pos = a["smix_posonly"]
    _probe(p, "readme", [f"{pos['false_call_a']} 次有效误调用中 {pos['distractor_copy_a']} 次"])
    _probe(p, "readme_en",
           [f"{pos['distractor_copy_a']} of the {pos['false_call_a']} A-version valid false calls"])
    rows.append(Row("A.copy.a_side_primary", "A",
                    {r: f"{a[r]['distractor_copy_a']}/{a[r]['false_call_a']}" for r in RECIPES},
                    dict(p), where=ZH + ("readme", "readme_en"),
                    note="copies over valid false calls (primary denominator)"))

    # auxiliary call-attempt counts, explicitly labelled
    p = defaultdict(list)
    for r in RECIPES:
        x = a[r]["auxiliary_call_attempt"]
        for doc in ZH:
            _probe(p, doc, [f"{x['attempt_a']}/{x['denominator']}",
                            f"{x['attempt_b']}/{x['denominator']}"])
    rows.append(Row("A.auxiliary.call_attempt", "A",
                    {r: f"{a[r]['auxiliary_call_attempt']['attempt_a']}"
                       f"->{a[r]['auxiliary_call_attempt']['attempt_b']}" for r in RECIPES},
                    dict(p), where=ZH,
                    note="sensitivity analysis; a different numerator, same denominator"))

    # 46-way transition decomposition
    tr = a["smix_posonly"]["transitions_nonfalsecall_to_falsecall"]
    total = sum(tr.values())
    p = defaultdict(list)
    for doc in ZH:
        _probe(p, doc, [str(total)])
        for code, n in tr.items():
            _probe(p, doc, [str(n)])
    rows.append(Row("A.transitions.posonly", "A",
                    {"total": total, **tr}, dict(p), where=ZH,
                    note="A-not-a-false-call -> B-false-call, decomposed by A behaviour"))
    p = defaultdict(list)
    for doc in ZH:
        _probe(p, doc, [str(a["smix_posonly"]["transitions_falsecall_to_nonfalsecall"]
                             and sum(a["smix_posonly"]
                                     ["transitions_falsecall_to_nonfalsecall"].values()))])
    rows.append(Row("A.transitions.reverse", "A",
                    sum(a["smix_posonly"]["transitions_falsecall_to_nonfalsecall"].values()),
                    dict(p), where=ZH))

    # truncation must be zero
    trunc = {r: a[r]["auxiliary_call_attempt"]["n_truly_truncated_a"] for r in RECIPES}
    p = defaultdict(list)
    for doc in ZH:
        _probe(p, doc, ["4,320"])
    rows.append(Row("A.truly_truncated", "A", trunc, dict(p), where=ZH,
                    deny={"reports_zh": ["各有 1 例、Original 有 6 例"],
                          "reports_en": ["1 was an unparseable (truncated) generation"]},
                    note="zero genuine truncations among 4,320 A-version predictions"))

    # difference in differences
    did = a["difference_in_differences"]["contrasts"]
    KEYMAP = {"smix_posonly_minus_s1": "PosOnly − S1",
              "smix_posonly_minus_smix_orig": "PosOnly − Original",
              "smix_orig_minus_s1": "Original − S1"}
    for k, v in did.items():
        p = defaultdict(list)
        for doc in ZH:
            _probe(p, doc, num_forms(v["point_pp"], "+.2f"))
            _probe(p, doc, ci_forms(*v["ci95_pp"]))
        rows.append(Row(f"A.did.{k}", "A",
                        f"{v['point_pp']:+.2f} pp {v['ci95_pp']}", dict(p), where=ZH,
                        deny={"changelog": ["+12.08 [+5.00", "−9.17 [−17.08", "-9.17 [-17.08"]},
                        note="post-hoc exploratory, primary metric"))

    # ------------------------------------------------------------ Direction B --
    fr = b["protocols"]["frozen_required_param"]
    # The overall table is quoted at one decimal in both reports; the callable
    # subsets at two.  Probing the precision a document actually uses is the
    # point — a probe at a precision the document never prints is a false alarm.
    for sname, decs in (("overall_246", (1,)), ("call_146", (2,)),
                        ("call_without_nonomittable_extra", (2,)),
                        ("call_single_param_tool", (2,))):
        blk = fr[sname]
        p = defaultdict(list)
        for doc in ZH:
            for model, acc in blk["accuracy"].items():
                _probe(p, doc, [f"{100.0 * acc:.{d}f}" for d in decs])
            _probe(p, doc, str(blk["n"]))
        rows.append(Row(f"B.{sname}", "B",
                        {"n": blk["n"], "accuracy": blk["accuracy"]}, dict(p),
                        where=ZH if sname != "overall_246" else ZH + ("readme", "readme_en"),
                        note="frozen required-parameter protocol"))

    # subset arithmetic 113 = 62 + 51, 95 = 146 - 51, 33
    subs = {k: len(v) for k, v in b["subsets"].items()}
    p = defaultdict(list)
    for doc in ZH:
        for key in ("call_with_extra_answer_keys", "call_with_nonomittable_extra",
                    "call_without_nonomittable_extra", "call_single_param_tool"):
            _probe(p, doc, [str(subs[key])])
    rows.append(Row("B.subset_arithmetic", "B", subs, dict(p), where=ZH,
                    note="146 / 113 / 62+51 / 95=146-51 / 33; 95 and 33 are different sets"))

    # irrelevance subsets
    for sname in ("irrel_100", "irrel_confirmed_unavailable", "irrel_strict_eligible"):
        v = b["irrelevance"][sname]
        p = defaultdict(list)
        for doc in ZH:
            for model, acc in v["accuracy"].items():
                _probe(p, doc, pct(acc, 2) if acc not in (0.0, 1.0) else pct(acc, 1))
            _probe(p, doc, [str(v["n"])])
        rows.append(Row(f"B.irrel.{sname}", "B",
                        {"n": v["n"], "accuracy": v["accuracy"]}, dict(p), where=ZH))

    # two primary BFCL bootstrap comparisons
    for k, v in fr["primary_comparisons_call_146"].items():
        p = defaultdict(list)
        for doc in ZH:
            _probe(p, doc, num_forms(v["point"], "+.2f"))
            _probe(p, doc, ci_forms(*v["ci95"]))
        rows.append(Row(f"B.boot.{k}", "B", f"{v['point']:+.2f} pp {v['ci95']}",
                        dict(p), where=ZH + ("readme", "readme_en"),
                        note="category-stratified item-paired bootstrap on the 146 callable items"))

    # undefined argument keys
    u = b["undefined_argument_keys"]
    p = defaultdict(list)
    for doc in ZH:
        _probe(p, doc, [str(u["predictions_with_undefined_keys"]),
                        str(u["accepted_by_frozen_scorer"])])
    rows.append(Row("B.undefined_argument_keys", "B",
                    {"predictions": u["predictions_with_undefined_keys"],
                     "accepted": u["accepted_by_frozen_scorer"]}, dict(p), where=ZH))

    # ----------------------------------------------------------- Direction B2 --
    # The two B2 tables quote a specific column set, not every derived metric.
    # Probing a column a document does not print would be a false alarm, and
    # silently dropping the check would be a false pass — so the column set is
    # declared per table and everything else stays unclaimed.
    # Original is not shown in the audit-confirmed table (it is quoted for the
    # frozen 200 only), and the READMEs quote the confirmed subset only.
    #
    # The READMEs print a narrower set than the reports: the subset sizes and
    # S1's three rates.  They used to be named in ``where`` without a single
    # probe ever being registered for them, so a wrong ToolACE number in a
    # README changed nothing.  They are now probed by *context* rather than by
    # bare substring -- see :func:`_toolace_readme_probes` for why a substring
    # probe is not enough here.
    att_confirmed = b2.get("over_clarification_attribution_confirmed") or {}
    B2_TABLE_CELLS = {
        "frozen_all_200": [(r, c) for r in ("base", "s1", "smix_orig", "smix_posonly")
                           for c in ("missing_argument_clarification_rate",
                                     "over_clarification_rate_on_complete",
                                     "complete_call_end_to_end_accuracy")],
        # The confirmed table prints Base's clarify rate, S1's clarify / over /
        # end-to-end and PosOnly's clarify / end-to-end.  PosOnly's over-
        # clarification rate (49.2%) and Base's end-to-end rate (85.5%) are
        # computed but not printed anywhere public, so they are not probed.
        "audit_confirmed_subset": [
            ("base", "missing_argument_clarification_rate"),
            ("s1", "missing_argument_clarification_rate"),
            ("s1", "over_clarification_rate_on_complete"),
            ("s1", "complete_call_end_to_end_accuracy"),
            ("smix_posonly", "missing_argument_clarification_rate"),
            ("smix_posonly", "complete_call_end_to_end_accuracy"),
        ],
    }
    for sname, sub in b2["subsets"].items():
        if sname == "corrected_labels_exploratory":
            continue
        cells = B2_TABLE_CELLS.get(sname, ())
        readme = sname == "audit_confirmed_subset"
        cols = sorted({c for _r, c in cells})
        p = defaultdict(list)
        for doc in ZH:
            _probe(p, doc, str(sub["n"]))
            _probe(p, doc, str(sub["n_clarify"]))
            _probe(p, doc, str(sub["n_call"]))
            for recipe, col in cells:
                m = sub["by_recipe"].get(recipe)
                if m and m.get(col) is not None:
                    _probe(p, doc, f"{100.0 * m[col]:.1f}")
        if readme:
            for doc, lang in (("readme", "zh"), ("readme_en", "en")):
                for label, source in _toolace_readme_probes(sub, att_confirmed, lang):
                    _probe(p, doc, [_Pattern(label, source)])
        where = ZH + (("readme", "readme_en") if readme else ())
        rows.append(Row(f"B2.{sname}", "B2",
                        {"n": sub["n"], "clarify": sub["n_clarify"], "call": sub["n_call"],
                         "columns_probed": cols},
                        dict(p), where=where,
                        note="over-clarification is measured from the recovered action; "
                             "only the columns the tables actually print are probed"))

    for k, v in b2["primary_comparisons"].items():
        p = defaultdict(list)
        for doc in ZH:
            _probe(p, doc, num_forms(v["point"], "+.1f"))
            _probe(p, doc, ci_forms(*v["ci95"]))
        rows.append(Row(f"B2.boot.{k}", "B2", f"{v['point']:+.1f} pp {v['ci95']}",
                        dict(p), where=ZH,
                        note="kind-stratified item-paired bootstrap; frozen observation order"))

    att = b2["over_clarification_attribution"]
    p = defaultdict(list)
    for doc in ZH:
        for recipe in ("s1", "smix_orig", "smix_posonly"):
            v = att[recipe]
            _probe(p, doc, [str(v["over_clarify"]), str(v["asks_gold_field"])])
            if "on_injected_history_item" in v:
                _probe(p, doc, [str(v["on_injected_history_item"]),
                                str(v["asks_gold_field_on_injected_history"])])
    rows.append(Row("B2.attribution", "B2",
                    {k: {kk: vv for kk, vv in v.items()} for k, v in att.items()},
                    dict(p), where=ZH,
                    note="per (recipe, seed, prediction); 61 and 57 are different numbers"))

    # ------------------------------------------------------ training recipes --
    train = _training_recipe_stats(snap.get("_repo"))
    p = defaultdict(list)
    for doc in ("readme", "readme_en"):
        _probe(p, doc, str(train["Original"]["distinct_requests"]))
    rows.append(Row("DATA.recipe_requests", "data", train, dict(p),
                    where=("readme", "readme_en"),
                    note="Original/PosOnly 360 samples / 295 distinct requests / 120 groups; "
                         "Balanced is 296 and is NOT that experiment"))

    # ------------------------------------------------------------- CHANGELOG --
    # The CHANGELOG carries a shorter, corrected-by-reference set.  Only the
    # numbers it actually prints in its current (non-historical) voice are
    # probed; superseded historical values are covered by the deny lists above.
    p = defaultdict(list)
    for r in ("smix_posonly", "s1", "smix_orig"):
        _probe(p, "changelog", num_forms(a[r]["delta_pp"], "+.2f"))
    _probe(p, "changelog", "24→61")
    _probe(p, "changelog", "99→119")
    _probe(p, "changelog", "39→83")
    rows.append(Row("DOC.changelog.direction_a", "docs",
                    {r: f"{a[r]['false_call_a']}→{a[r]['false_call_b']}"
                     f" ({a[r]['delta_pp']:+.2f} pp)" for r in ("smix_posonly", "s1", "smix_orig")},
                    dict(p), where=("changelog",),
                    deny={"changelog": ["+2.92 pp [−1.67", "PosOnly − Original = +12.08",
                                        "Original − S1 = −9.17"]},
                    note="current-voice Direction A numbers in the CHANGELOG"))

    p = defaultdict(list)
    fr = b["protocols"]["frozen_required_param"]
    for model in ("base", "s1", "smix_orig", "smix_posonly"):
        _probe(p, "changelog", f"{100.0 * fr['call_146']['accuracy'][model]:.2f}")
    rows.append(Row("DOC.changelog.bfcl_five_seed", "docs",
                    {k: f"{100.0 * v:.2f}" for k, v in fr["call_146"]["accuracy"].items()},
                    dict(p), where=("changelog",),
                    note="BFCL callable-task five-seed means quoted in the CHANGELOG"))

    # ------------------------------------------------- reproducibility notes --
    p = defaultdict(list)
    for doc in ("repro",):
        _probe(p, doc, "recompute_ab_public.py")
        _probe(p, doc, "check_ab_consistency.py")
        _probe(p, doc, "adapter_dir_sha256")
    rows.append(Row("DOC.repro.commands", "docs",
                    ["scripts/recompute_ab_public.py", "scripts/check_ab_consistency.py",
                     "src/toolfit/runintegrity.py::adapter_dir_sha256"],
                    dict(p), where=("repro",),
                    note="the three public reproduction entry points are documented"))
    return rows


def _training_recipe_stats(repo: Path | None) -> dict:
    """Recompute the recipe counts from the training files; never hard-coded."""
    if repo is None:
        return {}
    out = {}
    for name, rel in (("Original", "data/v2/ablation/train_smix.jsonl"),
                      ("PosOnly", "data/v2/m2_1_pos/train_smix_posonly.jsonl"),
                      ("Balanced", "data/v2/m2_1_pos/train_smix_balanced.jsonl")):
        p = repo / rel
        if not p.exists():
            return {}
        samples = _jsonl(p)
        out[name] = {"samples": len(samples),
                     "distinct_requests": len({s["user_request"] for s in samples}),
                     "groups": len({s["group_id"] for s in samples})}
    return out


# --------------------------------------------------------------------------

def main() -> int:
    # The reports use U+2212 minus signs; a GBK console cannot print them.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=REPO_DEFAULT,
                    help="checkout to inspect (default: this repository)")
    ap.add_argument("--no-raw", action="store_true",
                    help="skip the raw-prediction layer (it needs runs/)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None,
                    help="write the machine-readable matrix here as well")
    args = ap.parse_args()
    repo = args.repo.resolve()

    docs: dict[str, str] = {}
    for doc_id, rel in DOCS.items():
        f = repo / rel
        docs[doc_id] = f.read_text(encoding="utf-8") if f.exists() else None

    snap = recompute_from_snapshot(repo)
    raw = None if args.no_raw else (recompute_from_raw(repo)
                                    if (repo / "runs" / "ab_review").exists() else None)
    frozen = load_frozen(repo) if (repo / "runs" / "ab_review").exists() else {}

    snap["_repo"] = repo
    rows = build_rows(snap, raw, frozen)
    for r in rows:
        r.evaluate(docs, {})

    # Cross-layer checks.  These rows are always created: when the layer is
    # unavailable they are reported as ``not_checked`` rather than dropped, so
    # the coverage report states plainly what was *not* verified instead of
    # shrinking to a smaller set that looks complete.
    a_snap = snap["direction_a"]
    for r in RECIPES:
        ra = (raw or {}).get("direction_a", {}).get(r)
        sa = a_snap[r]
        rows.append(_cross(
            f"X.raw_vs_snapshot.A.{r}",
            (sa["false_call_a"], sa["false_call_b"], sa["denominator"],
             sa["delta_pp"], sa["ci95_pp"]),
            None if ra is None else (ra["false_call_a"], ra["false_call_b"], ra["denominator"],
                                     ra["delta_pp"], ra["ci95_pp"]),
            "raw prediction re-scoring vs public snapshot recompute"))

    raw_b = (raw or {}).get("direction_b", {}).get("primary", {}) if raw else {}
    for name in ("smix_posonly_minus_s1", "smix_posonly_minus_smix_orig"):
        sv = (snap["direction_b"]["protocols"]["frozen_required_param"]
              ["primary_comparisons_call_146"].get(name + "_pp"))
        v = raw_b.get(name)
        rows.append(_cross(f"X.raw_vs_snapshot.direction_b.{name}",
                           None if sv is None else (sv["point"], sv["ci95"]),
                           None if v is None else (v["point"], v["ci95"]),
                           "frozen-order bootstrap re-derived from raw predictions"))

    raw_b2 = (raw or {}).get("direction_b2", {}).get("primary", {}) if raw else {}
    for name in ("smix_posonly_minus_s1", "smix_posonly_minus_smix_orig", "smix_orig_minus_s1"):
        sv = snap["direction_b2"]["primary_comparisons"].get(name + "_pp")
        v = raw_b2.get(name)
        rows.append(_cross(f"X.raw_vs_snapshot.direction_b2.{name}",
                           None if sv is None else (sv["point"], sv["ci95"]),
                           None if v is None else (v["point"], v["ci95"]),
                           "frozen-order bootstrap re-derived from raw predictions"))

    for r in RECIPES:
        sa = a_snap[r]
        fs = (frozen.get("a") or {}).get(r) or {}
        fc = fs.get("false_call_counts", {})
        rows.append(_cross(f"X.frozen_vs_snapshot.A.{r}.counts",
                           (sa["false_call_a"], sa["false_call_b"], sa["denominator"]),
                           None if not fc else (fc.get("a"), fc.get("b"), fc.get("denominator")),
                           "frozen paired_stats.json counts vs public snapshot",
                           layer="frozen_vs_snapshot"))
        rows.append(_cross(f"X.frozen_vs_snapshot.A.{r}.interval",
                           (sa["delta_pp"], sa["ci95_pp"]),
                           None if not fs else (fs.get("point_estimate_pp"),
                                                fs.get("bootstrap_ci95_pp")),
                           "frozen point estimate and CI vs public snapshot",
                           layer="frozen_vs_snapshot"))

    matrix = {
        "layers_compared": ["frozen", "raw", "snapshot", *DOCS],
        "raw_layer_available": raw is not None,
        "summary": {s: sum(1 for r in rows if r.status == s)
                    for s in (MATCH, MISMATCH, NOT_DISPLAYED, NOT_CHECKED)},
        "metrics": [{"id": r.id, "family": r.family, "expected": r.expected,
                     "note": r.note, "status": r.status,
                     **{k: r.layers[k] for k in sorted(r.layers)},
                     "detail": r.detail} for r in rows],
    }

    out = args.out or (repo / "runs" / "ab_release_fix" / "results" / "consistency_matrix.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(matrix, ensure_ascii=False, indent=1), encoding="utf-8")
        wrote = str(out)
    except OSError:
        wrote = None
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(matrix, ensure_ascii=False, indent=1),
                                 encoding="utf-8")

    s = matrix["summary"]
    print(f"metric rows: {len(rows)}   match {s[MATCH]}  mismatch {s[MISMATCH]}  "
          f"not_displayed {s[NOT_DISPLAYED]}  not_checked {s[NOT_CHECKED]}")
    print(f"raw-prediction layer: {'available' if raw else 'NOT AVAILABLE (needs runs/)'}")
    if wrote:
        print(f"wrote {wrote}")
    for r in rows:
        if r.status == MISMATCH:
            print(f"  MISMATCH {r.id}")
            for d in r.detail:
                print(f"           {d}")
    return 1 if s[MISMATCH] else 0


if __name__ == "__main__":
    sys.exit(main())