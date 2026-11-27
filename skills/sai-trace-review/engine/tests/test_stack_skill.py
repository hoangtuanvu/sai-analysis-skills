"""What the review skill teaches about the NVIDIA stack, held to what the engine does with it: analysis.md's worked
example passes `check` against the shipped catalog, the limits and sites it quotes are the ones `check` holds, and every
lookup the skill and its checklist suggest finds a stack. The text is the skill's own, read where it lives (the repo's
.claude/skills/sai-trace-review). Synthetic traces only."""

import re
import subprocess

import pytest
import yaml
from sai_trace.check import DOC_SITES, MAX_HOW, MAX_STACKS, check
from sai_trace.stacks import load_catalog

from tests.traces import CLI, REFERENCES, fake_resolve, make_run, write_analysis

SKILL = REFERENCES.parent / "SKILL.md"
CHECKLIST = REFERENCES / "checklist.md"
GUIDE = REFERENCES / "analysis.md"


def flat(text: str) -> str:
    return " ".join(text.split())


def example() -> dict:
    """The guide's complete example: its one yaml block that starts with a title."""
    text = GUIDE.read_text()
    return yaml.safe_load(next(block for block in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)
                               if block.startswith("title:")))


def lookup(*words: str) -> list[str]:
    """The ids of the entries `stacks --problem <words>` prints, as the run sees them."""
    done = subprocess.run([*CLI, "stacks", "--problem", *words], capture_output=True, text=True, timeout=120,
                          check=False)
    assert done.returncode == 0, done.stderr
    return [line.split(" | ")[0] for line in done.stdout.splitlines() if re.match(r"[a-z0-9-]+ \| (?!retired)", line)]


def test_the_complete_example_passes_check_against_the_shipped_catalog(tmp_path, flagged_trace):
    """The example is what a run copies, so it must be one check accepts: each recommendation says which stack
    carries its fix, with a catalog id from the digest's snapshot (the shipped one here), or that none does."""
    run = make_run(tmp_path, {"trace-02": flagged_trace})
    write_analysis(run, example())
    found = [(p.where, p.message) for p in check(run, fake_resolve, audience="customer") if p.level == "error"]
    assert found == []


def test_the_example_shows_a_stack_fit_and_a_no_fit_and_the_fit_is_one_the_catalog_has():
    recs = example()["recommendations"]
    fits = [rec for rec in recs if isinstance(rec.get("stack"), list)]
    nones = [rec for rec in recs if rec.get("stack") == "none"]
    assert len(fits) >= 1 and len(nones) >= 1
    assert all(rec["stack_why"].strip() for rec in nones)
    ids = {entry.id for entry in load_catalog().entries}
    assert all(item["id"] in ids and item["how"].strip() for rec in fits for item in rec["stack"])
    # What it claims is what the entry says it fits: the example's finding raises the flag the entry's signal names.
    entry = next(e for e in load_catalog().entries if e.id == fits[0]["stack"][0]["id"])
    assert any("`untraced-gap`" in fit.signal for fit in entry.fits), "the example's stack fits its finding's flag"


def test_the_example_says_its_non_ga_stack_is_not_ga_in_the_how_a_customer_reads():
    """Step 6: a customer recommendation of an entry that isn't GA names its maturity in its `how`, and the report shows
    an `unlabeled` entry like a GA one. The example is a customer review that names NeMo Relay, which NVIDIA labels beta
    (its README and the banner on its documentation pages): its `how` says so, as runs copy it. An unlabeled
    entry would say its version, or that it is pre-1.0, where the catalog shows that."""
    data = example()
    assert data["audience"] == "customer"
    entries = {entry.id: entry for entry in load_catalog().entries}
    named = [(entries[item["id"]], item["how"]) for rec in data["recommendations"] if isinstance(rec.get("stack"), list)
             for item in rec["stack"]]
    assert any(entry.maturity != "ga" for entry, _ in named)
    assert [(entry.id, entry.maturity) for entry, _ in named] == [("nemo-relay", "beta")]
    for entry, how in named:
        if entry.maturity == "unlabeled":
            assert re.search(r"pre-1\.0|\b0\.x\b", how), (entry.id, how)
            assert any(re.search(r"\b0\.x\b", line) for line in entry.not_for), f"{entry.id}: the catalog shows no 0.x"
        elif entry.maturity != "ga":
            assert entry.maturity.replace("-", " ") in how.lower().replace("-", " "), (entry.id, how)


def test_the_skill_quotes_an_unlabeled_entrys_not_for_as_it_stands():
    """Step 6 says where an unlabeled entry's version is shown: `stacks` prints it in that entry's `not_for`. The entry the
    sentence names is unlabeled, as the sentence needs, and its `not_for` holds the version the sentence gives. (NeMo
    Relay was the example until NVIDIA's own label, beta, was found on 2026-11-27: the report labels it by itself.)"""
    step = flat(SKILL.read_text())
    step = step[step.index("## 6. Recommend"):step.index("## 7.")]
    found = re.search(r"\(`stacks` prints it: (NeMo \w+)'s `not_for` gives its latest release, (v\d+\.\d+\.\d+)\)", step)
    assert found, "step 6's sentence that quotes an entry's not_for"
    name, version = found.groups()
    entry = next(entry for entry in load_catalog().entries if entry.name.endswith(name))
    assert entry.maturity == "unlabeled", f"{entry.id} has a label, so the report shows it by itself"
    assert any(version in line for line in entry.not_for), (entry.id, version)


def test_the_guides_two_nemo_relay_examples_say_the_same():
    """The guide shows the stack field with NeMo Relay twice, in the field's section and in the complete example: a run
    copies either, so they carry the same `how`, the maturity included."""
    hows = re.findall(r'- id: nemo-relay[^\n]*\n\s+how: "(.*)"', GUIDE.read_text())
    assert len(hows) == 2 and hows[0] == hows[1]


def test_the_guide_quotes_the_limits_and_the_sites_check_holds():
    guide = flat(GUIDE.read_text())
    skill = flat(SKILL.read_text())
    assert f"at most {MAX_STACKS}" in guide and f"at most {MAX_HOW} characters" in guide
    assert f"at most {MAX_HOW} characters" in skill
    # Every documentation site check allows is in the guide's list of them (the Blueprints organization joined it).
    for site in DOC_SITES:
        assert site in guide, site
    assert "github.com/NVIDIA-AI-Blueprints" in guide


def test_the_guide_says_what_check_refuses_in_a_stack_fit():
    guide = flat(GUIDE.read_text())
    for words in ("isn't in the catalog the digest keeps", "is retired", "names its replacement",
                  "NVIDIA names none", "`none` without a `stack_why`", "a recommendation without a `stack`"):
        assert words in guide, words
    # A digest made before the catalog asks for none, and ignores one: the guide says so.
    assert "made before the catalog" in guide and "needs no `stack`" in guide


def test_every_lookup_the_skill_names_finds_a_stack():
    """Step 6 gives words as examples of one to three plain words. A run that tries them finds entries."""
    step = flat(SKILL.read_text())
    step = step[step.index("## 6. Recommend"):step.index("## 7.")]
    words = re.findall(r'"(latency|cache|retrieval|guardrails)"', step)
    assert sorted(set(words)) == ["cache", "guardrails", "latency", "retrieval"]
    for word in set(words):
        assert lookup(word), word


def test_every_lookup_the_checklist_suggests_finds_a_stack():
    text = CHECKLIST.read_text()
    section = text[text.index("## The NVIDIA stack: which problem to look up"):]
    asked = re.findall(r"`stacks --problem ([a-z -]+)`", section)
    assert len(asked) >= 8, asked
    for words in asked:
        assert lookup(*words.split()), words


# What the checklist's cache row says of NeMo Compass, whole: `stacks --problem cache` lists Compass beside the entries that
# are levers on a prefix, and Compass isn't one.
COMPASS_IS_NO_LEVER = ("NeMo Compass is no lever: it diagnoses recurring prompt-cache misses after tool-list changes, "
                       "across 3 or more traces, given per-call cache counts and the ordered tool definitions.")


def test_the_checklists_cache_row_says_nemo_compass_is_no_lever_and_what_it_needs():
    text = CHECKLIST.read_text()
    section = text[text.index("## The NVIDIA stack: which problem to look up"):]
    rows = [line for line in section.splitlines() if "`stacks --problem cache`" in line]
    assert len(rows) == 1, rows
    assert COMPASS_IS_NO_LEVER in rows[0], rows[0]
    # The row says what the catalog's Compass fit says: the same needs, and the same count of traces.
    compass = next(entry for entry in load_catalog().entries if entry.id == "nemo-compass")
    (fit,) = [fit for fit in compass.fits if fit.problem == "prefix-cache"]
    for words in ("recurring prompt-cache misses", "per-call cache counts", "ordered tool definitions"):
        assert words in fit.how, words
    in_fit = re.search(r"\bat least (\d+) traces\b", fit.how)
    in_row = re.search(r"\b(\d+) or more traces\b", rows[0])
    assert in_fit and in_row and in_fit.group(1) == in_row.group(1), (fit.how, rows[0])


@pytest.mark.parametrize("word", ["latency", "cache", "retrieval", "guardrails"])
def test_a_plain_word_finds_fewer_than_every_stack(word):
    """One to three plain words narrow the catalog: a word that matched everything would teach nothing."""
    assert 0 < len(lookup(word)) < len(load_catalog().entries)
