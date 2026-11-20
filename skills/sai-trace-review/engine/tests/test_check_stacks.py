"""Each recommendation names the NVIDIA stack that carries its fix, or says why none fits (design §4). `check` holds the
stack to the catalog snapshot the digest keeps, as it holds a rule to the rulebook's, and its prose to the rules that
hold every other field. A digest made before the catalog asks for no stack. The checks run against a synthetic snapshot
(traces.STACKS), so they hold the contract and not the shipped catalog's content; the shipped catalog meets them in the
last tests. Synthetic traces only."""

import copy
from pathlib import Path

import pytest
from sai_trace.check import DOC_SITES, check, doc_url
from sai_trace.stacks import load_catalog

from tests.traces import (NO_STACK_WHY, STACKS, VALID, cli, fake_resolve, make_review_run, make_run,
                          rewrite_stacks, write_analysis)

CATALOG = load_catalog()
HOW = "Routes each turn to the worker that already holds the shared prefix, so it isn't prefilled again."
HOW_300 = " ".join(["abcd"] * 60) + "e"                      # exactly 300 characters
NEEDS_STACK = "needs a stack (a catalog id, or none with stack_why)"
NOT_A_LIST = "must be a list of {id, how}, or none with a stack_why"
NEEDS_ID = "needs an id: an id from the NVIDIA stack catalog"
OUTSIDE = "{} isn't NVIDIA documentation or one of the rulebook's sources"
PEOPLE = "names one of the people a customer report leaves out (not repeated here): an owner goes in a suggestion"
MISSING = object()                                          # a field the analysis leaves out


@pytest.fixture
def run(tmp_path, flagged_trace) -> Path:
    """A review of the flagged trace whose digest keeps the synthetic catalog."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    rewrite_stacks(run)
    return run


def errors(run, **kwargs) -> list:
    return [p for p in check(run, fake_resolve, **kwargs) if p.level == "error"]


def said(found: list) -> set[tuple[str, str]]:
    return {(p.where, p.message) for p in found}


def analysis(fields: dict | None = None, **changes) -> dict:
    """VALID, whose R1 says no NVIDIA stack fits, with a second recommendation, R2, whose stack fit is `fields`, and
    `changes` to its top-level fields."""
    data = copy.deepcopy(VALID)
    if fields is not None:
        data["recommendations"].append({
            "id": "R2", "title": "Keep the shared prefix cacheable", "priority": "next", "effort": "M",
            "addresses": ["F1"], "steps": ["Keep the prefix stable."], "expected": "Fewer prompt tokens are read again.",
            **fields})
    data.update(changes)
    return data


def with_r2(run: Path, fields: dict, **kwargs) -> list:
    """The errors check finds in VALID with an R2 that carries `fields`."""
    write_analysis(run, analysis(fields))
    return errors(run, **kwargs)


def left_out(**fields) -> dict:
    """Fields with the ones set to MISSING left out."""
    return {key: value for key, value in fields.items() if value is not MISSING}


# ---- what check accepts ----------------------------------------------------------------------------------------------

def test_a_valid_stack_and_a_valid_none_pass(run):
    """One or two catalog ids, each with a how of at most 300 characters; or none, with a reason: no error and no
    warning, next to R1, which says none fits."""
    for fields in ({"stack": [{"id": "synthetic-serving", "how": HOW}]},
                   {"stack": [{"id": "synthetic-serving", "how": HOW}, {"id": "synthetic-router", "how": HOW}]},
                   {"stack": [{"id": "synthetic-serving", "how": HOW_300}]},
                   {"stack": "none", "stack_why": "The fix is the order of the agent's own prompt sections."}):
        assert with_r2(run, fields) == [], fields
        assert check(run, fake_resolve) == [], fields


def test_a_stack_is_held_to_the_digests_snapshot_not_the_shipped_catalog(run):
    """A review stays with the catalog it was made with, as it stays with the rulebook: an id the shipped catalog lists
    and the digest's snapshot doesn't is unknown, and one only the snapshot lists is fine."""
    shipped = CATALOG.entries[0].id
    assert shipped not in {entry["id"] for entry in STACKS["entries"]}
    assert said(with_r2(run, {"stack": [{"id": shipped, "how": HOW}]})) == {
        ("R2 stack", f"{shipped} isn't in the NVIDIA stack catalog")}
    assert with_r2(run, {"stack": [{"id": "synthetic-serving", "how": HOW}]}) == []


# ---- what check refuses, naming the recommendation ----------------------------------------------------------------

def test_an_unknown_stack_id_is_refused(run):
    assert said(with_r2(run, {"stack": [{"id": "unknown-id", "how": HOW}]})) == {
        ("R2 stack", "unknown-id isn't in the NVIDIA stack catalog")}


@pytest.mark.parametrize("retired, then", [
    ("synthetic-old", "use synthetic-serving or synthetic-router"),
    ("synthetic-older", "use synthetic-serving"),
    ("synthetic-oldest", "use synthetic-serving, synthetic-router or synthetic-cache"),
    ("synthetic-orphan", "NVIDIA names no replacement"),
])
def test_a_retired_stack_is_refused_with_its_replacements(run, retired, then):
    """The refusal says what to use instead; where NVIDIA names none (the Data Flywheel blueprint), it says so, and
    doesn't leave a "use" with nothing after it."""
    assert said(with_r2(run, {"stack": [{"id": retired, "how": HOW}]})) == {("R2 stack", f"{retired} is retired; {then}")}


def test_more_than_two_stacks_are_refused(run):
    three = [{"id": name, "how": HOW} for name in ("synthetic-serving", "synthetic-router", "synthetic-cache")]
    assert said(with_r2(run, {"stack": three})) == {("R2 stack", "at most 2 stacks")}
    three[2]["id"] = "unknown-id"                                  # each is still held to the catalog
    assert said(with_r2(run, {"stack": three})) == {
        ("R2 stack", "at most 2 stacks"), ("R2 stack", "unknown-id isn't in the NVIDIA stack catalog")}


@pytest.mark.parametrize("how", [MISSING, None, "", "   ", HOW_300 + "f", 5, ["a", "b"]],
                         ids=["left out", "null", "empty", "blank", "301 characters", "a number", "a list"])
def test_a_stack_needs_a_how_of_at_most_300_characters(run, how):
    item = left_out(id="synthetic-serving", how=how)
    assert said(with_r2(run, {"stack": [item]})) == {("R2 stack[0]", "needs a how (at most 300 characters)")}
    # The second stack is named by its own index.
    assert said(with_r2(run, {"stack": [{"id": "synthetic-router", "how": HOW}, item]})) == {
        ("R2 stack[1]", "needs a how (at most 300 characters)")}


@pytest.mark.parametrize("why", [MISSING, None, "", "   ", 5, ["x"]],
                         ids=["left out", "null", "empty", "blank", "a number", "a list"])
def test_none_needs_a_stack_why(run, why):
    assert said(with_r2(run, left_out(stack="none", stack_why=why))) == {("R2", "stack none needs a stack_why")}


@pytest.mark.parametrize("fields", [{}, {"stack": None}, {"stack": []}, {"stack": ""}, {"stack": "   "},
                                    {"stack_why": "Nothing fits."}],
                         ids=["left out", "null", "an empty list", "empty", "blank", "only a reason"])
def test_a_recommendation_needs_a_stack(run, fields):
    """Where the digest keeps the catalog, every recommendation says which stack carries its fix, or that none does."""
    assert said(with_r2(run, fields)) == {("R2", NEEDS_STACK)}
    data = analysis()                                              # and so does the first one, as an analysis wrote it
    data["recommendations"][0].pop("stack")
    data["recommendations"][0].pop("stack_why")
    write_analysis(run, data)
    assert said(errors(run)) == {("R1", NEEDS_STACK)}


@pytest.mark.parametrize("fields, where, message", [
    ({"stack": "synthetic-serving"}, "R2 stack", NOT_A_LIST),
    ({"stack": "None"}, "R2 stack", NOT_A_LIST),
    ({"stack": {"id": "synthetic-serving", "how": HOW}}, "R2 stack", NOT_A_LIST),
    ({"stack": 5}, "R2 stack", NOT_A_LIST),
    ({"stack": ["synthetic-serving"]}, "R2 stack[0]", "a stack is {id, how}"),
    ({"stack": [{"how": HOW}]}, "R2 stack[0]", NEEDS_ID),
    ({"stack": [{"id": 5, "how": HOW}]}, "R2 stack[0]", NEEDS_ID),
    ({"stack": [{"id": ["synthetic-serving"], "how": HOW}]}, "R2 stack[0]", NEEDS_ID),
    ({"stack": [{"id": "synthetic-serving", "how": HOW}, {"id": "synthetic-serving", "how": HOW}]}, "R2 stack",
     "synthetic-serving is given twice"),
], ids=["a bare id", "None in capitals", "a mapping", "a number", "an id in the list", "no id", "a number id",
        "a list id", "twice"])
def test_a_stack_of_the_wrong_shape_is_refused_by_what_it_is(run, fields, where, message):
    assert said(with_r2(run, fields)) == {(where, message)}


# ---- the prose a stack fit holds --------------------------------------------------------------------------------------

def test_a_stacks_prose_is_held_like_every_other_field(run):
    """`how` and `stack_why` are text the report shows: personal data and any link but NVIDIA's documentation or the
    rulebook's sources are refused, and the error names the recommendation."""
    email = {"stack": [{"id": "synthetic-serving", "how": "Ask person@example.com for the endpoint."}]}
    assert said(with_r2(run, email)) == {("R2.stack[0].how", "holds an email (values aren't repeated here): remove it")}
    link = {"stack": [{"id": "synthetic-serving", "how": "See [the guide](https://example.com/guide)."}]}
    assert said(with_r2(run, link)) == {("R2.stack[0].how", OUTSIDE.format("https://example.com/guide"))}
    why = {"stack": "none", "stack_why": "See [the guide](https://example.com/guide)."}
    assert said(with_r2(run, why)) == {("R2.stack_why", OUTSIDE.format("https://example.com/guide"))}
    docs = {"stack": [{"id": "synthetic-serving", "how": "See [the docs](https://docs.nvidia.com/synthetic/serving)."}]}
    assert with_r2(run, docs) == []


def test_a_customer_review_names_no_one_in_a_stack(run):
    """A data-model stack is a handoff to its owners, and a customer review names no people: the people it leaves out
    go in a suggestion, where the owner is named for the user only."""
    person = "Synthetic Owner Name"
    fields = {"stack": [{"id": "synthetic-tuner", "how": f"Hand the fine-tuning to {person}."}]}
    assert said(with_r2(run, fields, audience="customer", people=[person])) == {("R2.stack[0].how", PEOPLE)}
    data = analysis(fields, audience="internal", level="internal")  # an internal review may name them
    write_analysis(run, data)
    assert errors(run, audience="internal", people=[person]) == []


# ---- a digest made before the catalog --------------------------------------------------------------------------------

@pytest.mark.parametrize("snapshot", [None, "nope", {}, {"entries": "x"}],
                         ids=["no key", "not a mapping", "no entries", "entries not a list"])
def test_a_review_without_the_snapshot_is_unchanged(run, snapshot):
    """Review Focus 1: a digest made before the catalog existed asks for no stack, as before, and holds none: a stack
    written all the same has no catalog to be held to, so it isn't refused, and the report and the summary show nothing
    of it."""
    rewrite_stacks(run, snapshot)
    data = analysis()
    data["recommendations"][0].pop("stack")
    data["recommendations"][0].pop("stack_why")
    write_analysis(run, data)
    assert check(run, fake_resolve) == []                           # no error, no warning
    assert with_r2(run, {"stack": [{"id": "unknown-id", "how": HOW}]}) == []
    assert with_r2(run, {"stack": "none"}) == []
    assert with_r2(run, {}) == []


# ---- the documentation sites ------------------------------------------------------------------------------------------

def test_the_blueprints_organization_is_a_documentation_site(run):
    """The catalog's `doc` may sit on github.com/NVIDIA-AI-Blueprints (design §3), so check's documentation sites,
    which the report's links are held to, hold it too: a recommendation may link a page there as well."""
    assert "github.com/NVIDIA-AI-Blueprints" in DOC_SITES
    assert doc_url("https://github.com/NVIDIA-AI-Blueprints/rag-blueprint")
    assert doc_url("https://github.com/nvidia-ai-blueprints/rag-blueprint")
    for url in ("https://github.com/NVIDIA-AI-Blueprints/../other-org/x", "https://github.com/NVIDIA-AI-Blueprints-fork/x",
                "http://github.com/NVIDIA-AI-Blueprints/x", "https://evil.example/NVIDIA-AI-Blueprints/x"):
        assert not doc_url(url), url
    data = analysis()
    data["recommendations"][0]["nvidia"] = [
        {"url": "https://github.com/NVIDIA-AI-Blueprints/rag-blueprint", "title": "RAG Blueprint", "why": "fits"}]
    write_analysis(run, data)
    assert errors(run) == []


# ---- the shipped catalog ---------------------------------------------------------------------------------------------

def instead(ids: list[str]) -> str:
    """What a refusal says to do about a retired product, from its replacements (none: NVIDIA names none)."""
    if not ids:
        return "NVIDIA names no replacement"
    return "use " + (ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " or " + ids[-1])


def test_every_catalog_entry_can_be_named(tmp_path, flagged_trace):
    """The digest's own snapshot, made from the shipped catalog: each entry is a stack a recommendation may name."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    first = data["recommendations"][0]
    data["recommendations"] = [{**first, "id": f"R{number}", "stack": [{"id": entry.id, "how": HOW}]}
                               for number, entry in enumerate(CATALOG.entries, 1)]
    write_analysis(run, data)
    assert errors(run) == []


@pytest.mark.parametrize("retired", CATALOG.retired, ids=lambda item: item.id)
def test_a_retired_product_of_the_shipped_catalog_is_refused_naming_its_replacements(tmp_path, flagged_trace, retired):
    run = make_run(tmp_path, {"flagged": flagged_trace})
    assert said(with_r2(run, {"stack": [{"id": retired.id, "how": HOW}]})) == {
        ("R2 stack", f"{retired.id} is retired; {instead(list(retired.replaced_by))}")}


def test_the_agent_toolkit_is_refused_with_relay_and_helix(tmp_path, flagged_trace):
    run = make_run(tmp_path, {"flagged": flagged_trace})
    found = with_r2(run, {"stack": [{"id": "nemo-agent-toolkit", "how": HOW}]})
    assert [f"{p.where}: {p.message}" for p in found] == [
        "R2 stack: nemo-agent-toolkit is retired; use nemo-relay or nemo-helix"]


def test_the_data_flywheel_is_refused_and_no_replacement_is_named(tmp_path, flagged_trace):
    """NVIDIA names no replacement for the Data Flywheel blueprint, so its refusal doesn't invent one."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    found = with_r2(run, {"stack": [{"id": "data-flywheel-blueprint", "how": HOW}]})
    assert [f"{p.where}: {p.message}" for p in found] == [
        "R2 stack: data-flywheel-blueprint is retired; NVIDIA names no replacement"]


def test_cli_check_asks_each_recommendation_for_a_stack(tmp_path, flagged_trace):
    review = make_review_run(tmp_path, {"flagged": flagged_trace})
    data = analysis()
    first = data["recommendations"][0]
    for key in ("nvidia", "stack", "stack_why"):                    # no resolver for a ref on the command line
        first.pop(key)
    write_analysis(review.review_dir, data)
    bad = cli("check", review.review_dir)
    assert bad.returncode == 1 and f"error   R1: {NEEDS_STACK}" in bad.stdout, bad.stdout + bad.stderr
    first["stack"], first["stack_why"] = "none", NO_STACK_WHY
    write_analysis(review.review_dir, data)
    ok = cli("check", review.review_dir)
    assert ok.returncode == 0, ok.stdout + ok.stderr
