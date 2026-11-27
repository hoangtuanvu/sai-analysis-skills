"""The NVIDIA stack catalog (stacks.yaml) a trace review weighs for every recommendation: every entry cited from
NVIDIA's own public pages, its maturity NVIDIA's label or none, its fits tied to what a trace shows, the claims the
research could not confirm kept out, a loader that refuses a bad entry by name, a snapshot the digest keeps, and a
command that lists the entries without opening the file. Entries and sources are public material: no trace or customer
is involved here."""

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml

from sai_trace import stacks as engine_stacks
from sai_trace.check import MAX_HOW
from sai_trace.cli import main
from sai_trace.digest import build, write
from sai_trace.flags import FLAG_CODES
from sai_trace.practices import load_rulebook
from sai_trace.stacks import load_catalog, snapshot
from sai_trace.timing import BUCKETS
from tests.stack_claims import CLAIMS
from tests.traces import CLI

KEBAB = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MATURITIES = {"ga", "beta", "early-access", "preview", "deprecated", "unlabeled"}
SNAPSHOT_ENTRY = {"id", "name", "maturity", "owner", "doc", "doc_title"}
# Where a source may be (the plan's Global Constraints), written out here and not read from the loader, so that a
# loosened loader can't loosen the test: nvidia.com and its subdomains, these GitHub organizations, and
# huggingface.co/nvidia.
SOURCE_GITHUB = {"nvidia", "nvidia-nemo", "ai-dynamo", "nvidia-ai-blueprints", "rapidsai"}
# check's documentation sites (DOC_HOSTS and GITHUB_ORGS) plus github.com/NVIDIA-AI-Blueprints: where `doc` may be.
DOC_HOSTS = {"docs.nvidia.com", "developer.nvidia.com", "build.nvidia.com"}
DOC_GITHUB = {"nvidia", "nvidia-nemo", "ai-dynamo", "nvidia-ai-blueprints"}
# The research's entries the catalog leaves out, and why.
LEFT_OUT = {"nemo-evaluator": "its only source is nvidia.com's NeMo product page, which is no documentation site, and "
                              "its microservice form is among the sunset NeMo Microservices"}
# NVIDIA's own label, where the research read one on NVIDIA's pages. Every other entry is unlabeled: a 0.x or a calendar
# version, a released model or a place in NVIDIA AI Enterprise is not a label. An unlabeled entry shows no label in a
# report, so a pre-GA product NVIDIA does label has to carry it: Switchyard's README labels its core library libsy Beta
# (its client and runner Alpha, its server Demo), the research's one maturity line for NemoClaw covers its
# agent-optimization blueprint too (early preview), and the re-read of 2026-11-27 found NeMo Relay's own label: its
# README says "NeMo Relay is beta software", and so does the banner on the pages of its documentation site, whose
# latest version is the stable 0.11.2.
NVIDIA_LABELS = {
    "nim-llm": "ga", "nim-operator": "ga", "dynamo": "ga", "dynamo-kv-router": "ga",
    "dynamo-disaggregated-serving": "ga", "dynamo-kvbm": "ga", "dynamo-planner": "ga", "dynamo-triton": "ga",
    "nemotron-retriever-nims": "ga", "nemotron-safety-nims": "ga", "speech-nim": "ga", "vss-blueprint": "ga",
    "nemo-compass": "preview", "nemo-eval-author": "preview", "nemoclaw": "preview",
    "nemoclaw-agent-optimization": "preview", "nemo-switchyard": "beta", "nemo-relay": "beta",
    "nemotron-voicechat": "early-access",
}
# The entries that serve a model, and the Dynamo ones among them. A fit of theirs is for serving the customer runs: a
# hosted model API isn't theirs to change, so each leaves one out, and the Dynamo ones say so in every signal.
SERVING = ("nim-llm", "nim-operator", "dynamo", "dynamo-kv-router", "dynamo-disaggregated-serving", "dynamo-kvbm",
           "dynamo-planner", "tensorrt-llm", "dynamo-triton")
DYNAMO_FAMILY = ("dynamo", "dynamo-kv-router", "dynamo-disaggregated-serving", "dynamo-kvbm", "dynamo-planner")
HOSTED_LINE = "Hosted model APIs (the customer doesn't run the serving stack)."
SELF_HOSTED = re.compile(r"self-hosted|on premises|in-house", re.IGNORECASE)
# The pages the review asked for as `doc`: the README for the Dynamo parts (the glossary it replaces is a superseded
# version's), and Helix's own pages for the entries that sit in Helix.
DYNAMO_README = "https://github.com/ai-dynamo/dynamo"
MAIN_DOCS = {
    "dynamo": DYNAMO_README, "dynamo-kv-router": DYNAMO_README, "dynamo-disaggregated-serving": DYNAMO_README,
    "dynamo-kvbm": DYNAMO_README, "dynamo-planner": DYNAMO_README,
    "nemo-customizer": "https://docs.nvidia.com/nemo-helix/documentation/home",
    "nemotron-safety-nims": "https://docs.nvidia.com/nemo-helix/documentation/guardrail-models/tutorials/"
                            "deploy-nemo-guard-ni-ms",
}
# What a signal's backticks may name: the engine's flag codes, and the digest's fields (the per-call fields, the
# per-trace ones, a timing bucket, the aggregate's). A test holds the fields to a real digest.
CALL_FIELDS = {"ttft_s", "decode_tps", "prompt_tokens", "completion_tokens", "cached_tokens", "cache_ratio", "model"}
TRACE_FIELDS = {"latency_s", "session_id"}
AGGREGATE_FIELDS = {"model_calls"}
# Claims the research lists under "Verify on the page" or marks as unconfirmed. None may stand as a claim in a `what`, a
# `signal`, a `how` or a retirement's note; a `not_for` may name one only to say it isn't established.
UNVERIFIED = {
    "Dynamo 1.0 or its 'up to 7x'": r"\b7x\b",
    "a CVE in the Agent Toolkit": r"CVE-",
    "the 13 to 14% token-cost claim": r"13 to 14|\b1[34]\s?%",
    "Nemotron Safety Guard's 23 categories": r"\b23 (?:content )?categories",
    "Bolt E4B's specs": r"E4B",
    "VoiceChat's size": r"\b1[12]B\b",
    "the Agent Toolkit's end of life": r"end[- ]of[- ]life|\bEOL\b",
    "NeMo Helix v0.9.0": r"0\.9\.0|2026-11-09",
    "Switchyard as pre-alpha": r"pre-alpha",
    "Magpie's languages": r"Vietnamese|12 languages",
    "Dynamo 1.6.0's highlights": r"Planner Gym|runtime GPU budget",
    "Dynamo 1.6.1": r"1\.6\.1",
    "the Agent Knowledge Foundation": r"Agent Knowledge Foundation",
    "the Data Flywheel's deprecation date": r"April 2026",
    "NIM Operator release specifics": r"\b3\.1\.[23]\b",
    "Speech NIM and Retriever release specifics": r"26\.10\.0|26\.08\.[12]",
    "OpenShell's reference architecture": r"OpenShell Reference Architecture",
    "a maturity read from a 0.x version": r"\b0\.\d+\.\d+\b",
    "Switchyard's 74% benchmark": r"\b74\s?%",
    "a NIM for Nemotron 3.5 Rerank or Parse": r"3\.5 (?:Rerank|Parse)",
    "Relay's adaptive hints reaching Dynamo's router": r"adaptive hints",
}


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([*CLI, *args], capture_output=True, text=True, timeout=120, check=False)


def on_nvidia_sites(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    org = parts.path.split("/")[1].lower() if parts.path.count("/") >= 1 else ""
    return parts.scheme == "https" and (host == "nvidia.com" or host.endswith(".nvidia.com")
                                        or (host == "github.com" and org in SOURCE_GITHUB)
                                        or (host == "huggingface.co" and org == "nvidia"))


def on_doc_sites(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    org = parts.path.split("/")[1].lower() if parts.path.count("/") >= 1 else ""
    return parts.scheme == "https" and (host in DOC_HOSTS or (host == "github.com" and org in DOC_GITHUB))


def claims(catalog) -> list[tuple[str, str, str]]:
    """(entry id, field, text) for everything the catalog says about a product: what it is, what a trace shows and how
    it helps, and why a product is retired. A `not_for` is a caution and isn't one of them."""
    found = []
    for entry in catalog.entries:
        found.append((entry.id, "what", entry.what))
        for fit in entry.fits:
            found += [(entry.id, "signal", fit.signal), (entry.id, "how", fit.how)]
    found += [(retired.id, "note", retired.note) for retired in catalog.retired]
    return found


def all_text(catalog) -> list[str]:
    texts = [text for _, _, text in claims(catalog)]
    return texts + [line for entry in catalog.entries for line in entry.not_for]


def synthetic_stack(**changes) -> dict:
    """An entry that loads, for the loader's refusals: each test breaks one field of it."""
    stack = {"id": "synthetic-stack", "name": "A synthetic stack", "what": "Serves a synthetic model.",
             "maturity": "ga", "owner": "application", "doc": "https://docs.nvidia.com/synthetic/",
             "fits": [{"problem": "tool-calling", "signal": "Synthetic calls fail.", "how": "Serve it synthetically."}],
             "not_for": ["A synthetic hosted API."],
             "sources": [{"title": "A synthetic page", "url": "https://docs.nvidia.com/synthetic/",
                          "publisher": "NVIDIA", "date": "2026-11-02"}]}
    stack.update(changes)
    return stack


SOURCE = synthetic_stack()["sources"][0]
FIT = synthetic_stack()["fits"][0]
# The problems a synthetic catalog labels: the one its stack fits, and one it doesn't, which a fit may not name for want of a
# label of its own.
LABELS = {"tool-calling": "Tool-calling reliability", "retrieval": "Retrieval quality (embedding, reranking, extraction)"}


def write_catalog(tmp_path: Path, *stacks: dict, retired=(), **top) -> Path:
    path = tmp_path / "stacks.yaml"
    data = {"version": "2026-11-02", "reviewed": "2026-11-02", "problems": LABELS, "stacks": list(stacks),
            "retired": list(retired), **top}
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")   # the order given is the file's
    return path


def names(where: str) -> str:
    """A refusal that names `where` and no longer field path: the entry, the field, and the index if it has one."""
    return rf"{re.escape(where)}(?![\w.\[])"


def listed(stdout: str) -> dict[str, tuple[str, str, str, list[str]]]:
    """The rows `stacks` prints, id → (status, who or replacement, name, the indented lines under the row)."""
    rows: dict[str, tuple[str, str, str, list[str]]] = {}
    for line in stdout.splitlines():
        if " | " in line and not line.startswith(" "):
            row_id, status, who, name = line.split(" | ", 3)
            rows[row_id] = (status, who, name, [])
        elif line.startswith("    ") and rows:
            rows[next(reversed(rows))][3].append(line)
    return rows


def mentions(words: list[str], *texts: str) -> bool:
    haystack = " ".join(texts).lower()
    return all(word.lower() in haystack for word in words)


def fit_texts(fit, problems) -> tuple[str, ...]:
    return fit.problem, problems[fit.problem], fit.signal, fit.how


def fits_words(entry, words: list[str], problems) -> bool:
    """`stacks --problem`'s rule: an entry is listed when every word is somewhere in it, in its id, name or what or in
    any of its fits (the problem's id and label, the signal, the how), the words not having to share one fit. The labels
    are the catalog's `problems`."""
    return mentions(words, entry.id, entry.name, entry.what,
                    *(text for fit in entry.fits for text in fit_texts(fit, problems)))


def in_one_fit(entry, words: list[str], problems) -> bool:
    """The first version's rule, kept to show what the cross-fit rule adds: every word in one fit, or in the entry's own
    id, name or what."""
    return mentions(words, entry.id, entry.name, entry.what) or any(
        mentions(words, *fit_texts(fit, problems)) for fit in entry.fits)


# ---- The shipped catalog ------------------------------------------------------------------------------------------


def test_the_catalog_loads(catalog):
    assert catalog.version == "2026-11-27" and catalog.reviewed == "2026-11-28"
    assert catalog.entries and catalog.retired
    assert isinstance(catalog.entries, tuple) and isinstance(catalog.retired, tuple)
    for entry in catalog.entries:
        assert entry.maturity in MATURITIES and entry.owner in ("application", "data-model"), entry.id
        assert all(isinstance(value, str) and value.strip() for value in (entry.name, entry.what)), entry.id
        assert isinstance(entry.fits, tuple) and isinstance(entry.not_for, tuple), entry.id
        assert isinstance(entry.sources, tuple), entry.id
    assert {entry.owner for entry in catalog.entries} == {"application", "data-model"}


def test_ids_are_unique_and_kebab_case(catalog):
    ids = [entry.id for entry in catalog.entries] + [retired.id for retired in catalog.retired]
    assert len(ids) == len(set(ids)), "a product is either an entry or retired, once"
    for item_id in ids:
        assert KEBAB.fullmatch(item_id), item_id


def test_sources_and_doc_are_on_nvidias_sites(catalog):
    for entry in catalog.entries:
        assert entry.sources, entry.id
        for source in entry.sources:
            where = f"{entry.id} {source.url}"
            assert source.url.startswith("https://") and not re.search(r"\s", source.url), where
            assert on_nvidia_sites(source.url), where
            assert source.publisher == "NVIDIA", where              # NVIDIA's own pages, never a third party's
            assert source.title.strip(), where
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", source.date), where
            dt.date.fromisoformat(source.date)
        assert on_doc_sites(entry.doc), f"{entry.id} doc: {entry.doc}"
        assert entry.doc in {source.url for source in entry.sources}, f"{entry.id} doc isn't one of its sources"


def test_component_of_names_an_entry(catalog):
    ids = {entry.id for entry in catalog.entries}
    parents = {entry.id: entry.component_of for entry in catalog.entries if entry.component_of}
    assert parents
    for entry_id, parent in parents.items():
        assert parent in ids and parent != entry_id, entry_id
        assert parent not in parents, f"{entry_id}: a component of a component"
    assert parents == {"dynamo-kv-router": "dynamo", "dynamo-disaggregated-serving": "dynamo",
                       "dynamo-kvbm": "dynamo", "dynamo-planner": "dynamo", "nemoclaw-agent-optimization": "nemoclaw",
                       "nemo-customizer": "nemo-helix"}


def test_every_entry_has_a_fit_and_a_source(catalog):
    for entry in catalog.entries:
        assert entry.fits and entry.sources, entry.id
        for fit in entry.fits:
            assert fit.signal.strip() and fit.how.strip(), entry.id


def test_every_fits_problem_has_a_label(catalog):
    """The labels are the catalog's own (`problems`, in stacks.yaml): `stacks` prints one beside each fit's problem,
    and a search reads it. A fit can't name a problem that has none, and a label that no fit names is a problem
    nobody answers."""
    assert catalog.problems and list(catalog.problems) == list(dict.fromkeys(catalog.problems))
    for problem, label in catalog.problems.items():
        assert KEBAB.fullmatch(problem) and isinstance(label, str) and label.strip(), problem
    for entry in catalog.entries:
        for fit in entry.fits:
            assert fit.problem in catalog.problems, f"{entry.id}: {fit.problem} has no label"
    assert {fit.problem for entry in catalog.entries for fit in entry.fits} == set(catalog.problems), "an unused problem"
    # The file says it, as the loader read it: the same ids, in the same order.
    assert list(yaml.safe_load(engine_stacks.STACKS_YAML.read_text(encoding="utf-8"))["problems"]) == list(catalog.problems)


def test_every_entry_says_what_it_does_not_fit(catalog):
    for entry in catalog.entries:
        assert entry.not_for and all(line.strip() for line in entry.not_for), entry.id


def test_retired_names_replacements_that_exist(catalog):
    ids = {entry.id for entry in catalog.entries}
    by_id = {retired.id: retired for retired in catalog.retired}
    assert not set(by_id) & ids
    for retired in catalog.retired:
        assert set(retired.replaced_by) <= ids, retired.id
        assert retired.name.strip() and retired.note.strip(), retired.id
    # The design's settled list: the four products it names, with their replacements, and NeMo Microservices, which the
    # research says never to recommend for new work. The Data Flywheel has none: NVIDIA names no successor (the research
    # lists it under "Verify on the page"), and the agent-optimization blueprint iterates on a harness where the
    # Data Flywheel promoted models, which is data and model work.
    assert {retired_id: set(retired.replaced_by) for retired_id, retired in by_id.items()} == {
        "nemo-agent-toolkit": {"nemo-relay", "nemo-helix"}, "triton-inference-server": {"dynamo-triton"},
        "riva-nims": {"speech-nim"}, "data-flywheel-blueprint": set(), "nemo-microservices": {"nemo-helix"}}
    flywheel = by_id["data-flywheel-blueprint"]
    assert flywheel.replaced_by == () and "names no replacement" in flywheel.note
    assert "handoff to the account's model owners" in flywheel.note
    assert "nemoclaw-agent-optimization" not in flywheel.note, "the note must not offer our inference as a replacement"


def test_reviewed_is_not_older_than_version(catalog):
    assert dt.date.fromisoformat(catalog.reviewed) >= dt.date.fromisoformat(catalog.version)


def test_the_research_entry_without_a_documentation_source_stays_out(catalog):
    ids = {entry.id for entry in catalog.entries}
    assert not ids & set(LEFT_OUT), "; ".join(f"{entry_id}: {why}" for entry_id, why in LEFT_OUT.items())


def test_maturity_is_nvidias_own_label_or_unlabeled(catalog):
    assert set(NVIDIA_LABELS) <= {entry.id for entry in catalog.entries}
    for entry in catalog.entries:
        assert entry.maturity == NVIDIA_LABELS.get(entry.id, "unlabeled"), entry.id
    assert {entry.id for entry in catalog.entries if entry.maturity == "beta"} == {"nemo-switchyard", "nemo-relay"}
    assert "deprecated" not in {entry.maturity for entry in catalog.entries}, "a deprecated product is retired"


def test_a_component_takes_its_parents_maturity(catalog):
    by_id = {entry.id: entry for entry in catalog.entries}
    components = [entry for entry in catalog.entries if entry.component_of]
    assert components
    for entry in components:
        assert entry.maturity == by_id[entry.component_of].maturity, (
            f"{entry.id} is part of {entry.component_of}: NVIDIA's label for the product covers its parts, unless a "
            "part has a label of its own")


def test_a_data_model_entry_is_a_handoff(catalog):
    owned = [entry for entry in catalog.entries if entry.owner == "data-model"]
    assert {entry.id for entry in owned} == {"nemo-customizer", "nemo-curator", "data-designer", "nemo-speech-toolkit"}
    for entry in owned:
        assert all(fit.how.startswith("Hand off") for fit in entry.fits), entry.id


def test_the_dynamo_parts_are_for_self_hosted_serving(catalog):
    by_id = {entry.id: entry for entry in catalog.entries}
    for entry_id in DYNAMO_FAMILY:
        assert HOSTED_LINE in by_id[entry_id].not_for, entry_id
    for entry_id in DYNAMO_FAMILY[1:]:
        for fit in by_id[entry_id].fits:
            assert "self-hosted serving" in fit.signal, f"{entry_id}: {fit.signal}"


def test_every_serving_entry_leaves_hosted_apis_out(catalog):
    by_id = {entry.id: entry for entry in catalog.entries}
    assert set(SERVING) <= set(by_id)
    for entry_id in SERVING:
        entry = by_id[entry_id]
        assert any(line.startswith("Hosted") for line in entry.not_for), f"{entry_id} leaves out no hosted API"
        for fit in entry.fits:
            assert SELF_HOSTED.search(fit.signal), f"{entry_id}: a signal that fits a hosted API too: {fit.signal}"


def test_the_docs_the_review_asked_for(catalog):
    by_id = {entry.id: entry for entry in catalog.entries}
    assert {entry_id: by_id[entry_id].doc for entry_id in MAIN_DOCS} == MAIN_DOCS
    for entry_id, url in MAIN_DOCS.items():
        assert url in {source.url for source in by_id[entry_id].sources}, f"{entry_id}: its doc is no source of it"


def test_claims_the_research_could_not_verify_stay_out(catalog):
    stated = claims(catalog)
    for what, pattern in UNVERIFIED.items():
        found = [f"{entry_id} {field}" for entry_id, field, text in stated if re.search(pattern, text, re.IGNORECASE)]
        assert not found, f"{what} is stated in {', '.join(found)}"


def test_nemotron_parse_names_its_formats_as_convertible_to_not_emitted(catalog):
    """The research: Parse 2.0 emits text, element classes and bounding boxes, convertible to markdown, HTML, LaTeX, JSON
    or CSV. The catalog says that and no more: the formats are what its output converts to, not what the model emits. A
    run repeats the catalog's words in a customer's `how`, so an overstatement here reaches a customer."""
    entry = next(entry for entry in catalog.entries if entry.id == "nemotron-parse")
    stated = [entry.what, *(fit.how for fit in entry.fits)]
    assert len(stated) == 2
    for text in stated:
        assert "convertible to markdown, HTML, LaTeX, JSON or CSV" in text, text
        assert not re.search(r"\b(?:emits?|into|in)\s+markdown", text, re.IGNORECASE), text


def test_a_page_cited_twice_is_cited_the_same(catalog):
    cited: dict[str, tuple[str, str, str]] = {}
    for entry in catalog.entries:
        for source in entry.sources:
            assert cited.setdefault(source.url, (source.title, source.publisher, source.date)) == (
                source.title, source.publisher, source.date), f"{entry.id}: {source.url}"


# What a customer reads as a link: the title of an entry's documentation page, in the report. A repo path, a site's own
# name after a bar or a dash, a "(README)" and a long page description read poorly there.
LINK_TEXT_MAX = 60
CLUMSY = (
    (re.compile(r"[\w.-]+/[\w.-]+"), "a repository path"),
    (re.compile(r".*\|.*"), "a site's own suffix after a bar"),
    (re.compile(r".*\((?:README|documentation home)\)"), "a (README) or (documentation home) marker"),
    (re.compile(r".* — .*"), "a page title with its site's name after a dash"),
    (re.compile(r"Release Notes\b.*"), "release notes first"),
)


def clumsy_links(catalog) -> list[tuple[str, str, str]]:
    """(entry id, title, why) for each documentation link that reads poorly as link text."""
    found = []
    for item in snapshot(catalog)["entries"]:
        title = item["doc_title"]
        found += [(item["id"], title, why) for pattern, why in CLUMSY if pattern.fullmatch(title)]
        if len(title) > LINK_TEXT_MAX:
            found.append((item["id"], title, f"over {LINK_TEXT_MAX} characters"))
    return found


def test_a_documentation_link_reads_as_link_text(catalog):
    assert clumsy_links(catalog) == []


def test_a_release_notes_page_is_the_doc_only_where_the_entry_has_no_main_page(catalog):
    """Where an entry's own sources hold a page that is its documentation, the release notes aren't the page the report
    links: a release-notes doc stays only for an entry whose other sources are a feature page, a product list or a model
    page. The two there are named, so a new one has to be looked at."""
    notes = {entry.id for entry in catalog.entries if re.search(r"release-notes|/releases", entry.doc)}
    assert notes == {"nim-operator", "nemotron-retriever-nims"}


def test_a_signal_names_real_flags_and_digest_fields(catalog, busy_trace, tmp_path):
    named = {token for entry in catalog.entries for fit in entry.fits for token in re.findall(r"`([^`]+)`", fit.signal)}
    assert named
    allowed = set(FLAG_CODES) | CALL_FIELDS | TRACE_FIELDS | AGGREGATE_FIELDS | set(BUCKETS)
    assert named <= allowed, f"not a flag or a digest field: {sorted(named - allowed)}"
    # The fields are the digest's own: a real digest has each one.
    source = tmp_path / "busy.json"
    source.write_text(json.dumps(busy_trace))
    digest = build([source], tokenizer="chars")
    trace = digest["traces"][0]
    assert CALL_FIELDS <= set(trace["llm_calls"][0]) and TRACE_FIELDS <= set(trace)
    assert AGGREGATE_FIELDS <= set(digest["aggregate"]) and set(BUCKETS) <= set(trace["timing"])


def test_rulebook_ids_named_in_the_catalog_exist(catalog):
    ids = {rule.id for rule in load_rulebook().rules}
    named = {rule_id for text in all_text(catalog) for rule_id in re.findall(r"\b[A-Z]{2}-\d{2}\b", text)}
    assert named and named <= ids, f"not in the rulebook: {sorted(named - ids)}"


def test_snapshot_is_json_ready_and_holds_each_entrys_doc_title(catalog):
    shot = snapshot(catalog)
    assert json.loads(json.dumps(shot)) == shot
    assert set(shot) == {"version", "reviewed", "entries", "retired"}
    assert (shot["version"], shot["reviewed"]) == (catalog.version, catalog.reviewed)
    assert [entry["id"] for entry in shot["entries"]] == [entry.id for entry in catalog.entries]
    for entry, kept in zip(catalog.entries, shot["entries"], strict=True):
        assert set(kept) == SNAPSHOT_ENTRY, entry.id
        assert (kept["name"], kept["maturity"], kept["owner"], kept["doc"]) == (
            entry.name, entry.maturity, entry.owner, entry.doc)
        assert kept["doc_title"] == next(source.title for source in entry.sources if source.url == entry.doc)
    assert shot["retired"] == [{"id": retired.id, "name": retired.name, "replaced_by": list(retired.replaced_by)}
                               for retired in catalog.retired]


# ---- The agent-optimization stack, re-read on 2026-11-27 -----------------------------------------------------------
# NeMo Relay, Compass, Eval Author, Fabric, Switchyard and the NemoClaw agent-optimization blueprint were re-read on
# NVIDIA's public repositories and pages on 2026-11-27 (catalog version "2026-11-27"), and a review's fixes read four
# more Relay pages on 2026-11-28 (reviewed "2026-11-28"). Their words, and each source with the day it was read (or the
# day of its release), are held whole in tests/stack_claims.py, so that a later edit can't change a claim, or bring an old
# one back, without a test saying so. The tests here hold the rules that every text of these entries keeps.

# How a source's date was read, said in the comment on its date line (the catalog's header defines each).
READ_KINDS = ("read whole", "search extract", "release record")
# Claims the re-read found stale: the line each replaced, by entry. None may come back in a `not_for`.
STALE_NOT_FOR = {
    "nemo-relay": ("were 0.x when last checked", "which ones it supports wasn't established", "that wasn't verified"),
    "nemo-compass": ("reads Langfuse exports", "only pull requests were seen"),
    "nemoclaw-agent-optimization": ("page doesn't list", "which harnesses it supports wasn't established"),
}
# The fits the refresh added, by entry and place in its fits: each is held to the header's rule for a signal.
NEW_FITS = (("nemo-relay", 1), ("nemo-relay", 4), ("nemo-compass", 1), ("nemo-fabric", 1), ("nemo-fabric", 2),
            ("nemoclaw-agent-optimization", 1), ("nemoclaw-agent-optimization", 2))
SOURCE_DATE_LINE = re.compile(r'^\s+date: "\d{4}-\d{2}-\d{2}"(.*)$')


def refreshed(catalog, entry_id: str):
    return next(entry for entry in catalog.entries if entry.id == entry_id)


def said(entry, *fields: str) -> str:
    """The named fields of an entry joined into one text: its `what`, every fit's `signal` and `how`, or its `not_for`
    lines."""
    parts = {"what": [entry.what], "signal": [fit.signal for fit in entry.fits], "how": [fit.how for fit in entry.fits],
             "not_for": list(entry.not_for)}
    return " ".join(text for field in fields for text in parts[field])


def date_comments() -> dict[str, list[str]]:
    """The comment on each source's date line, by the source's URL, as stacks.yaml says it (one per entry that cites it)."""
    found: dict[str, list[str]] = {}
    url = None
    for line in engine_stacks.STACKS_YAML.read_text(encoding="utf-8").splitlines():
        if match := re.match(r"^\s+url: (\S+)\s*$", line):
            url = match.group(1)
        elif (date := SOURCE_DATE_LINE.match(line)) and url:
            found.setdefault(url, []).append(date.group(1))
            url = None
    return found


def same(got: str, pinned: str, where: str) -> None:
    assert got == pinned, f"{where} isn't what tests/stack_claims.py holds:\n  catalog: {got}\n  pinned:  {pinned}"


@pytest.mark.parametrize("entry_id", sorted(CLAIMS))
def test_a_refreshed_entry_says_word_for_word_what_its_sources_say(catalog, entry_id):
    """Every `what`, `signal`, `how` and `not_for` line of the six entries, whole: a keyword test let an "even with" turn
    into "unless", a "doesn't choose" into "chooses", Nemotron 3.5 Super VL into Ultra, a private task into a published
    one and a held-out set into a development one."""
    entry, pinned = refreshed(catalog, entry_id), CLAIMS[entry_id]
    snapshot_entry = next(item for item in snapshot(catalog)["entries"] if item["id"] == entry_id)
    assert (entry.name, entry.maturity, entry.doc, snapshot_entry["doc_title"]) == (
        pinned["name"], pinned["maturity"], pinned["doc"], pinned["doc_title"]), entry_id
    same(entry.what, pinned["what"], f"{entry_id} what")
    assert [fit.problem for fit in entry.fits] == [problem for problem, _, _ in pinned["fits"]], f"{entry_id} fits"
    for fit, (problem, signal, how) in zip(entry.fits, pinned["fits"], strict=True):
        same(fit.signal, signal, f"{entry_id} {problem} signal")
        same(fit.how, how, f"{entry_id} {problem} how")
    assert len(entry.not_for) == len(pinned["not_for"]), f"{entry_id}: {len(entry.not_for)} not_for lines"
    for index, (line, wanted) in enumerate(zip(entry.not_for, pinned["not_for"], strict=True)):
        same(line, wanted, f"{entry_id} not_for[{index}]")


def test_a_refreshed_entry_cites_what_it_read_and_dates_each_source_as_it_was_read(catalog):
    """Each source of the six entries, whole and in order, with the day it was read (2026-11-27, or 2026-11-28 for the
    four Relay pages a review's fixes read) or, for a release, its own day, and the comment on its date line says how.
    NeMo Relay's "formerly NeMo Flow" stands on its migrate-from-Flow skill: the release-highlights page that said so no
    longer resolves."""
    comments = date_comments()
    for entry_id, pinned in CLAIMS.items():
        got = [(source.title, source.url, source.date) for source in refreshed(catalog, entry_id).sources]
        assert got == [(title, url, day) for title, url, day, _ in pinned["sources"]], f"{entry_id}: its sources"
        for _, url, _, kind in pinned["sources"]:
            assert any(kind in comment for comment in comments[url]), f"{url}: its date line says {comments[url]}"


def test_no_source_is_dated_after_the_day_the_catalog_was_reviewed(catalog):
    late = [(entry.id, source.url) for entry in catalog.entries for source in entry.sources
            if source.date > catalog.reviewed]
    assert late == []


def test_every_source_says_how_its_date_was_read(catalog):
    """The header's rule: a comment on each source's date line says which kind of read it was. The kinds are `read whole`
    (a whole page or file), `search extract` (what a search showed) and `release record` (a release's own date, its
    pre-release flag and its notes, from the releases API, not its page)."""
    dates = [(number, SOURCE_DATE_LINE.match(line)) for number, line in
             enumerate(engine_stacks.STACKS_YAML.read_text(encoding="utf-8").splitlines(), 1)]
    dates = [(number, found.group(1)) for number, found in dates if found]
    assert len(dates) == sum(len(entry.sources) for entry in catalog.entries), "one date line for each source"
    for number, rest in dates:
        assert any(kind in rest for kind in READ_KINDS), f"line {number}: {rest.strip() or 'no comment'}"


def test_every_how_is_short_enough_for_a_recommendation_to_carry(catalog):
    """A run repeats the catalog's words in a recommendation's `how`, which `check` holds to 300 characters."""
    assert MAX_HOW == 300
    long = [(entry.id, len(fit.how)) for entry in catalog.entries for fit in entry.fits if len(fit.how) > MAX_HOW]
    assert long == []


def test_a_new_signal_names_a_flag_or_says_it_is_not_visible_in_a_trace(catalog):
    """The header's rule: a signal is our heuristic over the digest, so it names a flag or a digest field in backticks;
    a need that shows only in the engagement, and not in a trace, says so."""
    for entry_id, place in NEW_FITS:
        fit = refreshed(catalog, entry_id).fits[place]
        assert re.search(r"`[^`]+`", fit.signal) or fit.signal.startswith("Not visible in a trace"), (
            f"{entry_id} fit {place} ({fit.problem}): {fit.signal}")


def test_the_stale_agent_optimization_claims_are_gone(catalog):
    for entry_id, phrases in STALE_NOT_FOR.items():
        text = " ".join(refreshed(catalog, entry_id).not_for)
        for phrase in phrases:
            assert phrase not in text, f"{entry_id} not_for still says: {phrase}"


def test_a_version_is_in_a_caution_or_a_source_and_never_in_what_a_product_is_or_does(catalog):
    """Relay's 0.11.2 and 1.0.0-rc.1, Compass's v0.2.2 and Fabric's v0.7.0 are in `not_for` lines and in source titles: a
    run repeats a `what`, a `signal` or a `how` to a customer, and a version there would age on its own."""
    for entry_id in CLAIMS:
        assert not re.search(r"\b\d+\.\d+\.\d+\b", said(refreshed(catalog, entry_id), "what", "signal", "how")), entry_id


def test_nemo_compass_claims_no_arize_ax_because_only_main_has_it(catalog):
    """Release v0.2.2 (2026-11-20) has no Arize AX loader: that landed on main on 2026-11-25, so Arize AX is a caution and
    never a claim. The Cost Efficiency signal is in v0.2.2 (its release notes list it; its guide is on main), and v0.2.2's
    README lists Anomaly Detection, which main dropped: so the `what` names signals "such as", never the whole set."""
    compass = refreshed(catalog, "nemo-compass")
    assert "Arize" not in said(compass, "what", "signal", "how")
    assert "Anomal" not in said(compass, "what", "signal", "how", "not_for")


def test_nemo_switchyard_claims_no_speed_for_its_relay_plugin(catalog):
    """No speed, latency or saving figure came with the plugin page: none is stated."""
    stated = said(refreshed(catalog, "nemo-switchyard"), "what", "signal", "how")
    assert not re.search(r"faster|speed|latency|\d\s?x\b|\d\s?%|\bms\b", stated, re.IGNORECASE), stated


def test_cli_stacks_finds_the_agent_optimization_entries_by_what_they_fit(catalog):
    """`stacks --problem routing`, `cache` and `observability` are the lookups the checklist suggests: each lists the entries
    the refresh updated for that problem, and prints what changed."""
    found = {words: listed(run("stacks", "--problem", words).stdout) for words in ("routing", "cache", "observability")}
    assert {"nemo-switchyard", "nemoclaw-agent-optimization"} <= set(found["routing"])
    assert "NeMo Relay plugin" in " ".join(found["routing"]["nemo-switchyard"][3])
    assert {"nemo-relay", "nemo-compass", "dynamo-kv-router", "dynamo-kvbm"} <= set(found["cache"])
    assert "Cost Efficiency" in " ".join(found["cache"]["nemo-compass"][3])
    assert {"nemo-relay", "nemo-compass", "nemo-eval-author", "nemo-fabric", "nemoclaw-agent-optimization"} <= set(
        found["observability"])
    assert "add_nemo_relay_integration" in " ".join(found["observability"]["nemo-relay"][3])
    # The command prints each refreshed entry with the label NVIDIA gave it.
    for entry_id, rows in (("nemo-switchyard", found["routing"]), ("nemo-relay", found["observability"]),
                           ("nemo-compass", found["observability"])):
        assert rows[entry_id][0] == refreshed(catalog, entry_id).maturity


# ---- The loader ---------------------------------------------------------------------------------------------------


def test_a_bad_entry_is_refused_by_name(tmp_path):
    assert load_catalog(write_catalog(tmp_path, synthetic_stack())).entries[0].id == "synthetic-stack"
    bad = synthetic_stack(sources=[{**SOURCE, "url": "https://example.com/page"}], doc="https://example.com/page")
    with pytest.raises(ValueError) as refused:
        load_catalog(write_catalog(tmp_path, synthetic_stack(id="a-good-stack"), bad))
    message = str(refused.value)
    assert "synthetic-stack" in message and "sources[0].url" in message and "https://example.com/page" in message
    assert "a-good-stack" not in message


@pytest.mark.parametrize(("changes", "where"), [
    ({"id": "Bad_Id"}, "Bad_Id id"),
    ({"name": " "}, "synthetic-stack name"),
    ({"what": {"Serves": "a synthetic model"}}, "synthetic-stack what"),
    ({"maturity": "stable"}, "synthetic-stack maturity"),
    ({"owner": "someone"}, "synthetic-stack owner"),
    ({"colour": "red"}, "synthetic-stack colour"),
    ({"component_of": "missing-stack"}, "synthetic-stack component_of"),
    ({"component_of": "synthetic-stack"}, "synthetic-stack component_of"),
    ({"doc": "https://docs.nvidia.com/another-page/"}, "synthetic-stack doc"),
    ({"doc": "https://www.nvidia.com/en-us/ai/dynamo/",
      "sources": [{**SOURCE, "url": "https://www.nvidia.com/en-us/ai/dynamo/"}]}, "synthetic-stack doc"),
    ({"sources": []}, "synthetic-stack sources"),
    ({"sources": [{**SOURCE, "url": "http://docs.nvidia.com/synthetic/"}], "doc": "http://docs.nvidia.com/synthetic/"},
     "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://example.com/synthetic/"}]}, "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://docs.nvidia.com.example.com/synthetic/"}]},
     "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://github.com/someone-else/repo"}]}, "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://github.com/NVIDIA/../other-org/repo"}]}, "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://huggingface.co/someone-else/model"}]}, "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "url": "https://user@docs.nvidia.com/synthetic/"}]}, "synthetic-stack sources[0].url"),
    ({"sources": [{**SOURCE, "date": dt.date(2026, 11, 2)}]}, "synthetic-stack sources[0].date"),
    ({"sources": [{**SOURCE, "date": "2026-13-45"}]}, "synthetic-stack sources[0].date"),
    ({"sources": [{**SOURCE, "publisher": ""}]}, "synthetic-stack sources[0].publisher"),
    ({"sources": [{**SOURCE, "page": 3}]}, "synthetic-stack sources[0].page"),
    ({"sources": [{key: value for key, value in SOURCE.items() if key != "title"}]},
     "synthetic-stack sources[0].title"),
    ({"fits": []}, "synthetic-stack fits"),
    ({"fits": [{**FIT, "problem": "making-tea"}]}, "synthetic-stack fits[0].problem"),
    ({"fits": [{key: value for key, value in FIT.items() if key != "how"}]}, "synthetic-stack fits[0].how"),
    ({"fits": [{**FIT, "signal": " "}]}, "synthetic-stack fits[0].signal"),
    ({"fits": [{**FIT, "extra": 1}]}, "synthetic-stack fits[0].extra"),
    ({"not_for": []}, "synthetic-stack not_for"),
    ({"not_for": ["fine", {"Inside the RAG Blueprint": "guardrails run on Docker only"}]},
     "synthetic-stack not_for[1]"),
    ({"stacklab": ["atlas:nim-for-llms"]}, "synthetic-stack stacklab"),       # an unknown field: the refs are gone
])
def test_load_names_the_entry_and_field_it_refuses(tmp_path, changes, where):
    with pytest.raises(ValueError, match=names(where)):
        load_catalog(write_catalog(tmp_path, synthetic_stack(**changes)))


def test_load_refuses_a_duplicate_id_and_a_retired_id_an_entry_has(tmp_path):
    with pytest.raises(ValueError, match=r"synthetic-stack id"):
        load_catalog(write_catalog(tmp_path, synthetic_stack(), synthetic_stack()))
    old = {"id": "synthetic-stack", "name": "Old", "replaced_by": ["synthetic-stack"], "note": "Renamed."}
    with pytest.raises(ValueError, match=r"synthetic-stack id"):
        load_catalog(write_catalog(tmp_path, synthetic_stack(), retired=[old]))


@pytest.mark.parametrize(("retired", "where"), [
    ({"replaced_by": ["missing-stack"]}, "old-stack replaced_by"),
    ({"replaced_by": None}, "old-stack replaced_by"),                     # left blank: say [] where NVIDIA names none
    ({"replaced_by": "synthetic-stack"}, "old-stack replaced_by"),
    ({"replaced_by": ["synthetic-stack", "synthetic-stack"]}, "old-stack replaced_by"),
    ({"id": "Old_Stack"}, "Old_Stack id"),
    ({"note": " "}, "old-stack note"),
    ({"status": "retired"}, "old-stack status"),
])
def test_load_names_the_retired_product_it_refuses(tmp_path, retired, where):
    old = {"id": "old-stack", "name": "An old stack", "replaced_by": ["synthetic-stack"], "note": "Renamed.", **retired}
    with pytest.raises(ValueError, match=names(where)):
        load_catalog(write_catalog(tmp_path, synthetic_stack(), retired=[old]))


def test_a_retired_product_may_name_no_replacement(tmp_path):
    """Where NVIDIA names none, `replaced_by: []` says so; the key can't be left out or blank."""
    old = {"id": "old-stack", "name": "An old stack", "replaced_by": [], "note": "NVIDIA names no replacement."}
    catalog = load_catalog(write_catalog(tmp_path, synthetic_stack(), retired=[old]))
    assert catalog.retired[0].replaced_by == ()
    assert snapshot(catalog)["retired"] == [{"id": "old-stack", "name": "An old stack", "replaced_by": []}]
    del old["replaced_by"]
    with pytest.raises(ValueError, match=names("old-stack replaced_by")):
        load_catalog(write_catalog(tmp_path, synthetic_stack(), retired=[old]))


@pytest.mark.parametrize(("top", "where"), [
    ({"version": dt.date(2026, 11, 2)}, "version"),
    ({"version": "yesterday"}, "version"),
    ({"reviewed": "2026-11-01"}, "reviewed"),
    ({"reviewed": dt.date(2026, 11, 2)}, "reviewed"),
    ({"colour": "red"}, "colour: unknown field"),
    ({"stacks": []}, "stacks"),
    ({"retired": "none"}, "retired"),
])
def test_load_refuses_a_catalog_whose_top_is_wrong(tmp_path, top, where):
    path = write_catalog(tmp_path, synthetic_stack())
    data = yaml.safe_load(path.read_text())
    data.update(top)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"stacks\.yaml: {names(where)}"):
        load_catalog(path)


def test_load_refuses_a_file_that_is_not_a_catalog(tmp_path):
    path = tmp_path / "stacks.yaml"
    for text, where in (("- just\n- a list\n", "expected a mapping"), ("version: [unclosed\n", "not valid YAML")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=rf"stacks\.yaml: {where}"):
            load_catalog(path)


@pytest.mark.parametrize(("problems", "where"), [
    (None, "problems"),                                                         # left blank
    ("tool-calling", "problems"),                                               # not a mapping
    (["tool-calling"], "problems"),
    ({}, "problems"),                                                           # no problem to name
    ({"Tool_Calling": "Tool-calling reliability"}, "problems"),                 # an id that isn't kebab-case
    ({"tool-calling": " "}, "problems tool-calling"),
    ({"tool-calling": None}, "problems tool-calling"),
    ({"tool-calling": {"Tool-calling": "reliability"}}, "problems tool-calling"),   # YAML reads "a: b" as a mapping
])
def test_load_names_the_problems_it_refuses(tmp_path, problems, where):
    with pytest.raises(ValueError, match=rf"stacks\.yaml: {names(where)}"):
        load_catalog(write_catalog(tmp_path, synthetic_stack(), problems=problems))


def test_load_refuses_a_catalog_with_no_problems(tmp_path):
    path = write_catalog(tmp_path, synthetic_stack())
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    del data["problems"]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"stacks\.yaml: {names('problems')}"):
        load_catalog(path)


def test_a_fit_may_only_name_a_problem_the_catalog_labels(tmp_path):
    fit = {**FIT, "problem": "speech"}           # a problem of the shipped catalog, which this one doesn't label
    with pytest.raises(ValueError, match=names("synthetic-stack fits[0].problem")) as refused:
        load_catalog(write_catalog(tmp_path, synthetic_stack(fits=[fit])))
    assert "one of: tool-calling, retrieval" in str(refused.value)               # the catalog's own, in its own order
    labeled = load_catalog(write_catalog(tmp_path, synthetic_stack(fits=[fit]), problems={**LABELS, "speech": "Speech"}))
    assert labeled.entries[0].fits[0].problem == "speech"
    assert dict(labeled.problems) == {**LABELS, "speech": "Speech"} and list(labeled.problems) == ["tool-calling", "retrieval", "speech"]


def test_the_problems_are_the_catalogs_to_read_and_nobody_else_to_change(tmp_path):
    catalog = load_catalog(write_catalog(tmp_path, synthetic_stack()))
    assert dict(catalog.problems) == LABELS and list(catalog.problems) == list(LABELS)
    with pytest.raises(TypeError):
        catalog.problems["tool-calling"] = "another label"           # a catalog is read-only, as its entries are


# ---- The digest and the command line ------------------------------------------------------------------------------


def test_the_digest_keeps_the_snapshot(tmp_path, flagged_trace):
    source = tmp_path / "flagged.json"
    source.write_text(json.dumps(flagged_trace))
    digest = build([source], tokenizer="chars")
    shot = snapshot(load_catalog())
    assert digest["stacks"] == shot
    write(digest, tmp_path / "out")
    assert json.loads((tmp_path / "out" / "digest.json").read_text())["stacks"] == shot
    # The engine's digest command keeps it too, beside the rulebook's snapshot.
    done = run("digest", str(source), "--out", str(tmp_path / "review"), "--tokenizer", "chars")
    assert done.returncode == 0, done.stderr
    kept = json.loads((tmp_path / "review" / "digest.json").read_text())
    assert kept["stacks"] == shot and kept["practices"]["version"] == load_rulebook().version


def test_cli_stacks_filters_by_problem(catalog):
    words = ["prefix", "cache"]
    done = run("stacks", "--problem", *words)
    assert done.returncode == 0, done.stderr
    rows = listed(done.stdout)
    expected = {entry.id for entry in catalog.entries if fits_words(entry, words, catalog.problems)}
    assert expected >= {"dynamo-kv-router", "dynamo-kvbm", "nemo-relay"}
    assert set(rows) == expected and not {"speech-nim", "nemotron-voicechat"} & set(rows)
    # One argument holding the words reads the same as the words one by one.
    assert run("stacks", "--problem", "prefix cache").stdout == done.stdout
    # Each entry comes with its fits, what it doesn't fit and its sources.
    by_id = {entry.id: entry for entry in catalog.entries}
    for entry_id, (maturity, owner, name, lines) in rows.items():
        entry, body = by_id[entry_id], "\n".join(lines)
        assert (maturity, owner, name) == (entry.maturity, entry.owner, entry.name), entry_id
        for text in (entry.what, entry.doc, *entry.not_for):
            assert text in body, f"{entry_id}: {text}"
        for fit in entry.fits:
            assert fit.signal in body and fit.how in body and catalog.problems[fit.problem] in body, entry_id
        for source in entry.sources:
            assert f"    source: {source.publisher}, {source.title}, {source.url}" in lines, entry_id
        if entry.component_of:
            assert f"    component of: {entry.component_of}" in lines, entry_id
    # Words that fit nothing print no entry, and say so.
    nothing = run("stacks", "--problem", "zzzzqq")
    assert nothing.returncode == 0 and not listed(nothing.stdout) and "no stack fits" in nothing.stdout


def test_cli_stacks_matches_words_across_an_entry(catalog):
    """Every word has to be somewhere in an entry (its id, name or what, or its fits), not in one fit: so the problem
    and the quality asked for can come from different fits of the same stack."""
    by_id = {entry.id: entry for entry in catalog.entries}
    # Retrieval latency: the retrieval entries whose problem is speed.
    words = ["retrieval", "latency"]
    done = run("stacks", "--problem", *words)
    assert done.returncode == 0, done.stderr
    rows = listed(done.stdout)
    assert set(rows) == {entry.id for entry in catalog.entries if fits_words(entry, words, catalog.problems)}
    assert "cuvs" in rows, "cuVS is the retrieval entry for a slow retrieval span"
    assert all("retrieval" in {fit.problem for fit in by_id[entry_id].fits} for entry_id in rows), sorted(rows)
    # Words that sit in different fits of one stack: the RAG Blueprint's retrieval fit and its documents fit.
    words = ["retrieval", "documents"]
    rows = listed(run("stacks", "--problem", *words).stdout)
    assert not in_one_fit(by_id["rag-blueprint"], words, catalog.problems), "this case needs words that no single fit holds"
    assert set(rows) == {entry.id for entry in catalog.entries if fits_words(entry, words, catalog.problems)}
    assert {"rag-blueprint", "nemo-retriever-library", "nemotron-retriever-nims"} <= set(rows)
    # A word that is nowhere in an entry still keeps it out.
    assert "rag-blueprint" not in listed(run("stacks", "--problem", "retrieval", "documents", "zzzzqq").stdout)


def test_cli_stacks_prints_and_searches_the_labels_the_catalog_gives(tmp_path, monkeypatch, capsys):
    """The labels are the catalog file's: `stacks` prints the one the file gives beside each fit's problem and reads it in a
    search, whatever it says, and where nothing fits it lists the file's problems in the file's order."""
    labels = {"tool-calling": "Reliable calls, as this file says", "retrieval": "Finding passages"}
    monkeypatch.setattr(engine_stacks, "STACKS_YAML", write_catalog(tmp_path, synthetic_stack(), problems=labels))

    assert main(["stacks", "--problem", "reliable", "calls"]) == 0
    found = capsys.readouterr().out
    assert listed(found).keys() == {"synthetic-stack"}, found
    assert "    fit: Reliable calls, as this file says (tool-calling)" in found.splitlines()
    # A word from the label of a problem that no fit of the stack names finds nothing, and the command says which problems it knows.
    assert main(["stacks", "--problem", "passages"]) == 0
    nothing = capsys.readouterr().out
    assert not listed(nothing) and 'try other words, or a problem: tool-calling, retrieval' in nothing


def test_cli_stacks_lists_every_entry_and_every_retired_product(catalog):
    done = run("stacks")
    assert done.returncode == 0, done.stderr
    rows = listed(done.stdout)
    assert [row for row in rows if row not in {r.id for r in catalog.retired}] == [e.id for e in catalog.entries]
    first = done.stdout.splitlines()[0]
    assert catalog.version in first and catalog.reviewed in first and str(len(catalog.entries)) in first
    for retired in catalog.retired:
        status, who, name, lines = rows[retired.id]
        assert status == "retired" and name == retired.name
        assert retired.note in " ".join(line.strip() for line in lines)
        if retired.replaced_by:
            assert who.startswith("use ") and all(replacement in who for replacement in retired.replaced_by)
        else:
            assert who == "no replacement named", retired.id
    # A word that names a retired product finds it, with what to use instead, or that NVIDIA names nothing.
    found = run("stacks", "--problem", "agent", "toolkit")
    assert found.returncode == 0 and listed(found.stdout)["nemo-agent-toolkit"][1] == "use nemo-relay or nemo-helix"
    flywheel = run("stacks", "--problem", "data", "flywheel")
    assert flywheel.returncode == 0, flywheel.stderr
    assert listed(flywheel.stdout)["data-flywheel-blueprint"][:2] == ("retired", "no replacement named")

