"""The problems planted in the world on purpose, one test each, and the README that lists them.

The example is only worth running if its agent has something to find: a tool that tells it too little, an error that
tells it nothing, a result that costs too much. A planted problem fixed by accident (or a README that lists one the
world no longer has) would leave the loop with nothing to improve, so each one is held here.
"""

from __future__ import annotations

import asyncio
import re

import pytest

import legal_agent_data as data
from legal_world.server import build_server
from legal_world.tools import WorldError, check_validity, get_document, get_provision, search_law

README = data.WORLD / "README.md"

QUESTION = "Thời hạn cấp đổi sổ đỏ là bao lâu?"


@pytest.fixture(scope="module")
def descriptions(corpus) -> dict[str, str]:
    tools = asyncio.run(build_server(corpus).list_tools())
    return {tool.name: tool.description or "" for tool in tools}


@pytest.fixture(scope="module")
def schemas(corpus) -> dict[str, dict]:
    tools = asyncio.run(build_server(corpus).list_tools())
    return {tool.name: tool.inputSchema for tool in tools}


def test_search_law_says_next_to_nothing_about_itself(descriptions, schemas):
    text = descriptions["search_law"]
    assert len(text) <= 60
    for word in ("snippet", "id", "rank", "article", "accent", "BM25", "k "):
        assert word not in text.lower(), word
    assert all("description" not in prop for prop in schemas["search_law"]["properties"].values())


def test_search_snippets_open_with_a_long_title_and_run_long(corpus):
    hits = {hit["id"]: hit for hit in search_law(corpus, QUESTION, 10)}
    snippet = hits["31/2099/QH99#d7"]["snippet"]
    assert snippet.startswith("Điều 7. Thời hạn giải quyết") and len(snippet) >= 450
    top10 = sum(len(hit["snippet"]) for hit in search_law(corpus, QUESTION, 10))
    assert top10 >= 3000, "ten hits cost thousands of characters"


def test_search_hits_have_no_heading_and_no_validity(corpus):
    for hit in search_law(corpus, QUESTION, 10):
        assert set(hit) == {"id", "doc_id", "score", "snippet"}


def test_lookalike_articles_rank_close_to_the_right_one(corpus):
    hits = search_law(corpus, QUESTION, 10)
    score = {hit["id"]: hit["score"] for hit in hits}
    right, stale = score["31/2099/QH99#d7"], score["05/2090/QH90#d7"]
    assert stale >= right, "the repealed article scores at least as high as the current one"
    assert score["31/2099/QH99#d6"] >= 0.5 * right and score["31/2099/QH99#d13"] >= 0.4 * right


def test_get_provision_does_not_say_what_an_id_looks_like(descriptions, schemas):
    text = descriptions["get_provision"]
    assert len(text) <= 80
    for fragment in ("#d", "format", "clause", "article", "act", "e.g.", "example", "k1"):
        assert fragment not in text.lower(), fragment
    assert all("description" not in prop for prop in schemas["get_provision"]["properties"].values())


def test_get_provision_fails_with_two_words(corpus):
    with pytest.raises(WorldError) as error:
        get_provision(corpus, "Điều 7 khoản 1 Luật 31/2099/QH99")
    assert str(error.value) == "not found"


def test_get_document_returns_a_whole_act_and_does_not_warn(corpus, descriptions):
    provision = get_provision(corpus, "31/2099/QH99#d7.k1")["text"]
    document = get_document(corpus, "doc-luat-31-2099-qh99")["text"]
    assert len(document) >= 15 * len(provision)
    text = descriptions["get_document"].lower()
    for word in ("whole", "entire", "large", "long", "token", "prefer", "instead", "get_provision"):
        assert word not in text, word


def test_check_validity_does_not_say_which_date_form_it_wants(corpus, descriptions, schemas):
    text = descriptions["check_validity"]
    assert not re.search(r"yyyy|iso|\d{4}-\d{2}", text, re.IGNORECASE)
    assert all("description" not in prop for prop in schemas["check_validity"]["properties"].values())
    with pytest.raises(WorldError) as error:
        check_validity(corpus, "31/2099/QH99", "01/06/2099")
    assert str(error.value) == "invalid as_of"


PLANTED = {
    "search-vague-description",
    "search-long-snippets",
    "search-no-heading",
    "search-lookalikes",
    "provision-id-format-missing",
    "provision-bare-not-found",
    "document-whole-act",
    "validity-date-format-missing",
}


def planted_section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("## Planted problems")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_the_readme_lists_every_planted_problem_and_no_other():
    ids = set(re.findall(r"^\| `([a-z-]+)` \|", planted_section(), re.MULTILINE))
    assert ids == PLANTED


def test_the_readme_names_every_lookalike_it_plants():
    section = planted_section()
    for right, others in data.LOOKALIKES.items():
        assert right in section, right
        for other in others:
            assert other in section, other


def test_the_readme_says_what_the_world_is_and_is_not():
    text = README.read_text(encoding="utf-8")
    for fragment in ("made up", "2099", "LEGAL_WORLD_CORPUS", "/opt/legal-world/corpus", "stdio"):
        assert fragment in text, fragment
