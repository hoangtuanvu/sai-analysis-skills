"""An NVIDIA pointer in a recommendation is a link to NVIDIA's documentation, {url, title, why}: check holds the url to
its sites, written as a browser reads it, and refuses a `ref` it has no resolver to look up. Synthetic traces only."""

import copy

from sai_trace.check import DOC_SITES, check
from sai_trace.report import render
from tests.traces import VALID, make_run, write_analysis


def _with_pointers(run, pointers) -> list:
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["nvidia"] = pointers
    write_analysis(run, data)
    return [p.message for p in check(run) if "nvidia" in p.where]


def test_check_url_pointer_domains(tmp_path, flagged_trace):
    run = make_run(tmp_path, {"flagged": flagged_trace})
    for url in ("https://docs.nvidia.com/nim/x", "https://developer.nvidia.com/dynamo", "https://build.nvidia.com/m",
                "https://github.com/NVIDIA/TensorRT-LLM", "https://github.com/ai-dynamo/dynamo",
                "https://github.com/NVIDIA-NeMo/Guardrails"):
        assert _with_pointers(run, [{"url": url, "title": "Docs", "why": "fits"}]) == [], url
    for url in ("http://docs.nvidia.com/x", "https://example.com/x", "https://github.com/other/x",
                "https://docs.nvidia.com.evil.example/x", "https://user@docs.nvidia.com/x"):
        assert _with_pointers(run, [{"url": url, "title": "Docs", "why": "fits"}]), url
    assert _with_pointers(run, [{"url": "https://docs.nvidia.com/x", "why": "no title"}])


def test_check_url_pointer_is_written_plainly(tmp_path, flagged_trace):
    """Lower-case https and no whitespace anywhere: summary.json lists the links for the user to open, as written."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    for url in ("HTTPS://docs.nvidia.com/nim/x", " https://docs.nvidia.com/x", "https://docs.nvidia.com/a b",
                "https://docs.nvidia.com/x\n", "https://docs.nvidia.com/x\t"):
        assert _with_pointers(run, [{"url": url, "title": "Docs", "why": "fits"}]), repr(url)


def test_check_url_pointer_refuses_dot_segments(tmp_path, flagged_trace):
    """A browser resolves . and .. segments (written plainly or percent-encoded) before it goes anywhere, so
    github.com/NVIDIA/../other-org is another organization's page: refused, wherever the segment is."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    for url in ("https://github.com/NVIDIA/../other-org/repo", "https://github.com/NVIDIA/%2e%2e/other-org/repo",
                "https://github.com/NVIDIA/.%2E/other-org", "https://github.com/NVIDIA/./x",
                "https://docs.nvidia.com/nim/../../x", "https://github.com/NVIDIA\\..\\other-org"):
        assert _with_pointers(run, [{"url": url, "title": "Docs", "why": "fits"}]), url


def test_a_ref_without_a_resolver_asks_for_a_documentation_link(tmp_path, flagged_trace):
    run = make_run(tmp_path, {"flagged": flagged_trace})
    [message] = _with_pointers(run, [{"ref": "stack:acme-stack/concept:open-concept", "why": "fits"}])
    assert "{url, title, why}" in message and all(site in message for site in DOC_SITES)
    assert "stack lab" not in message.lower()


def test_report_links_documentation_without_a_note_for_the_customer(tmp_path, flagged_trace):
    """A documentation link is checked for its site only. Saying so is for the user, beside the report (summary.json
    lists the links), not for the customer who reads it."""
    run = make_run(tmp_path, {"flagged": flagged_trace})
    data = copy.deepcopy(VALID)
    data["recommendations"][0]["nvidia"] = [{"url": "https://docs.nvidia.com/nim/x", "title": "NIM docs", "why": "fits"}]
    write_analysis(run, data)
    page = render(run).read_text()
    assert "wasn't available" not in page
    assert 'href="https://docs.nvidia.com/nim/x"' in page
