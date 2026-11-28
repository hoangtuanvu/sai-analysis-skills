"""Two things a run must say before round 0: what the agent is for (an ETHOS with its sections), and where each lever lives.

`init` needs an ETHOS.md with Mission, Intended behavior (or behaviour), Failure conditions and Change Scope sections, each with
something under it: the loop is held to it, Compass judges traces against it and the tasks are written from it, so a run without one
has nothing to be held to. And a key of agent.yaml that no lever names is unclassified, not the context lever: scan-diff refuses a
change to it (`unscoped`) until the person rescopes it onto a lever.
"""
from __future__ import annotations

import pytest
import yaml
from sai_loop.rules import DEFAULT_SURFACES
from sai_loop.start import ETHOS_SECTIONS

from tests.helpers import edit, read_yaml, write
from tests.test_scan import findings, prepared, scan

FULL = """# Ethos of the synthetic agent

## Mission

Answer shoppers' questions from the policy documents.

## Intended behavior

1. Cite the policy.

## Failure conditions

The agent fails when it answers from memory.

## Change Scope

- System prompt: yes
- Model selection: with-approval
"""


def ethos_with(tmp_path, text=FULL):
    return write(tmp_path / "ETHOS-under-test.md", text)


# an ETHOS is needed

def test_init_needs_an_ethos(loop, world, tmp_path):
    run = tmp_path / "runs" / "a"
    done = loop(*world.init_argv(run, ethos=False))
    assert done.code == 2 and done.key == "bad-input" and "--ethos" in done.err and "Failure conditions" in done.err
    assert not run.exists()


def test_the_sections_are_the_four_the_skill_names():
    assert [name for name, _ in ETHOS_SECTIONS] == ["Mission", "Intended behavior", "Failure conditions", "Change Scope"]


def test_a_full_ethos_is_taken_and_so_are_the_other_spellings(loop, world, tmp_path):
    variants = (FULL, FULL.replace("Intended behavior", "Intended behaviour"),
                FULL.replace("## Mission", "# Mission").replace("## Change Scope", "### **Change Scope**"),
                FULL.replace("## Failure conditions", "## failure condition:"))
    for number, text in enumerate(variants):
        run = tmp_path / "runs" / f"r{number}"
        argv = world.init_argv(run, ethos=False) + ["--ethos", str(ethos_with(tmp_path, text))]
        assert loop(*argv).code == 0, text


@pytest.mark.parametrize("missing", ["Mission", "Intended behavior", "Failure conditions", "Change Scope"])
def test_an_ethos_without_a_section_is_refused_by_name(loop, world, tmp_path, missing):
    text = "\n".join(block for block in FULL.split("\n\n")
                     if missing not in block and (missing != "Intended behavior" or "Cite the policy" not in block)
                     and (missing != "Failure conditions" or "answers from memory" not in block)
                     and (missing != "Mission" or "Answer shoppers" not in block)
                     and (missing != "Change Scope" or "System prompt" not in block))
    run = tmp_path / "runs" / "a"
    argv = world.init_argv(run, ethos=False) + ["--ethos", str(ethos_with(tmp_path, text))]
    done = loop(*argv)
    assert done.code == 2 and done.key == "bad-input" and missing in done.err and not run.exists()


def test_a_section_with_nothing_under_it_is_refused(loop, world, tmp_path):
    text = FULL.replace("1. Cite the policy.\n", "")
    run = tmp_path / "runs" / "a"
    done = loop(*(world.init_argv(run, ethos=False) + ["--ethos", str(ethos_with(tmp_path, text))]))
    assert done.code == 2 and done.key == "bad-input" and "nothing under Intended behavior" in done.err


def test_an_ethos_that_is_not_text_is_refused(loop, world, tmp_path):
    path = tmp_path / "ETHOS.md"
    path.write_bytes(b"\xff\xfe\x00 not utf-8")
    done = loop(*(world.init_argv(tmp_path / "runs" / "a", ethos=False) + ["--ethos", str(path)]))
    assert done.code == 2 and done.key == "bad-input" and "UTF-8" in done.err


def test_the_ethos_in_the_fixture_world_has_its_sections(world):
    text = world.ethos.read_text(encoding="utf-8").lower()
    for name, _ in ETHOS_SECTIONS:
        assert name.lower() in text


# a key no lever names

def test_the_context_lever_names_its_own_key_and_no_catch_all():
    assert DEFAULT_SURFACES["context"] == ["agent.yaml#context", "context.yaml"]
    assert not any(pattern.endswith("#*") for patterns in DEFAULT_SURFACES.values() for pattern in patterns)


def test_a_key_no_lever_names_is_unscoped_whatever_the_card(loop, run):
    agent = prepared(loop, run)
    edit(agent / "agent.yaml", "temperature: 0.2", "temperature: 0.9")
    done = scan(loop, run)
    assert done.code == 1 and findings(done) == ["unscoped  agent.yaml (key temperature): belongs to no lever"]


def test_the_context_key_belongs_to_the_context_lever(loop, run):
    agent = prepared(loop, run, "context")
    data = yaml.safe_load((agent / "agent.yaml").read_text(encoding="utf-8"))
    data["context"] = {"summarize_after_turns": 20}
    (agent / "agent.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    assert scan(loop, run).code == 0


def test_the_person_can_rescope_a_key_onto_a_lever(loop, run, tmp_path):
    surfaces = write(tmp_path / "surfaces.yaml", "context: [agent.yaml#context, context.yaml, agent.yaml#temperature]\n")
    assert loop("rescope", run, "--surfaces", surfaces, "--reason=the temperature is a context setting here").code == 0
    assert "agent.yaml#temperature" in read_yaml(run / "rules.yaml")["surfaces"]["context"]
    agent = prepared(loop, run, "context")
    edit(agent / "agent.yaml", "temperature: 0.2", "temperature: 0.9")
    assert scan(loop, run).code == 0


def test_the_documents_say_what_init_needs_of_an_ethos():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for name in ("references/contracts.md", "SKILL.md"):
        text = " ".join((root / name).read_text(encoding="utf-8").split())
        assert all(section in text for section, _ in ETHOS_SECTIONS), name
        assert "Intended behavior" in text and "init" in text
