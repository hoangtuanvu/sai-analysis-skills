"""The best-practice checks of a trace's skills (SK; practice_checks/skills.py). Each check is held to a gap, a met and
a not-seen case, and to the cases where it can't be sure (a skill never loaded, a catalog that may cut or combine what
it lists, a read that doesn't start at a file's top, a description that isn't in English), which are never a gap.
Synthetic traces only."""

import json

from tests.practice_traces import (THREE, assert_points_at_the_trace, checked, digested, gen, history, practice)
from tests.traces import tool

LOAD_SKILL = tool("load_skill", {"name": {"type": "string", "description": "Which skill."}}, ("name",),
                  description=THREE)
READ_FILE = tool("read_file", {"file_path": {"type": "string", "description": "Which file."}}, ("file_path",),
                 description=THREE)
READ_SKILL_FILE = tool("read_skill_file", {"name": {"type": "string", "description": "Which skill."},
                                           "path": {"type": "string", "description": "Which file in it."}},
                       description=THREE)
TOOLS = [LOAD_SKILL, READ_FILE, READ_SKILL_FILE]
DESCRIBED = "Drafts memos from notes. Use when the user asks for a memo or a report."
# The harness's own list of the skills it offers, as the agent's set-up span carries it.
OFFERED = ("agent-span-0001", "root-span-0001", "SPAN", "execute_agent_task", 0.1, 59.0,
           {"input": {"skills": ["report-writer", "notes", "Bad Name With Spaces"]}})


def skill_md(name: str = "report-writer", description: str = DESCRIBED, lines: int = 20,
             body: str | None = None) -> str:
    """A SKILL.md: its frontmatter, then `lines` lines of instructions (or `body`)."""
    text = body if body is not None else "\n".join(f"Step {k}: check the notes, then write." for k in range(lines))
    return f"---\nname: {name}\ndescription: {description}\n---\n{text}"


def loading(*steps, system=None, rows=(), tools=TOOLS):
    """A trace whose one model call carries `steps` (tool name, arguments, result) in its history."""
    return digested(*rows, gen(1, tools=list(tools), system=system, messages=history(*steps)))


def loaded(text: str, name: str = "report-writer", **kwargs):
    return loading(("load_skill", {"name": name}, text), **kwargs)


def catalog(*entries: tuple[str, str, str | None]) -> str:
    """A system prompt with a skill catalog in the Agent Skills client guide's form: name, description, location."""
    skills = "".join(f"<skill>\n<name>{name}</name>\n<description>{description}</description>\n"
                     + (f"<location>{where}</location>\n" if where else "") + "</skill>\n"
                     for name, description, where in entries)
    return f"You draft documents.\n<available_skills>\n{skills}</available_skills>\n"


# ---- SK-01: frontmatter ---------------------------------------------------------------------------------------------

def test_sk_frontmatter_gap_met_and_not_seen():
    trace, t = loaded(skill_md(name="report--writer", description="x" * 1025))
    gap = practice(t, "SK-01")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 skill has frontmatter outside the specification's limits: a name "
                                          "with consecutive hyphens, a description over 1,024 characters")
    assert [(e["observation"], e["field"], e["path"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.2.content")]
    assert gap["evidence"][0]["detail"] == ("turn 1: load_skill: report--writer: a name with consecutive hyphens; a "
                                            "description of 1,025 characters")
    assert_points_at_the_trace(trace, gap)
    long = practice(loaded(skill_md(name="a" * 65))[1], "SK-01")
    assert long["status"] == "gap" and "a name of 65 characters" in long["evidence"][0]["detail"]

    met = practice(loaded(skill_md())[1], "SK-01")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the skill's frontmatter is within the specification's limits: a name of 64 "
                                          "characters or fewer, with no --, and a description of 1,024 or fewer")
    plain = practice(loaded("Write the memo in three parts.")[1], "SK-01")         # no frontmatter in the result
    assert plain == {"id": "SK-01", "status": "not-seen", "evidence": [], "measured": {
        "summary": "no SKILL.md frontmatter, nor a skill catalog that names skills, in this trace"}}
    assert practice(digested(gen(1, tools=[READ_FILE]))[1], "SK-01")["measured"]["summary"].startswith(
        "not applicable: no skill offered or loaded")


def test_sk_frontmatter_compares_a_name_with_its_folder_only_where_a_path_shows_it():
    path = "/skills/report-writer/SKILL.md"
    gap = practice(loading(("read_file", {"file_path": path}, skill_md(name="report-builder")), rows=[OFFERED])[1],
                   "SK-01")
    assert gap["status"] == "gap"
    assert gap["evidence"][0]["detail"].endswith("report-builder: a name unlike its folder, report-writer")
    same = practice(loading(("read_file", {"file_path": path}, skill_md()), rows=[OFFERED])[1], "SK-01")
    assert same["status"] == "met"
    stored = "/tmp/skills/af2a9c1e8b7d4e6f/SKILL.md"               # a harness's own store: the folder is an id
    hashed = practice(loading(("load_skill", {"name": "report-writer"}, "Loaded."),
                              ("read_file", {"file_path": stored}, skill_md()), rows=[OFFERED])[1], "SK-01")
    assert hashed["status"] == "met"
    numbered = "\n".join(f"{k + 1:6d}\t{line}" for k, line in enumerate(skill_md(name="report--x").split("\n")))
    read = practice(loading(("read_file", {"file_path": path}, numbered), rows=[OFFERED])[1], "SK-01")
    assert read["status"] == "gap"                               # a read with line numbers is read without them


def test_sk_frontmatter_claims_nothing_a_catalog_may_have_changed():
    """A catalog may list a skill under its plugin's namespace, or join its description with more text (Claude Code
    joins when_to_use): neither is the frontmatter's own value, so neither is a gap."""
    listed = catalog(("my-plugin-with-a-long-namespace-for-its-skills:report-writer", DESCRIBED, None),
                     ("notes", "y" * 1100, None))
    found = practice(loaded("Loaded.", system=listed)[1], "SK-01")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == ("no frontmatter outside the limits was seen, but 1 skill's description "
                                            "is over 1,024 characters only in the catalog, which may add to it")
    bad = catalog(("report--writer", DESCRIBED, "/skills/report--writer/SKILL.md"))
    assert practice(loaded("Loaded.", system=bad)[1], "SK-01")["status"] == "gap"          # a name is a name
    broken = "---\nname: [report\ndescription: x\n---\nBody."                           # not YAML
    assert practice(loaded(broken)[1], "SK-01")["status"] == "not-seen"


# ---- SK-02: descriptions that trigger ------------------------------------------------------------------------------

def test_sk_description_trigger_gap_met_and_not_seen():
    trace, t = loaded(skill_md(description="Drafts memos from the notes."))
    gap = practice(t, "SK-02")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 skill description never says when to use the skill or speaks in "
                                          "the first or second person")
    assert gap["evidence"][0]["detail"] == "turn 1: load_skill: report-writer: never says when to use it"
    assert_points_at_the_trace(trace, gap)
    person = practice(loaded(skill_md(description="I can help you draft memos. Use when asked for one."))[1], "SK-02")
    assert person["status"] == "gap" and person["evidence"][0]["detail"].endswith("speaks in the first or second "
                                                                                  "person")
    listed = practice(loaded("Loaded.", system=catalog(("notes", "You can use this to take notes.", None)))[1],
                      "SK-02")
    assert listed["status"] == "gap"
    assert listed["evidence"][0]["path"] == "messages.0.content"

    met = practice(loaded(skill_md())[1], "SK-02")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the skill description says when to use the skill, in the third person")
    assert practice(loaded("Loaded.")[1], "SK-02")["status"] == "not-seen"          # no description to read


def test_sk_description_trigger_reads_only_what_it_can_be_sure_of():
    cut = catalog(("notes", "Takes meeting notes and turns them into action lists for the team and its…", None))
    assert practice(loaded("Loaded.", system=cut)[1], "SK-02")["status"] == "not-seen"    # the catalog may cut it
    vietnamese = skill_md(description="Soạn công văn từ ghi chú cuộc họp của người dùng.")
    assert practice(loaded(vietnamese)[1], "SK-02")["status"] == "not-seen"             # not English: not judged
    for said in ("Answers questions like 'I can't log in'. Use when the user reports a login problem.",
                 "Finds lost files. Use when you can't find a file.",
                 "Drafts memos. Use it for meeting notes.",
                 'Explains errors such as "I can see a blank page". Use for page errors.',
                 'Answers "I can help you" to a greeting. Use when the user says hello.'):
        assert practice(loaded(skill_md(description=said))[1], "SK-02")["status"] == "met", said


# ---- SK-04: body size -----------------------------------------------------------------------------------------------

def test_sk_body_size_gap_met_and_not_seen():
    trace, t = loaded(skill_md(lines=600))
    gap = practice(t, "SK-04")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 skill body loaded is 500 lines or more, or 5,000 tokens or more "
                                          "(the largest: 600 lines, at least 4,242 tokens)")
    assert gap["evidence"][0]["detail"].startswith("turn 1: load_skill: report-writer: 600 lines, at least ")
    assert_points_at_the_trace(trace, gap)
    wordy = practice(loaded(skill_md(body="Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 500))[1],
                     "SK-04")
    assert wordy["status"] == "gap"                           # one line, at least 5,444 tokens

    met = practice(loaded(skill_md())[1], "SK-04")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the skill body loaded is 20 lines, about 234 tokens by estimate: under 500 "
                                          "lines and 5,000 tokens")
    offered = practice(digested(OFFERED, gen(1, tools=TOOLS))[1], "SK-04")             # offered, never loaded
    assert offered["status"] == "not-seen" and offered["measured"]["summary"] == "no skill was loaded in this trace"
    close = practice(loaded(skill_md(body="Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 300))[1],
                     "SK-04")
    assert close["status"] == "not-seen"                      # about 5,344 tokens by estimate, at least 3,266
    pair = loaded(skill_md(lines=120))
    assert checked(pair, "SK-04", lines=100, tokens=5000)["status"] == "gap"           # the threshold is the rule's


def test_sk_body_size_counts_the_body_a_read_of_skill_md_loads_without_its_frontmatter():
    path = "/skills/report-writer/SKILL.md"
    read = practice(loading(("read_file", {"file_path": path}, skill_md(lines=600)), rows=[OFFERED])[1], "SK-04")
    assert read["status"] == "gap"
    short_lines = "\n".join(f"Step {k}." for k in range(499))
    edge = practice(loaded(skill_md(body=short_lines))[1], "SK-04")  # 503 lines with its frontmatter: the body is 499
    assert edge["status"] == "met"


# ---- SK-05: reference files ----------------------------------------------------------------------------------------

def reference(lines: int, top: str = "") -> str:
    sections = "\n".join(f"## Part {k}\nDo step {k} with care." for k in range(lines // 2))
    return f"# API reference\n{top}{sections}"


def test_sk_reference_toc_gap_met_and_not_seen():
    path = "/skills/report-writer/references/api.md"
    trace, t = loading(("read_file", {"file_path": path}, reference(150)), rows=[OFFERED])
    gap = practice(t, "SK-05")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == ("1 of 1 skill reference file read from its top is over 100 lines with no "
                                          "table of contents at its top")
    assert gap["evidence"][0]["detail"] == "turn 1: read_file: 151 lines, no table of contents in its first 50 lines"
    assert_points_at_the_trace(trace, gap)
    relative = loading(("read_skill_file", {"name": "report-writer", "path": "references/api.md"}, reference(150)),
                       rows=[OFFERED])
    assert practice(relative[1], "SK-05")["status"] == "gap"

    contents = "## Contents\n- Part 0\n- Part 1\n- Part 2\n"
    met = practice(loading(("read_file", {"file_path": path}, reference(150, contents)), rows=[OFFERED])[1], "SK-05")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("the skill reference file read is 100 lines or fewer, or starts with a table "
                                          "of contents")
    short = practice(loading(("read_file", {"file_path": path}, reference(80)), rows=[OFFERED])[1], "SK-05")
    assert short["status"] == "met"
    none = practice(loaded(skill_md())[1], "SK-05")
    assert none["status"] == "not-seen"
    assert none["measured"]["summary"] == "no skill reference file was read in this trace"


def test_sk_reference_toc_knows_a_table_of_contents_in_other_forms():
    path = "/skills/report-writer/reference.md"
    linked = "".join(f"- [Part {k}](#part-{k})\n" for k in range(3))
    listed = "".join(f"{k + 1}. Part {k}\n" for k in range(4))                 # items that are the headings below
    for top in (linked, listed, "**Table of contents**\n"):
        found = practice(loading(("read_file", {"file_path": path}, reference(150, top)), rows=[OFFERED])[1], "SK-05")
        assert found["status"] == "met", top


def test_sk_reference_toc_judges_only_a_reference_read_from_its_top():
    path = "/skills/report-writer/references/api.md"
    later = loading(("read_file", {"file_path": path, "offset": 200}, reference(150)), rows=[OFFERED])
    assert practice(later[1], "SK-05")["status"] == "not-seen"                # the file's top wasn't read
    numbered = "\n".join(f"{k + 201:6d}\t{line}" for k, line in enumerate(reference(150).split("\n")))
    assert practice(loading(("read_file", {"file_path": path}, numbered), rows=[OFFERED])[1], "SK-05")["status"] == (
        "not-seen")                                                           # its lines start at 201
    template = "/skills/report-writer/assets/memo-template.md"               # a template, not a reference
    assert practice(loading(("read_file", {"file_path": template}, reference(150)), rows=[OFFERED])[1],
                    "SK-05")["status"] == "not-seen"
    script = "/skills/report-writer/scripts/build.py"
    assert practice(loading(("read_file", {"file_path": script}, reference(150)), rows=[OFFERED])[1],
                    "SK-05")["status"] == "not-seen"


# ---- SK-06: activation by a listed name ---------------------------------------------------------------------------

def test_sk_activation_gap_met_and_not_seen():
    listed = catalog(("notes", DESCRIBED, None))
    trace, t = loading(("load_skill", {"name": "payroll-export"}, "Loaded."), system=listed)
    gap = practice(t, "SK-06")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == "1 of 1 skill activation asks for a skill the catalog doesn't list"
    assert [(e["observation"], e["field"], e["path"], e["detail"]) for e in gap["evidence"]] == [
        ("gen-0001", "input", "messages.2", "load_skill asks for payroll-export, which no catalog lists")]
    assert_points_at_the_trace(trace, gap)

    met = practice(loading(("load_skill", {"name": "report-writer"}, "Loaded."), rows=[OFFERED])[1], "SK-06")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == "the skill activation asks for a skill the catalog lists"
    bare = practice(loading(("load_skill", {"name": "payroll-export"}, "Loaded."))[1], "SK-06")   # no catalog seen
    assert bare["status"] == "not-seen"
    assert bare["measured"]["summary"] == "the trace shows no skill catalog to hold the activations up to"
    assert practice(digested(OFFERED, gen(1, tools=TOOLS))[1], "SK-06")["status"] == "not-seen"   # nothing activated


def test_sk_activation_finds_the_names_a_catalog_lists_in_any_form():
    """A name the model got from anywhere in its context, or that the harness lists in a form it vets out, is listed:
    the catalog the engine reads may not be the whole of it."""
    markdown = "You draft documents.\n## Skills\n- **payroll-export**: Exports the payroll. Use when asked.\n"
    listed = ("load_skill", {"name": "report-writer"}, "Loaded.")       # shows the harness's list is the catalog
    cases = [
        loading(listed, ("load_skill", {"name": "payroll-export"}, "Loaded."), rows=[OFFERED], system=markdown),
        loading(("load_skill", {"name": "Bad Name With Spaces"}, "Loaded."), rows=[OFFERED]),
        loading(("load_skill", {"name": "report_writer"}, "Loaded."), rows=[OFFERED]),
        loading(listed, ("import_skill", {"name": "payroll-export"}, "Imported."),
                ("load_skill", {"name": "payroll-export"}, "Loaded."), rows=[OFFERED]),
        loading(("load_skill", {"name": "payroll-export"}, "Loaded."), rows=[OFFERED], tools=[
            tool("load_skill", {"name": {"type": "string", "description": "Which.", "enum": ["payroll-export"]}},
                 description=THREE)]),
    ]
    for pair in cases:
        assert practice(pair[1], "SK-06")["status"] == "met"
    listed = catalog(("report-writer", DESCRIBED, None))
    assert practice(loading(("load_skill", {"name": "payroll-export"}, "Loaded."), system=listed)[1],
                    "SK-06")["status"] == "gap"                            # the system prompt's catalog alone


# ---- SK-07: a skill loaded cut ------------------------------------------------------------------------------------

def test_sk_skill_truncated_gap_met_and_not_seen():
    trace, t = loaded(skill_md() + "\n\n[... truncated: 500 more characters]")
    gap = practice(t, "SK-07")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == "1 of 1 skill loaded was cut before the model saw it (500 characters cut)"
    assert gap["evidence"][0]["detail"] == "turn 1: load_skill: report-writer: cut 500 characters"
    assert_points_at_the_trace(trace, gap)

    met = practice(loaded(skill_md())[1], "SK-07")
    assert met["status"] == "met"
    assert met["measured"]["summary"] == ("no truncation marker in the skill loaded (skill content lost at a compaction "
                                          "isn't measured)")
    two = loading(("load_skill", {"name": "report-writer"}, skill_md()), ("load_skill", {"name": "notes"},
                                                                          skill_md(name="notes")))
    assert practice(two[1], "SK-07")["measured"]["summary"] == (
        "no truncation marker in any of the 2 skills loaded (skill content lost at a compaction isn't measured)")
    assert practice(digested(OFFERED, gen(1, tools=TOOLS))[1], "SK-07")["status"] == "not-seen"


def test_sk_skill_truncated_starts_from_the_flag_and_counts_only_skills():
    other = loading(("load_skill", {"name": "report-writer"}, skill_md()),
                    ("read_file", {"file_path": "/tmp/notes.txt"}, "notes\n\n[... truncated: 90 more characters]"))
    assert practice(other[1], "SK-07")["status"] == "met"            # a cut file read isn't a skill's
    trace, t = loaded(skill_md() + "\n\n[... truncated: 500 more characters]")
    assert checked((trace, {**t, "flags": []}), "SK-07")["status"] == "met"


def test_skill_names_are_masked_and_no_skill_text_is_kept():
    secret = "jane.doe@example.com"
    _, t = loaded(skill_md(name=secret, description="Hidden-description-marker for the notes."), name=secret)
    text = json.dumps([r for r in t["practices"] if r["id"].startswith("SK-")])
    assert secret not in text and "<email>" in text
    for kept in ("Hidden-description-marker", "check the notes"):
        assert kept not in text


# ---- false gaps found in self-review --------------------------------------------------------------------------------

def test_sk_description_trigger_reads_when_to_use_beside_the_description():
    """Claude Code skills may say when to use them in their own when_to_use field, which its listing joins with the
    description: a description without "when" isn't a gap when that field says it."""
    text = ("---\nname: report-writer\ndescription: Drafts memos from the notes.\n"
            "when_to_use: Use when the user asks for a memo.\n---\nStep 1.")
    assert practice(loaded(text)[1], "SK-02")["status"] == "met"


def test_sk_description_trigger_never_calls_a_catalogs_description_whenless():
    """A catalog may show only part of a description (its first line, say), whole as it looks: whether a skill says
    when to use it is read only from its SKILL.md. What a catalog shows can still speak in the first person."""
    first_line = catalog(("notes", "Takes meeting notes for the team and its projects.", None))
    found = practice(loaded("Loaded.", system=first_line)[1], "SK-02")
    assert found["status"] == "not-seen"
    assert found["measured"]["summary"] == ("the skill descriptions in English are listed only in a catalog, which may "
                                            "cut them or leave out when_to_use, so whether they say when to use the "
                                            "skill can't be told")


def test_sk_activation_counts_the_harness_list_only_where_it_names_a_skill_activated():
    """A list under a key about skills may be anything (an HR app's skills: [python, sql]); it is the skill catalog
    only where the trace activates a skill it names."""
    hr = ("agent-span-0001", "root-span-0001", "SPAN", "execute_agent_task", 0.1, 59.0,
          {"input": {"skills": ["python", "sql"]}})
    other = practice(loading(("load_skill", {"name": "payroll-export"}, "Loaded."), rows=[hr])[1], "SK-06")
    assert other["status"] == "not-seen"
    both = loading(("load_skill", {"name": "report-writer"}, "Loaded."),
                   ("load_skill", {"name": "payroll-export"}, "Loaded."), rows=[OFFERED])
    gap = practice(both[1], "SK-06")
    assert gap["status"] == "gap"
    assert gap["measured"]["summary"] == "1 of 2 skill activations asks for a skill the catalog doesn't list"


def test_sk_frontmatter_judges_only_what_is_surely_a_name_and_a_folder():
    titled = catalog(("Report writer that drafts memos and reports from the team's own meeting notes", DESCRIBED,
                      None))                                                          # 75 characters, no colon
    assert practice(loaded("Loaded.", system=titled)[1], "SK-01")["status"] != "gap"      # a title, not a name
    literal = "---\nname: report-writer\ndescription: |\n  " + "x" * 1024 + "\n---\nStep 1."
    assert practice(loaded(literal)[1], "SK-01")["status"] == "met"            # the block's newline isn't counted
    for folder in ("report-writer-1.2.0", "report-writer@2", "Report-Writer"):
        path = f"/skills/{folder}/SKILL.md"
        found = practice(loading(("read_file", {"file_path": path}, skill_md()), rows=[OFFERED])[1], "SK-01")
        assert found["status"] == "met", folder


def test_skill_checks_leave_out_a_result_that_failed_and_a_read_that_starts_later():
    failed = practice(loaded("Error: no skill named report-writer.")[1], "SK-04")
    assert failed["status"] == "not-seen"                         # nothing was loaded
    path = "/skills/report-writer/references/api.md"
    ranged = loading(("read_file", {"file_path": path, "lines": "200-350"}, reference(150)), rows=[OFFERED])
    assert practice(ranged[1], "SK-05")["status"] == "not-seen"


def test_crafted_text_cannot_make_the_skill_and_prompt_checks_slow():
    """Every pattern the SK and SP checks run on text from a trace (a reference file, a SKILL.md, a catalog, a system
    prompt) reads it in time about linear in its length: no text built to make one backtrack takes long."""
    import time

    from sai_trace.practice_checks import prompt, skills

    n = 200_000
    texts = {"spaces inside a heading": "# a" + " " * 2_000 + "b",           # cubic for (.+?)\s*#*\s*$
             "spaces inside a list item": "- a" + " " * 20_000 + "b",        # quadratic for (.+?)\s*$
             "hashes and spaces": "# a" + " #" * (n // 2) + "b", "angle brackets": "<a " * (n // 3),
             "skill opens": "<skill>" * (n // 7), "skill names": "<skill><name>x" * (n // 14),
             "quotes": "'a" * (n // 2), "curly quotes": "\u2018a" * (n // 2), "fences": "---\n" * (n // 4),
             "colons": "1:" * (n // 2), "dates": "2026-01-05 " * (n // 11), "labels": "Rules:\n" * (n // 7),
             "capitals": "AAAA" * (n // 4), "bold": "**a" * (n // 3), "links": "- [a](#a)\n" * (n // 10),
             "numbered": "".join(f"{k:6d}\t# a{' ' * 40}b\n" for k in range(2_000)),
             "labelled times": "Current time: 09:14:03. " * (n // 24),
             "labelled dates": "Today is 2026-01-05 09:00. " * (n // 27)}
    reads = {"toc": lambda x: skills._has_toc(x.splitlines()), "catalog": skills._catalog,
             "frontmatter": skills._frontmatter, "unnumbered": skills._unnumbered,
             "person": lambda x: skills.PERSON.search(skills.QUOTED.sub(" ", x)), "trigger": skills.TRIGGER.search,
             "english": skills._english, "sections": prompt._sections,
             "timestamp": lambda x: [prompt._labelled(x, start, dated) for start, _, _, dated in prompt._stamps(x)]}
    slow = []
    for word in ("upload", "tmp", "temp", "sess", "sandbox", "v1."):              # a folder's name, 120,000 long
        path = f"/skills/{word * 20_000}!/SKILL.md"
        start = time.perf_counter()
        skills._folder(path)
        if time.perf_counter() - start > 0.25:
            slow.append(f"_folder on {word} x 20,000: {time.perf_counter() - start:.2f} s")
    for case, text in texts.items():
        for name, read in reads.items():
            start = time.perf_counter()
            read(text)
            took = time.perf_counter() - start
            if took > 0.25:
                slow.append(f"{name} on {case}: {took:.2f} s")
    assert not slow


def test_sk_body_size_is_not_sure_of_a_body_cut_before_the_model_saw_it():
    """M4: a body cut before the model saw it is longer than what was measured. It is not seen, unless the cut is
    known and the whole size settles it: the loaded lines and the characters cut (each one at most a line), and the
    estimate with the characters cut at the estimate's highest rate. A body over the line as loaded is a gap anyway."""
    unsure = "1 skill body loaded was cut before the model saw it, so whether the whole skill is under 500 lines and " \
             "5,000 tokens can't be told"
    for marker in ("[... truncated: 500 more characters]", "(truncated)"):     # too much to settle; an unknown amount
        found = practice(loaded(skill_md() + "\n\n" + marker)[1], "SK-04")
        assert found["status"] == "not-seen", marker
        assert found["measured"]["summary"] == unsure
    settled = practice(loaded(skill_md() + "\n\n[... truncated: 300 more characters]")[1], "SK-04")
    assert settled["status"] == "met"
    assert settled["measured"]["summary"] == (
        "the skill body loaded is 22 lines, about 246 tokens by estimate, and 300 characters were cut before the model "
        "saw it: whole, it is at most 322 lines and about 471 tokens, under 500 lines and 5,000 tokens")
    over = practice(loaded(skill_md(lines=600) + "\n\n[... truncated: 500 more characters]")[1], "SK-04")
    assert over["status"] == "gap"



# ---- fix round 1 --------------------------------------------------------------------------------------------------

def test_sk_frontmatter_compares_a_folder_only_in_the_agent_skills_layout():
    """A SKILL.md's folder is its skill's home only in the Agent Skills layout (a skills folder directly above it) or
    where a catalog's location gives it, and never when it is a harness's working, temporary, upload or session folder,
    or one named current or skill: there it says nothing of the skill's name."""
    for path in ("/mnt/skills/current/SKILL.md", "/workspace/skill/SKILL.md", "/tmp/tmpab12cd/SKILL.md",
                 "/tmp/skill-upload-1/SKILL.md", "/sandbox/sess-7/SKILL.md", "/skills/global/report-writer/SKILL.md",
                 "/srv/agent/bundle/SKILL.md",                  # not the layout
                 *(f"/mnt/skills/{folder}/SKILL.md" for folder in ("upload-3", "sess-7", "tmpab12cd", "sandbox-2",
                                                                    "v2.1", "latest"))):   # the layout, generic
        found = practice(loading(("read_file", {"file_path": path}, skill_md()), rows=[OFFERED])[1], "SK-01")
        assert found["status"] != "gap", path
        assert "matching its folder" not in found["measured"]["summary"], path
    home = "/home/user/.claude/skills/report-writer/SKILL.md"
    laid_out = loading(("read_file", {"file_path": home}, skill_md(name="report-builder")), rows=[OFFERED])
    assert practice(laid_out[1], "SK-01")["status"] == "gap"
    located = catalog(("report-builder", DESCRIBED, "/opt/agent/report-writer/SKILL.md"))
    assert practice(loaded("Loaded.", system=located)[1], "SK-01")["status"] == "gap"
    generic = catalog(("report-builder", DESCRIBED, "/opt/agent/current/SKILL.md"))
    assert practice(loaded("Loaded.", system=generic)[1], "SK-01")["status"] != "gap"


def test_sk_description_trigger_reads_the_descriptions_own_voice_not_its_examples():
    """A user's words quoted as an example (after like, such as, e.g. or for example) aren't the description
    speaking in the first person."""
    for said in ("Answers leave questions. Use when employees ask things like I have a question about leave.",
                 "Drafts replies to messages such as I am out of the office. Use when asked for a reply.",
                 "Writes memos for requests, e.g. I need a memo on travel. Use it for memos.",
                 "Handles complaints, for example I will cancel my order. Use when a customer complains."):
        assert practice(loaded(skill_md(description=said))[1], "SK-02")["status"] == "met", said
    speaking = "I can draft memos, such as a travel memo. Use when asked."
    own = practice(loaded(skill_md(description=speaking))[1], "SK-02")
    assert own["status"] == "gap"                              # the description itself still speaks as I
