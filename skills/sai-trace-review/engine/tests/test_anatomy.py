"""The agent's anatomy: sources and places, folders, commands, configuration, turns and their summaries."""

import json
import re

from sai_trace.anatomy import (
    action_of,
    classify,
    command_parts,
    config_of,
    configurations,
    folder_of,
)
from sai_trace.digest import digest_trace
from sai_trace.load import normalize
from sai_trace.tokens import get_tokenizer

from tests.traces import (
    AGENT_CONFIG,
    AGENT_TOOLS,
    BUILD,
    ESCAPED_RESULT,
    EVICTED_NOTE,
    SKILL_RESULT,
    TODO_STEP,
    agent_rows,
    agent_session_trace,
    agent_trace,
    build_trace,
    client_call,
    make_run,
    memo_turn,
    other_agent_trace,
    steps,
    tool,
)


def digest(raw: dict) -> dict:
    return digest_trace(normalize(raw, "agent", "agent.json"), get_tokenizer("chars"))


def anatomy(raw: dict | None = None) -> dict:
    return digest(raw or agent_trace())["agent"]


def one_turn(history_step: list[dict]) -> dict:
    """An agent whose history is one turn with the given step, then a current turn that just answers."""
    history = [{"role": "user", "content": "[Mon 2026-01-05 09:00] go"}, *history_step,
               {"role": "assistant", "content": "done"}]
    return anatomy(build_trace(agent_rows(history, "[Mon 2026-01-05 09:01] thanks", ["ok"])))


def test_sources_and_servers():
    config = config_of(normalize(agent_trace(), "agent", "agent.json"))
    mcp, client = config["mcp"], set(config["client_tools"])
    assert classify("mcp__kb__search", mcp, client) == ("mcp", "kb")
    assert classify("lookup", mcp, client) == ("mcp", "kb")
    expected = {"show_artifact": "client", "read_file": "files", "execute": "shell", "load_skill": "skills",
                "write_todos": "planning", "edit_memory": "memory", "task": "subagents", "make_link": "other"}
    for name, source in expected.items():
        assert classify(name, mcp, client) == (source, None), name


def test_mcp_name_split():
    assert classify("mcp__a__b__c", {}, set()) == ("mcp", "a")


def test_actions():
    cases = {("read_file", "files"): "read", ("ls", "files"): "list", ("glob", "files"): "list",
             ("grep", "files"): "search", ("write_file", "files"): "write", ("edit_file", "files"): "edit",
             ("execute", "shell"): "run", ("show_artifact", "client"): "send", ("write_todos", "planning"): "plan",
             ("make_link", "other"): "other", ("mcp__kb__search", "mcp"): "read", ("load_skill", "skills"): "read",
             ("edit_memory", "memory"): "write", ("search_memory", "memory"): "read", ("task", "subagents"): "run",
             ("make_link", "platform"): "other"}
    for (name, source), action in cases.items():
        assert action_of(name, source) == action, name


def test_folder_patterns():
    assert folder_of("/projects/6adb82532147f736e294b4ef/markdowns/a.md") == "/projects/{id}/markdowns"
    assert folder_of("/skills/global/report-writer/tools/x.py") == "/skills/global"
    assert folder_of("/skills/global/report-writer") == "/skills/global"
    assert folder_of("/tmp/payload.json") == "/tmp"
    assert folder_of("/large_tool_results/call_abc123", is_file=True) == "/large_tool_results"
    assert folder_of("/sessions/1f3e333d-3d47-4704-b1fa-e5cae20819b2/outputs/memo.docx") == "/sessions/{id}/outputs"
    assert folder_of("/home/jane/docs/a.txt") == "/home/{user}/docs"
    assert folder_of("/tmp/Hồ sơ/a.txt") == "/tmp/{name}"
    assert folder_of("/data/2026101012/x.csv") == "/data/{id}"
    for nothing in ("relative/path", "", "/", "C:\\temp\\a.txt"):
        assert folder_of(nothing) is None


def test_command_parts():
    parts = command_parts(BUILD)
    assert parts["programs"] == ["python3"]
    assert parts["scripts"] == ["build.py"]
    assert set(parts["folders"]) == {"/skills/global", "/tmp"}
    assert "Jane" not in json.dumps(parts)
    assert command_parts("python3 /tmp/fix_jane.py")["scripts"] == ["a script in /tmp"]
    assert command_parts("sudo FOO=1 ls /skills | head -3")["programs"] == ["ls", "head"]
    assert command_parts("echo 'unbalanced") == {"programs": ["echo"], "scripts": [], "folders": []}
    assert command_parts("") == {"programs": [], "scripts": [], "folders": []}


def test_setting_values():
    config = config_of(normalize(agent_trace(), "agent", "agent.json"))
    assert config["sandbox"] == [["engine", "box"], ["pool.prewarm", True], ["pool.size", 4], ["host", "(text)"],
                                 ["timeout", 30]]
    assert config["skills_offered"] == ["report-writer", "notes"]
    assert config["subagents"] == 0
    assert config["client_tools"] == ["show_artifact"]


def test_hooks_in_order():
    config = config_of(normalize(agent_trace(), "agent", "agent.json"))
    assert config["hooks"] == {"before_agent": ["PatchToolCallsMiddleware"],
                               "after_model": ["LastMiddleware", "TodoListMiddleware"],
                               "after_agent": ["LastMiddleware"]}


def test_turn_steps_and_calls():
    turns = anatomy()["turns"]
    assert [t["index"] for t in turns] == [1, 2]
    first = turns[0]["steps"]
    names = [[c["tool"] for c in s["calls"]] for s in first]
    assert names[0] == ["load_skill"] and names[2] == ["mcp__kb__search", "mcp__kb__get_content"]
    assert names[-1] == [] and first[-1]["text_chars"] == len("The memo is ready.")
    search, get = first[2]["calls"]
    assert (search["source"], search["place"], search["action"], search["escaped"]) == ("mcp", "mcp:kb", "read", True)
    assert get["evicted"] and get["evicted_to"] == "/large_tool_results" and get["read_back"]
    assert all(c["dur_s"] is None for s in first for c in s["calls"])
    second = turns[1]["steps"]
    todo = second[0]["calls"][0]
    assert (todo["tool"], todo["place"], todo["dur_s"]) == ("write_todos", "planning", 0.25)
    assert second[-1]["calls"] == [] and second[-1]["text_chars"] == len("You're welcome.")


def test_places_and_files():
    a = anatomy()
    places, files = a["places"], a["files"]
    assert places["mcp:kb"]["calls"] == 2
    assert places["mcp:kb"]["in_chars"] == len(ESCAPED_RESULT) + len(EVICTED_NOTE)
    assert files["/tmp"] == {"read": 0, "write": 1, "edit": 1, "list": 0, "search": 0, "run": 6, "other": 0,
                             "evicted": 0, "read_back": 0}
    assert (files["/large_tool_results"]["read"], files["/large_tool_results"]["evicted"],
            files["/large_tool_results"]["read_back"]) == (1, 1, 1)
    assert files["/sessions/{id}/outputs"]["other"] == 1
    assert files["/projects/{id}/uploads"]["read"] == 1
    assert (files["/skills/global"]["list"], files["/skills/global"]["run"]) == (1, 5)
    assert places["files:/tmp"]["calls"] == 2 and places["files:/tmp"]["errors"] == 1
    assert places["shell"]["calls"] == 6
    assert places["other"]["tools"] == {"make_link": 1}
    assert places["client"]["actions"] == {"send": 1}
    assert places["planning"]["turns"] == [2]


def test_skills_and_shell():
    a = anatomy()
    skills = a["skills"]
    assert skills["offered"] == ["report-writer", "notes"]
    writer = skills["seen"]["report-writer"]
    assert writer["loaded"] == {"chars": len(SKILL_RESULT), "cut": 500}
    assert (writer["scripts_run"], writer["imported"]) == (5, False)
    assert skills["seen"]["notes"]["imported"] is True
    shell = a["shell"]
    assert (shell["calls"], shell["errors"]) == (6, 0)
    assert shell["programs"] == {"python3": 6}
    assert shell["scripts"] == {"build.py": 5, "a script in /tmp": 1}


def test_servers_and_idle_tools():
    a = anatomy()
    kb = a["servers"]["kb"]
    assert set(kb["tools"]) == {"mcp__kb__search", "mcp__kb__get_content", "lookup"}
    assert (kb["calls"], kb["escaped"], kb["evicted"], kb["idle"]) == (2, 1, 1, ["lookup"])
    assert a["servers"]["web"]["idle"] == ["mcp__web__search"]
    idle = {t["name"] for t in a["tools"] if t["offered"] and not t["calls"]}
    assert {"render_chart", "show_weather", "show_widget", "run_workflow", "current_agent_state", "grep",
            "lookup", "mcp__web__search"} <= idle
    row = next(t for t in a["tools"] if t["name"] == "mcp__kb__get_content")
    assert (row["params"], row["source"], row["server"]) == (["doc_id*"], "mcp", "kb")


def test_results_without_call_ids_pair_in_order():
    a = one_turn([{"role": "assistant", "content": "", "tool_calls": [
                      {"type": "function", "function": {"name": "ls", "arguments": '{"path": "/tmp"}'}},
                      {"type": "function", "function": {"name": "read_file", "arguments": '{"file_path": "/tmp/a"}'}}]},
                  {"role": "tool", "name": "read_file", "content": "abc"},
                  {"role": "tool", "name": "ls", "content": "a.txt"}])
    calls = a["turns"][0]["steps"][0]["calls"]
    assert [(c["tool"], c["result_chars"]) for c in calls] == [("ls", 5), ("read_file", 3)]
    assert a["places"]["files:/tmp"]["calls"] == 2


def test_odd_arguments_are_skipped():
    odd = [{"id": f"x{i}", "type": "function", "function": {"name": name, "arguments": args}}
           for i, (name, args) in enumerate([("read_file", "not json"), ("execute", "[1, 2]"), ("write_file", "")])]
    a = one_turn([{"role": "assistant", "content": "", "tool_calls": odd},
                  *[{"role": "tool", "tool_call_id": f"x{i}", "content": "ok"} for i in range(3)]])
    calls = a["turns"][0]["steps"][0]["calls"]
    assert [c["folder"] for c in calls] == [None, None, None]
    assert a["places"]["files"]["calls"] == 2
    assert (a["shell"]["calls"], a["shell"]["programs"]) == (1, {})


def test_digest_carries_the_anatomy():
    d = digest(agent_trace())
    assert re.fullmatch(r"[0-9a-f]{12}", d["session_key"])
    assert d["agent"]["config"]["models"] == ["vendor/model-x"]
    assert ["temperature", 1] in d["agent"]["config"]["sampling"]
    assert d["agent"]["offered"] == sorted(t["function"]["name"] for t in AGENT_TOOLS)


def test_no_file_name_or_argument_in_the_anatomy():
    a = anatomy()
    for row in a["tools"]:
        row.pop("description", None)
    text = json.dumps(a, ensure_ascii=False)
    for held in ("jane.doe@example.com", "Jane Roe", "memo.docx", "fix_jane", "payload.json",
                 "sandbox.internal.example.com", "Bad Name With Spaces"):
        assert held not in text, held


def batch() -> list[dict]:
    """The agent, the same session one turn later, and a differently set-up agent, digested."""
    return [digest_trace(normalize(raw, label, f"{label}.json"), get_tokenizer("chars"))
            for label, raw in (("agent", agent_trace()), ("session", agent_session_trace()),
                               ("other", other_agent_trace()))]


def test_configurations_group_by_tool_set():
    traces = batch()
    agents = configurations(traces)
    assert [a["key"] for a in agents] == ["agent-1", "agent-2"]
    assert [a["traces"] for a in agents] == [["agent", "session"], ["other"]]
    assert agents[0]["differs"] == {"added": [], "missing": []}
    assert agents[1]["differs"] == {"added": ["mcp__ocr__read"], "missing": ["mcp__web__search"]}
    assert [t["agent_key"] for t in traces] == ["agent-1", "agent-1", "agent-2"]


def test_distinct_turns_prefer_timed_copies():
    agents = configurations(batch())
    assert [(t["trace"], t["turn"]) for t in agents[0]["turns"]] == [("session", 1), ("agent", 2), ("session", 3)]
    assert [t["steps"] for t in agents[0]["turns"]][1:] == [2, 2]


def test_repeated_message_stays_two_turns():
    history = [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "a"},
               {"role": "user", "content": "ok"}, {"role": "assistant", "content": "b"}]
    raw = build_trace(agent_rows(history, "[Mon 2026-01-05 09:01] thanks", ["fine"]))
    keys = [t["key"] for t in anatomy(raw)["turns"]]
    assert len(set(keys)) == 3 and "#1" in keys[1] and "#" not in keys[0]
    traces = [digest_trace(normalize(raw, "solo", "solo.json"), get_tokenizer("chars"))]
    assert len(configurations(traces)[0]["turns"]) == 3


def test_configuration_sums_distinct_turns():
    first = configurations(batch())[0]
    assert first["places"]["mcp:kb"]["calls"] == 3          # turn 1's two calls once, and turn 3's search
    assert first["shell"]["calls"] == 6
    assert first["config"]["models"] == ["vendor/model-x"]


def test_anatomy_flags(clean_trace):
    flags = {f["code"]: f for f in digest(agent_trace())["flags"]}
    assert {"idle-tools", "repeated-tool-calls"} <= set(flags)
    assert flags["idle-tools"]["severity"] == "low" and flags["repeated-tool-calls"]["severity"] == "medium"
    assert "execute called 6 times in turn 1" in flags["repeated-tool-calls"]["summary"]
    clean = {f["code"] for f in digest(clean_trace)["flags"]}
    assert not {"idle-tools", "repeated-tool-calls"} & clean


def test_digest_md_has_the_anatomy(tmp_path):
    run = make_run(tmp_path, {"agent": agent_trace(), "session": agent_session_trace(), "other": other_agent_trace()})
    md = (run / "digest.md").read_text()
    digest_json = json.loads((run / "digest.json").read_text())
    assert md.count("### Agent anatomy") == 3 and "## Agent configurations" in md
    assert "execute→shell ×6" in md
    assert "adds mcp__ocr__read; lacks mcp__web__search" in md
    assert [a["key"] for a in digest_json["aggregate"]["agents"]] == ["agent-1", "agent-2"]
    assert [t["agent_key"] for t in digest_json["traces"]] == ["agent-1", "agent-1", "agent-2"]
    for held in ("Jane Roe", "jane.doe@example.com", "fix_jane"):
        assert held not in md, held


def test_a_configured_tool_with_a_prefixed_twin_stays_built_in():
    """A configuration lists {server: kb, tool: execute}, but that MCP tool is offered as mcp__kb__execute: the bare
    execute is the sandbox's shell (seen on a real export)."""
    import copy

    config = copy.deepcopy(AGENT_CONFIG)
    config["args"][1]["payload"]["selected_tools"].append({"kind": "mcp", "server": "kb", "tool": "execute"})
    tools = [*AGENT_TOOLS, tool("mcp__kb__execute", {"action": {}})]
    a = anatomy(build_trace(agent_rows([], "[Mon 2026-01-05 09:00] go", ["ok"], tools=tools, config=config)))
    rows = {t["name"]: t for t in a["tools"]}
    assert (rows["execute"]["source"], rows["execute"]["server"]) == ("shell", None)
    assert (rows["mcp__kb__execute"]["source"], rows["mcp__kb__execute"]["server"]) == ("mcp", "kb")
    assert "execute" not in a["servers"]["kb"]["tools"]


def test_command_parts_respect_quotes():
    parts = command_parts("python3 -c \"import json; print([f['id'] for f in x])\" | head -5")
    assert parts["programs"] == ["python3", "head"]
    parts = command_parts('echo "a; Jane Roe" && ls /tmp 2>/dev/null')
    assert parts["programs"] == ["echo", "ls"] and "Jane" not in json.dumps(parts)
    assert command_parts("'[print(x)' ; ls")["programs"] == ["ls"]          # a first word that isn't a program
    assert command_parts("python3 /skills/x/tools/a.py 2>&1 | head -50 &> /dev/null")["programs"] == ["python3", "head"]


def test_sandbox_settings_take_the_fullest_mapping():
    import copy

    config = copy.deepcopy(AGENT_CONFIG)
    config["args"].insert(0, {"plan": {"nodes": [{"sandbox": {"spawn_policy": "pool"}}]}})
    a = anatomy(build_trace(agent_rows([], "[Mon 2026-01-05 09:00] go", ["ok"], config=config)))
    assert ["engine", "box"] in a["config"]["sandbox"] and ["spawn_policy", "pool"] not in a["config"]["sandbox"]



# ---- the whole-change review's fixes -----------------------------------------------------------------------------

def test_labels_from_config_are_vetted():
    import copy

    config = copy.deepcopy(AGENT_CONFIG)
    payload = config["args"][1]["payload"]
    payload["skills"]["skillName"] += ["jane.doe@example.com", "https://host.example.com/x", "Nguyễn", "12345678901"]
    payload["selected_tools"].append({"kind": "mcp", "server": "https://mcp.example.com/kb", "tool": "lookup2"})
    config["args"][1]["advances"]["sandbox"]["volumes"] = {"/home/jane.doe/work": "rw"}
    history = [{"role": "user", "content": "[Mon 2026-01-05 09:00] go"},
               *steps([("load_skill", {"name": "Jane Roe private notes"}, "notes")], [("lookup2", {"q": "x"}, "y")]),
               {"role": "assistant", "content": "done"}]
    raw = build_trace(agent_rows(history, "[Mon 2026-01-05 09:01] thanks", ["ok"],
                                 tools=[*AGENT_TOOLS, tool("lookup2", {"q": {}})], config=config))
    a = anatomy(raw)
    for row in a["tools"]:
        row.pop("description", None)
    text = json.dumps(a, ensure_ascii=False)
    for held in ("jane.doe", "host.example.com", "mcp.example.com", "Nguyễn", "12345678901", "Jane Roe"):
        assert held not in text, held
    assert "report-writer" in a["skills"]["offered"]


def test_distinct_turns_survive_trimmed_histories():
    """Two traces of one session whose histories start at different turns: the two "ok" turns stay two."""
    first = build_trace(agent_rows([{"role": "user", "content": "ok"},
                                    *steps([("read_file", {"file_path": "/tmp/a.txt"}, "a")]),
                                    {"role": "assistant", "content": "done"}], "next", ["fine"]), trace_id="t-a")
    second = build_trace(agent_rows([{"role": "user", "content": "next"}, {"role": "assistant", "content": "fine"},
                                     {"role": "user", "content": "ok"},
                                     *steps([("write_file", {"file_path": "/tmp/b.txt"}, "b")], prefix="w"),
                                     {"role": "assistant", "content": "done"}], "bye", ["bye!"]), trace_id="t-b")
    traces = [digest_trace(normalize(raw, label, f"{label}.json"), get_tokenizer("chars"))
              for label, raw in (("a", first), ("b", second))]
    agent = configurations(traces)[0]
    assert agent["places"]["files:/tmp"]["actions"] == {"read": 1, "write": 1}
    assert len(agent["turns"]) == 4


def test_multi_line_commands():
    parts = command_parts("cd /skills/global/report-writer\npython3 tools/build.py --name 'Jane Roe'")
    assert (parts["programs"], parts["scripts"]) == (["python3"], ["build.py"])
    assert command_parts("ls /a\ncat /b\npython3 /tmp/x.py")["programs"] == ["ls", "cat", "python3"]
    heredoc = command_parts("cat > /tmp/p.json <<'EOF'\nJane Roe\nEOF\npython3 /tmp/x.py")
    assert heredoc["programs"] == ["cat", "python3"] and "Jane" not in json.dumps(heredoc)


def test_a_trailing_call_keeps_the_answer():
    rows = agent_rows(memo_turn(), "[Mon 2026-01-05 09:05] thanks", [TODO_STEP, "You're welcome."])
    title = client_call([{"role": "user", "content": "Title this chat"}], {"role": "assistant", "content": "Memo"},
                        50, 0, 3, 0.1)
    rows.append(("gen-title-0001", "graph-chain-001", "GENERATION", "OpenAI-generation", 38.5, 38.9, title))
    turns = anatomy(build_trace(rows))["turns"]
    assert turns[-1]["steps"][-1] == {"n": 2, "calls": [], "text_chars": len("You're welcome.")}
