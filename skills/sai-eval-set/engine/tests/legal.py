"""Synthetic traces of a made-up legal assistant, built in code.

The assistant has a search tool that returns provision ids, a provision reader, web search and a drafting tool, in
OpenAI and LangChain message shapes. The laws are fictional (…/2099). The personal data planted in some traces (PLANTED)
is made up too: tests check that no value of it survives masking.
"""

import re

from tests.traces import build_trace, call, client_call

PLANTED = {"name": "Nguyễn Văn Thử", "phone": "0912345678", "cccd": "001099012345", "plate": "29A-123.45",
           "address": "số 12 ngõ 34 phố Huế"}
ESCAPED = re.compile(r"\\+u([0-9a-fA-F]{4})")
SEARCH = "mcp__law__search"
GET = "mcp__law__get_provision"
WEB = "web_search"
DRAFT = "draft_document"
SEARCH_RESULT = ("31/2099/QH99#d7.k1@2099-01-01: Thời hạn cấp đổi là 15 ngày làm việc.\n"
                 "05/2090/QH90#d7@2090-07-01: (hết hiệu lực)")
ID_PATTERN = r"[^\s:#]+#[^\s:@]+@\d{4}-\d{2}-\d{2}"
# What a harness puts before the user's stamped words: the documents the user selected in a project, or attached.
CONTEXT_BLOCK = ('<context>\nproject_id: 0123456789abcdef01234567\nselected_documents:\n'
                 '  - name: "Kết luận số 01 năm 2099.pdf"\n    source_original_file: "/projects/0123/ket-luan.pdf"\n'
                 '    source_markdown_file: "/projects/0123/ket-luan.md"\n'
                 'Ghi chú: file markdown chỉ được dùng để lấy nội dung.\n</context>\n\n')
ATTACHED_BLOCK = ('[media attached: 1 files]\n[media attached 1/1]\nfile_name: bao-cao-2099.docx\n'
                  'upload_original_file: /projects/chat/sessions/0123/bao-cao.docx\n'
                  'upload_markdown_file: /projects/chat/sessions/0123/bao-cao.md\n')


def leaked(text: str) -> list[str]:
    """The planted values in `text`, read with its escaped letters (written once or more: a JSON string of JSON) as the
    letters they stand for: a client JSON-encodes tool arguments so."""
    letters = ESCAPED.sub(lambda m: chr(int(m.group(1), 16)), text)
    return [value for value in PLANTED.values() if value in letters]


def legal_trace(*, trace_id: str, user: str, answer: str, session: str = "session-a", history=(), tools=(),
                stamp: bool = True, level: str | None = None) -> dict:
    """One turn of the assistant, as an OpenAI-style client traces it.

    `history` holds the earlier (user, assistant) pairs, which every model call sends again. `tools` holds the turn's
    (name, args, result) calls, one model call each, and the last call answers.
    """
    messages = [{"role": "system", "content": "Bạn là trợ lý pháp lý."}]
    for i, (asked, answered) in enumerate(history, 1):
        messages += [{"role": "user", "content": f"[Mon 2099-06-01 09:{i:02d}] {asked}"},
                     {"role": "assistant", "content": answered}]
    messages.append({"role": "user", "content": f"[Mon 2099-06-01 10:00] {user}" if stamp else user})
    rows = [("root-0001", None, "SPAN", "legal-agent", 0.0, 30.0, {"level": level} if level else {})]
    t = 0.1
    for i, (name, args, result) in enumerate(tools, 1):
        out = {"role": "assistant", "content": "", "tool_calls": [call(name, args, f"c{i}")]}
        rows.append((f"gen-{i:04d}", "root-0001", "GENERATION", "chat", t, t + 1.0,
                     client_call(list(messages), out, 1000 * i, 0, 20, 0.2)))
        messages += [out, {"role": "tool", "tool_call_id": f"c{i}", "content": result}]
        t += 1.1
    final = {"role": "assistant", "content": answer}
    rows.append(("gen-final", "root-0001", "GENERATION", "chat", t, t + 1.0,
                 client_call(list(messages), final, 5000, 0, 50, 0.3)))
    return build_trace(rows, trace_id=trace_id, user_input=user, sessionId=session, userId="user-planted-0001")


FILE_TOOLS = ("read_file", "write_file", "edit_file", "execute", "write_todos", "show_artifact", "generate_shared_link")


def file_agent_trace(*, trace_id: str, session: str, user: str, answer: str, reads=(), history=(), stamp: bool = True,
                     tools=()) -> dict:
    """A turn of an agent whose harness reads its sources as files: each (path, text) of `reads` is a read_file call,
    then `tools` holds the turn's other (name, args, result) calls."""
    calls = [("read_file", {"file_path": path}, text) for path, text in reads] + list(tools)
    return legal_trace(trace_id=trace_id, session=session, user=user, answer=answer, history=history, tools=calls,
                       stamp=stamp)


def anthropic_trace(*, trace_id: str, user: str, answer: str, search_result: str) -> dict:
    """A turn traced in Anthropic's message shape: the model's tool_use block, then a user message holding only the
    tool_result block, then the answer in a text block."""
    asked = {"role": "user", "content": [{"type": "text", "text": user}]}
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": SEARCH, "input": {"q": user}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": search_result}]}
    final = {"role": "assistant", "content": [{"type": "text", "text": answer}]}
    rows = [("root-0001", None, "SPAN", "legal-agent", 0.0, 3.0, {}),
            ("gen-a-0001", "root-0001", "GENERATION", "messages", 0.1, 1.0,
             {"model": "vendor/model-x", "input": {"messages": [asked]}, "output": use}),
            ("gen-a-0002", "root-0001", "GENERATION", "messages", 1.1, 2.0,
             {"model": "vendor/model-x", "input": {"messages": [asked, use, result]}, "output": final})]
    return build_trace(rows, trace_id=trace_id, user_input=user, sessionId="session-anthropic")


def langchain_trace(*, trace_id: str, user: str, answer: str, history=()) -> dict:
    """One turn whose model call reads LangChain messages ({"type": "human" | "ai", ...}) and answers with one."""
    messages = [{"type": "system", "content": "Bạn là trợ lý pháp lý."}]
    for asked, answered in history:
        messages += [{"type": "human", "content": asked}, {"type": "ai", "content": answered}]
    messages.append({"type": "human", "content": [{"type": "text", "text": user}]})
    fields = {"model": "vendor/model-x", "input": messages, "output": {"type": "ai", "content": answer}}
    rows = [("root-0001", None, "SPAN", "legal-agent", 0.0, 5.0, {}),
            ("gen-lc-0001", "root-0001", "GENERATION", "ChatModel", 0.1, 4.0, fields)]
    return build_trace(rows, trace_id=trace_id, sessionId="session-lc")


def no_user_trace(trace_id: str = "trace-summary-0001") -> dict:
    """A background call: the harness summarises a conversation, with no user message."""
    fields = {"model": "vendor/model-x", "input": {"messages": [{"role": "system", "content": "Tóm tắt hội thoại."}]},
              "output": {"role": "assistant", "content": "Tóm tắt."}}
    rows = [("root-0001", None, "SPAN", "summarise", 0.0, 1.0, {}),
            ("gen-sum-0001", "root-0001", "GENERATION", "chat", 0.1, 0.9, fields)]
    trace = build_trace(rows, trace_id=trace_id, sessionId="session-a")
    trace["input"] = {"messages": fields["input"]["messages"]}           # a root run's input: the call's own prompt
    return trace
