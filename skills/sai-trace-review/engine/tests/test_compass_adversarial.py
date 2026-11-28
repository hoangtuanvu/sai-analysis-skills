"""The security review's adversarial export (compass_adversarial.py): every planted leak ends masked, or the build refuses.
37 of the 43 markers survived into traces.jsonl before the egress layer, with "secret x0" printed and the gate passing. Each
marker is its own test here, so a regression names the leak. Then what the masking must not break: ids that recur are one
pseudonym, a call's arguments are the same tokens in the call and in the TOOL span, JSON strings stay JSON."""

import json
import re
from pathlib import Path

import pytest

from sai_trace.compass_input import build
from tests.compass_adversarial import HIDE, MARKERS, SID, UID, adversarial_trace
from tests.compass_data import PLACEHOLDER, tiny, write_json
from tests.test_compass_input import KEY, NOW, bundle_text, cli, lines

PSEUDONYM = re.compile(r"(?:session|user|email|phone|number|secret|name|file)-[a-z]{12,54}")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("adversarial")
    path = write_json(folder / "in", "adv.json", [adversarial_trace()])
    out = folder / "bundle"
    build([path], out, hide=HIDE, key=KEY, now=NOW)
    return out


@pytest.mark.parametrize("label, marker", MARKERS, ids=[label.split()[0] for label, _ in MARKERS])
def test_a_planted_leak_does_not_survive_in_the_bundle(bundle, label, marker):
    assert marker not in bundle_text(bundle), label


def test_the_leaks_are_in_the_export_to_begin_with(tmp_path):
    """A marker that was never planted proves nothing: every one is in the raw export."""
    raw = json.dumps([adversarial_trace()], ensure_ascii=False)
    absent = [label for label, marker in MARKERS if marker not in raw and marker.replace("\\u00a0", " ") not in raw]
    assert absent == []


def test_an_id_that_recurs_is_one_pseudonym_wherever_it_is_written(bundle):
    """The userId and the sessionId are replaced where they recur (message text, tags, metadata under OTel keys,
    modelParameters, observation- and score-level fields), by the same pseudonym as the field itself."""
    (body,) = lines(bundle)
    text = bundle_text(bundle)
    assert set(re.findall(r"session-[a-z]{12,54}", text)) == {body["sessionId"]}
    end_user = body["observations"][1]["modelParameters"]["user"]               # OpenAI's `user` parameter: a second user id
    assert end_user != body["userId"] and set(re.findall(r"user-[a-z]{12,54}", text)) == {body["userId"], end_user}
    assert body["metadata"]["user.id"] == body["metadata"]["enduser.id"] == body["userId"]
    assert body["metadata"]["session.id"] == body["sessionId"] and body["scores"][0]["sessionId"] == body["sessionId"]
    assert body["tags"][1] == f"user:{body['userId']}"
    first = body["observations"][0]
    assert first["userId"] == body["userId"] and first["sessionId"] == body["sessionId"]
    assert body["observations"][1]["modelParameters"]["metadata"]["user_id"] == body["userId"]


def test_ids_still_link_the_trace_after_masking(bundle):
    (body,) = lines(bundle)
    first, gen, tool = body["observations"]
    assert first["id"] != "u0912345679" and gen["parentObservationId"] == first["id"] == tool["parentObservationId"]
    assert body["id"] != "lead-0912345678-v2" and body["scores"][0]["traceId"] == body["id"]
    assert all(o["traceId"] == body["id"] for o in body["observations"])
    assert gen["output"]["content"].startswith("Thanks ")


def test_the_arguments_of_a_call_are_the_same_tokens_in_the_call_and_in_the_tool_span(bundle):
    (body,) = lines(bundle)
    gen, tool = body["observations"][1], body["observations"][2]
    call = next(m for m in gen["input"]["messages"] if m.get("tool_calls"))["tool_calls"][0]
    from_call = json.loads(call["function"]["arguments"])
    from_tool = tool["input"]
    assert from_call["customer_name"] == from_tool["customer_name"] and PSEUDONYM.fullmatch(from_tool["customer_name"])
    name_keys = [k for k in from_call if k not in ("customer_name", "phone", "note")]
    assert len(name_keys) == 1 and PSEUDONYM.fullmatch(name_keys[0]) and name_keys[0] in from_tool
    assert not PLACEHOLDER.fullmatch(from_call["customer_name"]) and not PLACEHOLDER.fullmatch(from_call["phone"])
    assert isinstance(from_tool["phone"], int) and len(str(from_tool["phone"])) == 8       # an integer stays one


def test_json_strings_stay_json_and_the_tool_result_keeps_its_keys(bundle):
    (body,) = lines(bundle)
    result = json.loads(body["observations"][1]["input"]["messages"][3]["content"])
    kept = {"access_token", "client_secret", "refresh_token", "url", "hdr", "auth", "hf", "gl", "env", "db", "deep"}
    assert kept <= set(result)
    assert result["db"].startswith("postgres://") and result["db"].endswith("@db.internal.example.test:5432/app")
    assert result["url"].startswith("https://files.example.test/doc.pdf?token=")


def test_media_becomes_a_placeholder_that_carries_the_sha256(bundle):
    (body,) = lines(bundle)
    parts = body["observations"][0]["input"][0]["content"]
    image, audio, file = parts[1], parts[2], parts[3]
    assert re.fullmatch(r"\[media sha256:[0-9a-f]{16} \d+ chars\]", image["image_url"]["url"])
    assert re.fullmatch(r"\[media sha256:[0-9a-f]{16} \d+ chars\]", audio["input_audio"]["data"])
    assert audio["input_audio"]["format"] == "wav" and file["file"]["file_data"].startswith("[media sha256:")
    assert PSEUDONYM.sub("", file["file"]["filename"]).endswith(".jpg")            # a file's name keeps its extension only


def test_the_trace_the_reviewers_export_goes_through_the_command_line_with_no_name_in_the_output(tmp_path):
    path = write_json(tmp_path / "in", "adv.json", [adversarial_trace()])
    hide = [arg for name in HIDE for arg in ("--hide", name)]
    done = cli("compass-input", path, "--out", tmp_path / "bundle", *hide)
    assert done.returncode == 0, done.stderr
    shown = done.stdout + done.stderr
    assert not [name for name in HIDE if name in shown] and UID not in shown and SID not in shown
    assert "secret ×0" not in shown and "name ×0" not in shown


def test_an_id_learned_from_a_later_trace_is_masked_in_an_earlier_one(tmp_path):
    """The first trace names a user the second one carries as its userId: the id is looked for in every trace's text,
    whatever the order the traces were read in."""
    mentions = tiny("trace-aaaa", session="s-one", text=f"please call {UID} back, and ask about {SID}")
    owner = tiny("trace-bbbb", session=SID)
    owner["userId"] = UID
    path = write_json(tmp_path / "in", "two.json", [mentions, owner])
    build([path], tmp_path / "bundle", key=KEY, now=NOW)
    text = bundle_text(tmp_path / "bundle")
    first, second = lines(tmp_path / "bundle")
    assert UID not in text and SID not in text
    assert second["userId"] in first["observations"][1]["input"]["messages"][0]["content"]
    assert second["sessionId"] in first["observations"][1]["input"]["messages"][0]["content"]


def test_a_user_and_a_session_kept_as_nested_objects_in_metadata_are_one_pseudonym_with_the_text(tmp_path):
    """OpenTelemetry-style clients write `{"user": {"id": ...}}`, not `user.id`: the id is learned from it, replaced where
    it sits, and replaced in text by the same pseudonym (the masker and the gate agree on where ids are)."""
    raw = tiny("trace-0001", "s1", text=f"please call {UID} about {SID}")
    raw["metadata"] = {"user": {"id": UID, "plan": "gold"}, "session": {"id": SID}, "langfuse.user": {"id": UID}}
    build([write_json(tmp_path / "in", "t.json", [raw])], tmp_path / "bundle", key=KEY, now=NOW)
    (body,) = lines(tmp_path / "bundle")
    text = bundle_text(tmp_path / "bundle")
    assert UID not in text and SID not in text
    user, session = body["metadata"]["user"]["id"], body["metadata"]["session"]["id"]
    assert PSEUDONYM.fullmatch(user) and user.startswith("user-") and session.startswith("session-")
    assert body["metadata"]["user"]["plan"] == "gold" and body["metadata"]["langfuse.user"]["id"] == user
    said = body["observations"][1]["input"]["messages"][0]["content"]
    assert user in said and session in said
