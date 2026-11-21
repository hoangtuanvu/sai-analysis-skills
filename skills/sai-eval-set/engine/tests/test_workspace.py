"""The workspace: what init makes and refuses, how sources are pinned and engine-written files recorded, and the status
table that says which versions of a law are in force when."""

import hashlib
import json
import subprocess
from datetime import date

import pytest
from sai_evalset.packs import Ref
from sai_evalset.refusals import Refusal
from sai_evalset.status import in_force, load_status
from sai_evalset.workspace import Workspace, dumps_json

TODAY = date(2099, 6, 1)
STATUS = ("id,version_from,effective_from,effective_to,status,replaced_by\n"
          "31/2099/QH99,2099-01-01,2099-01-01,,in_force,\n"
          "05/2090/QH90,2090-01-01,2090-07-01,2095-01-01,repealed,31/2099/QH99\n"
          "31/2099/QH99#d7,2099-03-01,2099-03-01,,amended,\n")


def make(tmp_path, name="set"):
    return Workspace.create(tmp_path / name, pack="vn-legal", label="Synthetic", seed=7, today=TODAY)


def refused(key, call):
    with pytest.raises(Refusal) as caught:
        call()
    assert caught.value.key == key
    return str(caught.value)


def test_create_refuses(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a").write_text("a")
    refused("folder-not-empty", lambda: make(tmp_path, "full"))
    refused("unknown-pack", lambda: Workspace.create(tmp_path / "p", pack="medical", label="x", seed=7, today=TODAY))
    refused("name-personal", lambda: make(tmp_path, "s_0912345678"))
    refused("label", lambda: Workspace.create(tmp_path / "l", pack="vn-legal", label="", seed=7, today=TODAY))
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    refused("folder-tracked", lambda: make(tmp_path / "repo", "set"))
    refused("not-a-set", lambda: Workspace.open(tmp_path / "nothing"))


def test_add_source_same_bytes_is_not_new(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.json"
    entry, new = ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    assert new and entry["id"] == "S1" and entry["added"] == "2099-06-01" and entry["name"] == "a.json"
    again, new_again = ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    assert not new_again and again["id"] == "S1" and len(ws.data["sources"]) == 1


def test_add_source_changed_bytes_refused(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.json"
    ws.add_source(path, kind="traces", sha256="ab" * 32, size=2)
    message = refused("source-changed", lambda: ws.add_source(path, kind="traces", sha256="cd" * 32, size=2))
    assert "export it to a new file" in message


def test_read_source_refuses_changed_bytes(tmp_path):
    ws = make(tmp_path)
    path = tmp_path / "a.txt"
    path.write_bytes(b"one")
    ws.add_source(path, kind="lists", sha256=hashlib.sha256(b"one").hexdigest(), size=3)
    assert ws.read_source("S1") == b"one"
    path.write_bytes(b"two")
    refused("source-changed", lambda: ws.read_source("S1"))


def test_write_derived_and_changed_derived(tmp_path):
    ws = make(tmp_path)
    ws.write_derived("candidates/mined.jsonl", b'{"a": 1}\n')
    assert ws.changed_derived() == []
    (ws.root / "candidates" / "mined.jsonl").write_bytes(b"edited\n")
    assert ws.changed_derived() == ["candidates/mined.jsonl"]


def test_save_is_atomic_and_deterministic(tmp_path):
    ws = make(tmp_path)
    first = (ws.root / "set.json").read_bytes()
    ws.save()
    assert (ws.root / "set.json").read_bytes() == first and not list(ws.root.glob("*.tmp"))
    assert Workspace.open(ws.root).data == ws.data


def test_open_refuses_another_schema(tmp_path):
    ws = make(tmp_path)
    data = json.loads((ws.root / "set.json").read_text(encoding="utf-8"))
    data["schema"] = 2
    (ws.root / "set.json").write_bytes(dumps_json(data))
    refused("set-schema", lambda: Workspace.open(ws.root))


def test_masker_hides_the_names_privacy_yaml_lists(tmp_path):
    ws = make(tmp_path)
    (ws.root / "privacy.yaml").write_text("hide: [Lan Anh]\n", encoding="utf-8")
    assert ws.masker().mask("chị Lan Anh hỏi") == "chị <name> hỏi"


def test_unreadable_privacy_yaml_is_refused_not_skipped(tmp_path):
    ws = make(tmp_path)
    (ws.root / "privacy.yaml").write_text("hide: Lan Anh\n", encoding="utf-8")
    message = refused("bad-input", lambda: ws.masker())
    assert "hide is a list of names" in message


def test_in_force(tmp_path):
    ws = make(tmp_path)
    (ws.root / "inputs" / "status.csv").write_text(STATUS, encoding="utf-8")
    status = load_status(ws)
    assert in_force(status, Ref("31/2099/QH99", "d5"), date(2099, 6, 1)) is True       # the document's row
    assert in_force(status, Ref("05/2090/QH90", "d7"), date(2099, 6, 1)) is False      # repealed in 2095
    assert in_force(status, Ref("05/2090/QH90"), date(2094, 6, 1)) is True
    assert in_force(status, Ref("31/2099/QH99", "d7.k1"), date(2099, 2, 1)) is False   # its article's row: from March
    assert in_force(status, Ref("77/2099/QH99"), date(2099, 6, 1)) is None             # not in the table
    assert load_status(make(tmp_path, "empty")) is None
