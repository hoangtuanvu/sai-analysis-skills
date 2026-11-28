"""What a bundle's own files say about their inputs (manifest.json, compass.yaml), and the way `build` is called.

The security review found manifest.json keeping each export's file stem verbatim (`export_for_<a customer's name>`), and the
unmasked ETHOS file's sha256: the manifest sits in the bundle's folder, which a user may hand around, and a file name is
text a person chose, with names in it that no shape finds. So the manifest holds a number and a hash of the name, never the
name; the ETHOS hash is of the masked text that is in the bundle; and the manifest and the config are read by the gate too,
as every other file is. `BuildOptions` replaces the long list of keywords that `build` and the command line passed along.
Synthetic names only."""

import dataclasses
import hashlib
import json

import pytest

from sai_trace import compass_input
from sai_trace.compass_input import BuildOptions, build
from sai_trace.review import ReviewError
from tests.compass_data import edge_trace, tiny, write_json
from tests.test_compass_input import KEY, NOW, bundle_text, lines, manifest

STEM = "export_for_Orla_Vandermeer"


def test_the_manifest_holds_a_number_and_a_hash_of_each_name_never_the_name(tmp_path):
    first = write_json(tmp_path / "in", f"{STEM}.json", [tiny("trace-0001", "s1"), tiny("trace-0002", "s1")])
    second = write_json(tmp_path / "in", "page-2026-11-20.jsonl", tiny("trace-0003", "s2"))
    out = tmp_path / "bundle"
    build([first, second], out, key=KEY, now=NOW)
    text = (out / "manifest.json").read_text(encoding="utf-8")
    assert STEM not in text and "Vandermeer" not in text and "page-2026-11-20" not in text and ".json" not in text
    m = manifest(out)
    assert [(s["file"], s["traces"]) for s in m["sources"]] == [(1, 2), (2, 1)]
    assert m["sources"][0]["name_sha256"] == hashlib.sha256(first.name.encode()).hexdigest()[:16]
    assert m["sources"][0]["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert all(set(s) == {"file", "name_sha256", "sha256", "traces"} for s in m["sources"])
    assert [(row["file"], row["n"]) for row in m["index"]] == [(1, 1), (1, 2), (2, 1)]
    assert all(set(row) == {"id", "file", "n"} for row in m["index"])
    assert STEM not in bundle_text(out)


def test_the_command_line_shows_no_file_name_either(tmp_path):
    from tests.test_compass_input import cli

    path = write_json(tmp_path / "in", f"{STEM}.json", tiny("trace-0001", "s1"))
    done = cli("compass-input", path, "--out", tmp_path / "bundle")
    assert done.returncode == 0, done.stderr
    assert STEM not in done.stdout and STEM not in done.stderr


def test_a_cleared_html_path_is_counted_and_anything_in_its_place_is_emptied(tmp_path):
    with_path = edge_trace("edge-0001", "s1")
    with_path["htmlPath"] = "/project/cmprojxk3q9d2f0001abcd/traces/edge-0001"
    odd = edge_trace("edge-0002", "s2")
    odd["htmlPath"] = {"project": "cmprojxk3q9d2f0001abcd"}                  # not what Langfuse writes: not kept either
    plain = edge_trace("edge-0003", "s3")
    out = tmp_path / "bundle"
    build([write_json(tmp_path / "in", "t.json", [with_path, odd, plain])], out, key=KEY, now=NOW)
    assert manifest(out)["cleared"] == {"trace.htmlPath": 2}
    assert [b["htmlPath"] for b in lines(out)] == ["", "", ""] and "cmprojxk3q9d2f0001abcd" not in bundle_text(out)


def test_the_ethos_hash_is_of_the_masked_text_in_the_bundle_and_never_of_what_was_masked_away(tmp_path):
    ethos = tmp_path / "ethos.md"
    ethos.write_text("Agent for the Vandermeer account. Escalate to jane.roe@example.com.\n", encoding="utf-8")
    out = tmp_path / "bundle"
    build([write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1"))], out, ethos=ethos, hide=["Vandermeer"],
          key=KEY, now=NOW)
    written = (out / "ETHOS.md").read_bytes()
    assert written == b"Agent for the <name> account. Escalate to <email>.\n"
    assert manifest(out)["ethos"]["sha256"] == hashlib.sha256(written).hexdigest()
    assert "source_sha256" not in manifest(out)["ethos"]
    assert hashlib.sha256(ethos.read_bytes()).hexdigest() not in bundle_text(out)


# ---- the manifest and the config are read by the gate ---------------------------------------------------------------

def test_a_leak_in_the_manifest_is_refused_like_a_leak_in_a_trace(tmp_path, monkeypatch):
    export = write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1"))
    monkeypatch.setattr(compass_input, "_engine_version", lambda: "call 0912 345 678")
    with pytest.raises(ReviewError, match=r"manifest.*number") as caught:
        build([export], tmp_path / "bundle", key=KEY, now=NOW)
    assert "0912" not in str(caught.value) and not (tmp_path / "bundle").exists()


def test_a_leak_in_the_config_is_refused_like_a_leak_in_a_trace(tmp_path, monkeypatch):
    export = write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1"))
    real = compass_input.config_text
    monkeypatch.setattr(compass_input, "config_text", lambda *a: real(*a) + "# ask jane.roe@example.com\n")
    with pytest.raises(ReviewError, match=r"compass\.yaml.*email") as caught:
        build([export], tmp_path / "bundle", key=KEY, now=NOW)
    assert "jane.roe" not in str(caught.value) and not (tmp_path / "bundle").exists()


# ---- build's options ----------------------------------------------------------------------------------------------------

def test_the_options_are_one_frozen_record_with_the_defaults_of_a_plain_build():
    options = BuildOptions()
    assert (options.picked, options.hide, options.ethos, options.key, options.now) == (None, (), None, None, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.hide = ["x"]                                                  # type: ignore[misc]


def test_build_takes_its_options_as_a_record_or_as_keywords_and_makes_the_same_bundle(tmp_path):
    export = write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1", text="Jane Roe asked"))
    build([export], tmp_path / "keywords", hide=["Jane Roe"], key=KEY, now=NOW)
    build([export], tmp_path / "record", BuildOptions(hide=["Jane Roe"], key=KEY, now=NOW))
    build([export], tmp_path / "both", BuildOptions(hide=["Jane Roe"]), key=KEY, now=NOW)       # a keyword overrides
    for name in ("traces.jsonl", "compass.yaml", "manifest.json"):
        one = (tmp_path / "keywords" / name).read_bytes()
        assert (tmp_path / "record" / name).read_bytes() == one == (tmp_path / "both" / name).read_bytes(), name
    assert "Jane" not in bundle_text(tmp_path / "record")


def test_an_option_build_does_not_have_is_a_mistake_not_ignored(tmp_path):
    export = write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1"))
    with pytest.raises(TypeError, match="code_base"):
        build([export], tmp_path / "bundle", code_base="/srv/code")           # type: ignore[call-arg]
    assert not (tmp_path / "bundle").exists()


def test_the_manifest_is_json_a_person_can_read(tmp_path):
    export = write_json(tmp_path / "in", "t.json", tiny("trace-0001", "s1"))
    out = tmp_path / "bundle"
    build([export], out, key=KEY, now=NOW)
    text = (out / "manifest.json").read_text(encoding="utf-8")
    assert json.loads(text) == manifest(out) and text.endswith("\n") and "\n " in text
