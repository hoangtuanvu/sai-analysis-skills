"""The runner's controls and compare path on the two REAL engines, with a stand-in for Harbor and Docker.

Real here: `prepare` (the walkthrough, the three exports, `sai-loop init` with the sealed floor), `sai-loop controls-env`, `summarize`,
`controls`, `card`, `scan-diff`, `compare` and `status`. Not real: Harbor, whose jobs a stand-in writes in the layout of a real one
(tests/fake_harbor.py), and Docker. The Docker end-to-end test runs the same steps through real Harbor and takes a quarter of an
hour; this one takes seconds a step, so that the keep rule's gate on the controls is checked on every run of the suite:

- until the five controls are recorded, `compare` gives NO DECISION (controls owed), and the runner says how to record them;
- recorded at the example's sealed floor of 15 %, the suite is not gameable: Echo and CiteAll pass 2 of the 18 test tasks each;
- the same two weak cases make the suite GAMEABLE at the engine's default floor of 10 %, which is why this example seals its own, and a
  gameable suite blocks `compare` just as an unrecorded one does.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from fake_harbor import HARBOR, FakeHarbor
from live import commands, measure
from live import compare as compare_step
from live import controls as controls_step
from live import prepare as prepare_step
from live.context import make_context
from live_support import settings_for

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="the engines are started with uv")

PASSES = {"oracle": 18, "nop": 0, "abstain": 0, "echo": 2, "cite-all": 2}  # of the 18 test tasks: what the README quotes of the real example


def prepared(tmp_path: Path):
    """A prepared run on the real engines (about fifteen seconds), with the stand-in as its process runner."""
    settings = settings_for(tmp_path, run_dir=tmp_path / "run", base_url="https://models.example.test/v1")
    fake, out = FakeHarbor(), []
    ctx = make_context(settings, runner=fake, out=out.append, err=out.append)
    ctx.harbor = HARBOR
    assert prepare_step.prepare(ctx) == 0, "\n".join(out)
    out.clear()
    return ctx, fake, out


def a_measured_candidate(ctx) -> Path:
    """The baseline and a candidate (one sentence added to the prompt: `sai-loop card`, an edit, a clean `scan-diff`) on the test split."""
    loop = str(ctx.layout.loop)
    done = ctx.loop("card", loop, "--round", "0", "--candidate", "tighter", "--lever", "prompt", "--hypothesis", "checking validity first costs fewer steps",
                    "--change", "one sentence about validity", "--evidence", "eval:notes")  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    folder = ctx.layout.loop / "round-0" / "candidates" / "tighter" / "agent"
    text = (folder / "agent.yaml").read_text()
    (folder / "agent.yaml").write_text(text.replace("Answer the user's question using the law tools.\n", "Answer the user's question using the law tools.\n  Check that a law is in force before you quote it.\n"))
    scan = ctx.loop("scan-diff", loop, "--round", "0", "--candidate", "tighter")
    assert scan.returncode == 0 and "scan-diff: clean" in scan.stdout, scan.stdout + scan.stderr
    assert measure.run(ctx, arm="baseline", split="test", agent=None) == 0
    assert measure.run(ctx, arm="tighter", split="test", agent=folder) == 0
    return folder


def test_the_five_controls_run_from_the_verified_copy_and_are_recorded_only_by_the_persons_word(tmp_path):
    ctx, fake, out = prepared(tmp_path)
    assert controls_step.controls(ctx) == 0
    text = "\n".join(out)
    assert "controls: ok so far" in text and "--by '<your role>'" in text, "the person's step is shown, not taken"
    assert not (ctx.layout.loop / "controls.json").exists()
    assert {p.name for p in ctx.layout.summaries.glob("control-*.json")} == {
        *(f"control-{arm}-{split}.json" for arm in ("oracle", "nop") for split in ("dev", "test", "holdout")),
        *(f"control-{arm}-test.json" for arm in ("abstain", "echo", "cite-all")),
    }  # fmt: skip

    imported = [(agent, env) for agent, _, env in fake.jobs if agent.startswith("sai_controls:")]
    assert [agent for agent, _ in imported] == ["sai_controls:Abstain", "sai_controls:Echo", "sai_controls:CiteAll"]
    exports_own = str(Path(json.loads(ctx.layout.rules_json.read_text())["tasks"]["test"]["path"]).parent / "controls")
    for _, env in imported:
        assert Path(env["PYTHONPATH"]).parent.name.startswith("controls-env-") and exports_own not in env["PYTHONPATH"]
        assert not Path(env["PYTHONPATH"]).exists(), "the verified copy is removed when the step ends"

    recorded = controls_step.controls(ctx, by="agent owner")
    assert recorded == 0, "\n".join(out)
    record = json.loads((ctx.layout.loop / "controls.json").read_text(encoding="utf-8"))
    assert record["by"] == "agent owner" and record["split"] == "test" and record["judged"] == 18
    assert record["floor"] == commands.CONTROLS_FLOOR == 0.15 and record["gameable"] == []
    assert {arm: stats["passes"] for arm, stats in record["arms"].items()} == PASSES
    assert "controls: ok (recorded)" in "\n".join(out) and "the suite is not gameable" in "\n".join(out)


def test_a_compare_has_no_verdict_until_the_controls_are_recorded_and_gives_one_after(tmp_path, capfd):
    ctx, fake, out = prepared(tmp_path)
    assert controls_step.controls(ctx) == 0
    folder = a_measured_candidate(ctx)
    capfd.readouterr()

    assert compare_step.compare(ctx, candidate=folder, baseline="baseline") == 1
    said = capfd.readouterr().out
    assert "compare: NO DECISION" in said and "controls owed" in said, said
    assert "python -m live controls --by" in "\n".join(out), "the runner says how the controls are recorded"

    assert controls_step.controls(ctx, by="agent owner") == 0
    capfd.readouterr()
    loop, summaries = str(ctx.layout.loop), ctx.layout.summaries
    again = ctx.loop("compare", loop, "--round", "0", "--candidate", "tighter", "--baseline", str(summaries / "baseline-test.json"),
                     "--against", str(summaries / "tighter-test.json"), "--again", "the five controls are recorded now", "--by", "agent owner")  # fmt: skip
    assert again.returncode == 0 and ("compare: KEEP" in again.stdout or "compare: DROP" in again.stdout), again.stdout + again.stderr
    assert (ctx.layout.loop / "round-0" / "compare-tighter-1.json").is_file(), "the first record, the one without a verdict, is kept beside the new one"
    record = json.loads((ctx.layout.loop / "round-0" / "compare-tighter.json").read_text(encoding="utf-8"))
    assert record["controls"]["state"] == "clean" and record["controls"]["waived"] is None


def test_the_same_weak_cases_make_the_suite_gameable_at_the_engines_default_floor_and_that_blocks_compare(tmp_path, capfd, monkeypatch):
    monkeypatch.setattr(commands, "CONTROLS_FLOOR", 0.10)  # what the engine would seal by default
    ctx, fake, out = prepared(tmp_path)
    assert controls_step.controls(ctx) == 0
    folder = a_measured_candidate(ctx)

    assert controls_step.controls(ctx, by="agent owner") == 1
    text = "\n".join(out)
    assert "GAMEABLE: echo passes 2 of 18" in text and "cite-all passes 2 of 18" in text and "controls: FAILED" in text
    record = json.loads((ctx.layout.loop / "controls.json").read_text(encoding="utf-8"))
    assert [item["control"] for item in record["gameable"]] == ["echo", "cite-all"] and record["floor"] == 0.10

    capfd.readouterr()
    assert compare_step.compare(ctx, candidate=folder, baseline="baseline") == 1
    said = capfd.readouterr().out
    assert "compare: NO DECISION" in said and "suite gameable" in said, said
