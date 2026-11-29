"""The whole live runner, end to end: prepare, the five controls and a baseline run through real Harbor and Docker, against a scripted endpoint.

No real model and no real key: the endpoint is a script on the host (scripted_endpoint.py), the key is made up, and what is
checked is everything between them. `python -m live prepare` builds the eval set, exports the three splits as Harbor tasks and
freezes the loop's run, with the controls floor this example seals (0.15); `controls` runs Harbor's oracle and nop on every task
(every one must score 1 and 0) and, on test, the three agents that use no model (Abstain, Echo, CiteAll) from the copy that
`sai-loop controls-env` checked against the frozen suite; `controls --by ROLE` has `sai-loop controls` record the five, clean at the
sealed floor; `run --arm baseline --split dev` has Harbor run the example's agent on the dev tasks through the scripted endpoint,
and the engine registers the summary.

It needs Docker Desktop (the containers reach the scripted endpoint as host.docker.internal) and Harbor (0.27.0 was used), found at
HARBOR_BIN in the environment of the test run or on PATH, and is skipped where either is absent. It takes a quarter of an hour or so:
the first Harbor run builds the task image, and the controls run 134 trials. With LIVE_E2E_COMPARE=1 it goes on to the keep rule's gate
on the controls (the baseline on test, a compare before the controls are recorded and one after), ten minutes more.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import legal_agent_data as data
from scripted_endpoint import ScriptedEndpoint

pytestmark = pytest.mark.docker

DUMMY_KEY = "nvapi-" "DUMMY-not-a-real-key-for-the-end-to-end-test-0123456789"
REPO = data.EXAMPLE.parents[1]
# LIVE_E2E_COMPARE=1 adds the keep rule's gate on the controls to the run: the baseline on the test split (72 more trials, ten minutes
# or so), then a compare before the five controls are recorded (NO DECISION: controls owed) and one after (a verdict). The gate itself
# is checked in seconds, on every run of the suite, by test_live_tour.py; this is the same through real Harbor.
COMPARE_GATE = os.environ.get("LIVE_E2E_COMPARE") == "1"


def harbor_binary() -> str | None:
    named = os.environ.get("HARBOR_BIN")
    return named if named and Path(named).is_file() else shutil.which("harbor")


def docker_desktop() -> bool:
    try:
        done = subprocess.run(["docker", "info", "--format", "{{.OperatingSystem}}"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and "Docker Desktop" in done.stdout


@pytest.fixture(scope="module")
def harbor() -> str:
    found = harbor_binary()
    if found is None:
        pytest.skip("Harbor is not installed: set HARBOR_BIN to its executable or put it on PATH (0.27.0 was used)")
    if shutil.which("docker") is None or not docker_desktop():
        pytest.skip("Docker Desktop is not running: the containers reach the scripted endpoint as host.docker.internal")
    return found


def untracked_files() -> set[str]:
    """The files in the repository that git would add: a run makes none (its files go to RUN_DIR, outside). Not the whole of `git
    status`: whoever is editing a tracked file while the test runs is not the runner's doing."""
    done = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO, capture_output=True, text=True)
    return set(done.stdout.splitlines())


def files_with(root: Path, needle: bytes) -> list[Path]:
    """Every file under root holding the bytes: a scan of its own, apart from the runner's."""
    return [Path(folder, name) for folder, _, names in os.walk(root) for name in names if needle in Path(folder, name).read_bytes()]


PLANTED = {"ANTHROPIC_API_KEY": "sk-" "ant-planted-in-env-local", "LANGSMITH_API_KEY": "ls-planted-in-env-local", "LANGSMITH_TRACING": "true"}


class Sampler(threading.Thread):
    """While trials run, looks three times a second at the two places a key can be seen: the host's process list (the `-e NAME=<key>`
    Harbor gives `docker compose exec`) and the environment of the processes inside a trial's container. It keeps names, never values."""

    def __init__(self, key: str, planted: dict[str, str]) -> None:
        super().__init__(daemon=True)
        self.key, self.planted = key, planted
        self.stopped = threading.Event()
        self.ps_names: set[str] = set()
        self.container_names_holding_the_key: set[str] = set()
        self.planted_names_in_the_container: set[str] = set()

    def run(self) -> None:
        while not self.stopped.is_set():
            listing = subprocess.run(["ps", "-axww", "-o", "command="], capture_output=True, text=True).stdout
            for line in listing.splitlines():
                if self.key in line and " exec " in line:
                    self.ps_names.update(re.findall(r"-e ([A-Za-z_][A-Za-z0-9_]*)=" + re.escape(self.key), line))
            names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
            for name in names:
                if name.endswith("__env-main-1"):  # the agent's container: Harbor names the compose project <task>__<id>__env
                    found = subprocess.run(
                        ["docker", "exec", name, "sh", "-c",
                         r'for p in /proc/[0-9]*; do tr "\0" "\n" < $p/environ 2>/dev/null | grep -E "KEY|TOKEN|SECRET|PASSWORD|LANGSMITH"; done'],
                        capture_output=True, text=True, timeout=30,
                    )  # fmt: skip
                    for entry in found.stdout.splitlines():
                        variable, _, value = entry.partition("=")
                        if value == self.key:
                            self.container_names_holding_the_key.add(variable)
                        if variable in self.planted and value == self.planted[variable]:
                            self.planted_names_in_the_container.add(variable)
            self.stopped.wait(0.3)


def sai_loop(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """A command of the person's own, as the skill writes it: `uv run --frozen --project <the engine> sai-loop ...`, from the repository root."""
    engine = REPO / "skills" / "sai-harness-loop" / "engine"
    return subprocess.run(["uv", "run", "--frozen", "--project", str(engine), "sai-loop", *args], capture_output=True, text=True, env=env, cwd=REPO, timeout=600)


def ledger(loop: Path) -> list[dict]:
    return [json.loads(line) for line in (loop / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def test_prepare_controls_and_a_baseline_run_through_real_harbor_and_a_scripted_endpoint(harbor, tmp_path):
    run_dir = tmp_path / "run"
    before = untracked_files()
    # A developer's `.env.local` in the folder the command is typed in: Harbor loads it, and forwards ANTHROPIC_API_KEY and the
    # LANGSMITH_* it holds into the agent's container. The runner starts Harbor in an empty folder of its own, so none of it arrives.
    (tmp_path / ".env.local").write_text("".join(f"{name}={value}\n" for name, value in PLANTED.items()), encoding="utf-8")
    with ScriptedEndpoint(delay=1.0) as endpoint:
        settings = tmp_path / "live.env"
        settings.write_text(
            f"NVIDIA_API_KEY={DUMMY_KEY}\nBASE_URL={endpoint.container_url}\nCONCURRENCY=4\nRUN_DIR={run_dir}\nHARBOR_BIN={harbor}\n", encoding="utf-8")
        settings.chmod(0o600)
        env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT") if name in os.environ}
        env["LIVE_ENV_FILE"] = str(settings)
        transcript: list[str] = []

        def live(*args: str, timeout: int = 3600) -> subprocess.CompletedProcess[str]:
            done = subprocess.run([sys.executable, "-m", "live", *args], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=timeout)
            transcript.append(f"$ live {' '.join(args)}  (exit {done.returncode})\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
            return done

        prepared = live("prepare")
        assert prepared.returncode == 0, transcript[-1]
        loop = run_dir / "loop"
        rules = json.loads((loop / "frozen" / "rules.json").read_text(encoding="utf-8"))
        counts = {split: entry["tasks"] for split, entry in rules["tasks"].items()}
        assert set(counts) == {"dev", "test", "holdout"} and all(counts.values()), counts
        assert rules["controls_floor"] == 0.15, "prepare seals this example's floor (the engine's default is 0.10)"

        controls = live("controls")
        assert controls.returncode == 0 and "controls: ok so far" in controls.stdout, "\n".join(transcript[-2:])
        # The oracle and nop on every split, and on test the three agents that use no model, which real Harbor imports from the copy the
        # engine checked against the frozen suite (the runner puts that copy on PYTHONPATH and removes it when the step ends).
        degenerate = ("abstain", "echo", "cite-all")
        control_summaries = {p.name for p in (run_dir / "summaries").glob("control-*.json")}
        required = {f"control-{arm}-{split}.json" for arm in ("oracle", "nop") for split in counts} | {f"control-{arm}-test.json" for arm in degenerate}
        assert control_summaries == required, sorted(control_summaries)
        for arm, reward in (("oracle", 1.0), ("nop", 0.0)):
            for split, tasks in counts.items():
                summary = json.loads((run_dir / "summaries" / f"control-{arm}-{split}.json").read_text(encoding="utf-8"))
                assert len(summary["trials"]) == tasks and all(t["reward"] == reward and not t["void"] for t in summary["trials"]), (arm, split)
        weak = {}
        for arm in degenerate:
            summary = json.loads((run_dir / "summaries" / f"control-{arm}-test.json").read_text(encoding="utf-8"))
            assert len(summary["trials"]) == counts["test"] and not any(t["void"] for t in summary["trials"]), arm
            weak[arm] = sorted(t["task"] for t in summary["trials"] if t["reward"] == 1)
            job = json.loads((run_dir / "jobs" / f"control-{arm}-test" / "config.json").read_text(encoding="utf-8"))["agents"][0]
            assert job["name"] == f"sai_controls:{ {'abstain': 'Abstain', 'echo': 'Echo', 'cite-all': 'CiteAll'}[arm] }" and not job["kwargs"] and not job["import_path"], job
        assert {arm: len(tasks) for arm, tasks in weak.items()} == {"abstain": 0, "echo": 2, "cite-all": 2}, weak  # the README quotes these
        assert not (loop / "controls.json").exists(), "recording the five is the person's step: `controls` without --by shows the command"
        assert "sai-loop" in controls.stdout and "--by '<your role>'" in controls.stdout
        assert not list(run_dir.glob("controls-env*")), "the verified copy of the three agents is removed when the step ends"

        sampler = Sampler(DUMMY_KEY, PLANTED)
        sampler.start()
        measured = live("run", "--arm", "baseline", "--split", "dev")
        sampler.stopped.set()
        sampler.join(60)
        assert measured.returncode == 0, "\n".join(transcript[-3:])
        baseline = json.loads((run_dir / "summaries" / "baseline-dev.json").read_text(encoding="utf-8"))
        assert baseline["arm"] == "baseline" and baseline["split"] == "dev"
        assert len(baseline["trials"]) == counts["dev"] * rules["attempts"]["dev"]
        assert not any(trial["void"] for trial in baseline["trials"]), "the scripted endpoint never fails, so no trial is lost"
        # The scripted endpoint gives one fixed answer, so how many tasks pass is not the point: that the agent ran and was graded is.
        assert all(trial["checks"]["answer_present"] for trial in baseline["trials"]), "every run left its answer for the verifier"
        assert {(t["turns"], t["tool_calls"], t["tokens"]["input"]) for t in baseline["trials"]} == {(3, 2, 300)}, (
            "three model calls, two tool calls and 100 prompt tokens each, as the script gives them and Harbor's trajectory records them")

        if COMPARE_GATE:
            # The keep rule's gate. The baseline is measured on test (4 attempts each); the candidate is an unchanged copy of round 0's
            # agent, `sai-loop card` seeds it, and its summary is made from the baseline's own job under its own arm: what is checked is
            # the gate, not a better agent, and a second job of 72 trials would take ten minutes to say the same.
            assert live("run", "--arm", "baseline", "--split", "test").returncode == 0, "\n".join(transcript[-2:])
            carded = sai_loop("card", str(loop), "--round", "0", "--candidate", "tighter", "--lever", "prompt", "--hypothesis", "the same agent, to see the gate",
                              "--change", "none", "--evidence", "eval:notes", env=env)  # fmt: skip
            assert carded.returncode == 0, carded.stdout + carded.stderr
            candidate = loop / "round-0" / "candidates" / "tighter" / "agent"
            made = sai_loop("summarize", str(run_dir / "jobs" / "baseline-test"), "--run", str(loop), "--split", "test", "--arm", "tighter",
                            "--agent", str(candidate), "--out", str(run_dir / "summaries" / "tighter-test.json"), env=env)  # fmt: skip
            assert made.returncode == 0, made.stdout + made.stderr
            blocked = live("compare", "--candidate", str(candidate))
            assert blocked.returncode == 1 and "compare: NO DECISION" in blocked.stdout and "controls owed" in blocked.stdout, "\n".join(transcript[-2:])
            assert "python -m live controls --by" in blocked.stdout, "the runner says how the controls are recorded"

        # The person records the five (the runner takes the step only with their role): at the sealed floor of 15 % the suite is not
        # gameable, though Echo and CiteAll each pass 2 of the 18 test tasks (11 %); at the engine's default 10 % it would be.
        owed = live("status")
        assert "controls: owed" in owed.stdout, owed.stdout
        recorded = live("controls", "--by", "agent owner")
        assert recorded.returncode == 0 and "controls: ok (recorded)" in recorded.stdout and "the suite is not gameable" in recorded.stdout, "\n".join(transcript[-2:])
        assert "already summarized, skipping" in recorded.stdout, "recording runs no Harbor job again"
        record = json.loads((loop / "controls.json").read_text(encoding="utf-8"))
        assert record["by"] == "agent owner" and record["split"] == "test" and record["floor"] == 0.15 and record["gameable"] == []
        assert record["judged"] == counts["test"] and not record["unjudged"]
        assert {arm: stats["passes"] for arm, stats in record["arms"].items()} == {"oracle": counts["test"], "nop": 0, "abstain": 0, "echo": 2, "cite-all": 2}
        assert {arm: stats["agent"] for arm, stats in record["arms"].items()} == {
            "oracle": "oracle", "nop": "nop", "abstain": "sai_controls:Abstain", "echo": "sai_controls:Echo", "cite-all": "sai_controls:CiteAll"}  # fmt: skip

        if COMPARE_GATE:
            # With the controls recorded, the same compare gives a verdict (the person asks again, with their reason: a compare record is
            # never replaced, and the first, which had none, is kept beside it).
            summaries_dir = run_dir / "summaries"
            again = sai_loop("compare", str(loop), "--round", "0", "--candidate", "tighter", "--baseline", str(summaries_dir / "baseline-test.json"),
                             "--against", str(summaries_dir / "tighter-test.json"), "--again", "the five controls are recorded now", "--by", "agent owner", env=env)  # fmt: skip
            assert again.returncode == 0 and re.search(r"compare: (KEEP|DROP)", again.stdout), again.stdout + again.stderr
            assert (loop / "round-0" / "compare-tighter-1.json").is_file()

        status = live("status")
        assert status.returncode == 0 and "state: GO" in status.stdout, transcript[-1]
        assert "controls: recorded, the suite is not gameable" in status.stdout, status.stdout
        assert "measured so far: baseline on dev" in status.stdout and "controls: the five are summarized" in status.stdout

        # the ledger holds the nine control summaries and the baseline's, each with where it came from, and the record of the controls
        summaries = [entry for entry in ledger(loop) if entry["kind"] == "summary"]
        in_ledger = {(e["arm"], e["file"]) for e in summaries}
        required_entries = ({(arm, f"control-{arm}-{split}.json") for arm in ("oracle", "nop") for split in counts}
                            | {(arm, f"control-{arm}-test.json") for arm in degenerate} | {("baseline", "baseline-dev.json")})  # fmt: skip
        if COMPARE_GATE:
            required_entries |= {("baseline", "baseline-test.json"), ("tighter", "tighter-test.json")}
        assert len(in_ledger) == len(summaries), "no summary is registered twice"
        assert in_ledger == required_entries
        [held] = [entry for entry in ledger(loop) if entry["kind"] == "controls"]
        assert held["by"] == "agent owner" and held["gameable"] == [] and set(held["summaries"]) == {"oracle", "nop", *degenerate}
        entry = next(e for e in summaries if e["arm"] == "baseline")
        assert entry["agent"]["source"] == "as-run" and entry["agent"]["tree_sha256"], "the job holds the project it ran, and the ledger says which"
        assert entry["runner"]["model"] == "openai/nvidia/nemotron-3.5-super-vl-120b-a12b" and entry["runner"]["agent"] == "langgraph"
        assert entry["coverage"]["missing"] == [] and entry["coverage"]["trials"] == counts["dev"]

    # what reached the model: the key the settings file gave, by Harbor's name for it, and the model the settings gave
    assert endpoint.requests, "the agent called the scripted endpoint"
    assert {seen.authorization for seen in endpoint.requests} == {f"Bearer {DUMMY_KEY}"}
    assert {seen.model for seen in endpoint.requests} == {"nvidia/nemotron-3.5-super-vl-120b-a12b"}
    assert all(seen.path.endswith("/chat/completions") for seen in endpoint.requests)

    # the key is on the host's process list while a trial runs (Harbor's `docker compose exec -e`: the README says so), under one name,
    # and in the container under that one name: Harbor's own name for it, not the settings file's and not the runner's private one
    assert sampler.ps_names == {"OPENAI_API_KEY"}, f"the sampler never saw the key in the process list, or saw it under {sampler.ps_names}"
    assert sampler.container_names_holding_the_key == {"OPENAI_API_KEY"}, sampler.container_names_holding_the_key
    assert not sampler.planted_names_in_the_container, f"a .env.local in the runner's folder reached the container: {sampler.planted_names_in_the_container}"

    # and what did not: the key is in no file of the run, nor in anything the runner printed
    assert files_with(run_dir, DUMMY_KEY.encode()) == []
    assert all(DUMMY_KEY not in text for text in transcript)
    config = json.loads(next((run_dir / "jobs" / "baseline-dev").glob("config.json")).read_text(encoding="utf-8"))
    assert config["agents"][0]["model_api_key_name"] == "LIVE_MODEL_API_KEY"
    assert untracked_files() == before, "a run leaves no file in the repository"

    # the run is private to the user: its folder and the folders under it that the runner makes are mode 700 (Harbor's own files are
    # not mode-restricted, since it uploads them into the container, where the agent is another user: the folders are the control)
    for folder in (run_dir, run_dir / "jobs", run_dir / "summaries"):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700, folder
    assert not list(run_dir.glob("harbor-cwd-*")), "Harbor's working folders are removed when it is done"
