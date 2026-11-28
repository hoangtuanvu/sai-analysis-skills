"""The summary fixtures are what tests/summaries.py builds, and they are summaries the engine reads. UPDATE_GOLDEN=1 rewrites
them from the builder: read each one before you commit it."""
from __future__ import annotations

import json
import os

import pytest
from sai_loop.summary import load_summary

from tests.helpers import FIXTURES, SUITE_SHA
from tests.summaries import FIXTURES as BUILT


def dumps(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


@pytest.mark.parametrize("name", sorted(BUILT))
def test_a_summary_fixture_is_what_the_builder_makes(name):
    path = FIXTURES / "summaries" / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps(BUILT[name]), encoding="utf-8")
    assert path.read_text(encoding="utf-8") == dumps(BUILT[name]), "run UPDATE_GOLDEN=1 pytest tests/test_fixtures.py"


def test_every_summary_file_has_a_builder():
    on_disk = {path.stem for path in (FIXTURES / "summaries").glob("*.json")}
    assert on_disk == set(BUILT)


@pytest.mark.parametrize("name", sorted(BUILT))
def test_the_engine_reads_every_summary_fixture(name):
    summary = load_summary(FIXTURES / "summaries" / f"{name}.json")
    assert summary.split == BUILT[name]["split"] and len(summary.trials) == len(BUILT[name]["trials"])


def test_the_fixtures_were_measured_on_the_fixture_suite():
    assert {item["suite_sha256"] for name, item in BUILT.items() if name != "other-suite"} == {SUITE_SHA}


def test_the_harbor_job_fixture_is_what_the_builder_makes(tmp_path):
    import shutil

    from tests.harbor_jobs import job_from_summary

    static = FIXTURES / "harbor" / "baseline-job"
    built = job_from_summary(tmp_path / "baseline-job", BUILT["baseline"], name="synthetic-baseline-job")
    if os.environ.get("UPDATE_GOLDEN") == "1":
        shutil.rmtree(static, ignore_errors=True)
        shutil.copytree(built, static)

    def files(root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert files(static) == files(built), "run UPDATE_GOLDEN=1 pytest tests/test_fixtures.py"
