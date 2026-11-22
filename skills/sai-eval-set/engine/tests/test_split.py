"""split: whole clusters into dev, test and holdout, seeded, the holdout frozen by content, and --reconcile for a cluster
that came to span splits. Every case here is made up, and the laws fictional (…/2099)."""

import json

import pytest
from sai_evalset.build import BUILT, build
from sai_evalset.clusters import clusters_of
from sai_evalset.refusals import Refusal
from sai_evalset.split import SPLITS_FILE, load_splits, mark_exported, split
from sai_evalset.workspace import Workspace

from tests.flows import ENV, make_set, write_cases
from tests.plans import qa_draft
from tests.traces import cli

NO_VARIANTS = {"reported": [], "tracked": ["colloquial"]}       # one case per draft: the counts stay the drafts'


def on_articles(articles, per, start=0):
    """`per` qa cases resting on each of these articles of 31/2099/QH99, each with its own question."""
    return [qa_draft(case_id=f"qa-d{article}-{i:02d}", question=f"Câu hỏi {i} về Điều {article}?",
                     expected={"behavior": "answer",
                               "evidence": {"required": [f"31/2099/QH99#d{article}.k{i % 3 + 1}"]}})
            for article in articles for i in range(start, start + per)]


def fresh(tmp_path, cases, **changes):
    return make_set(tmp_path, cases, status=None, slices=NO_VARIANTS, **changes)


def assigned(ws):
    return load_splits(Workspace.open(ws.root))["cases"]


def built_cases(ws):
    lines = (ws.root / BUILT).read_text(encoding="utf-8").splitlines()
    return {case["case_id"]: case for case in map(json.loads, lines)}


def test_split_keeps_clusters_whole_and_near_the_plan(tmp_path):
    ws = fresh(tmp_path, on_articles(range(5, 10), 4))
    report = split(ws)
    assert report.counts == {"dev": 8, "test": 8, "holdout": 4} and report.clusters == 5 and report.new == 20
    splits = assigned(ws)
    assert all(len({splits[f"qa-d{article}-{i:02d}"]["split"] for i in range(4)}) == 1 for article in range(5, 10))


def test_split_is_seeded(tmp_path):
    cases = on_articles(range(5, 10), 4)
    sets = [fresh(tmp_path, cases, seed=seed, name=name) for seed, name in ((7, "one"), (7, "two"), (8, "other"))]
    for ws in sets:
        split(ws)
    one, two, other = ((ws.root / SPLITS_FILE).read_bytes() for ws in sets)
    assert one == two
    assert {k: v["split"] for k, v in assigned(sets[0]).items()} != {k: v["split"] for k, v in assigned(sets[2]).items()}


def test_new_cases_join_their_cluster_or_take_a_new_one(tmp_path):
    first = on_articles(range(5, 10), 4)
    ws = fresh(tmp_path, first)
    split(ws)
    before = assigned(ws)
    write_cases(ws, first + on_articles([5], 2, start=4) + on_articles([20], 4))
    report = split(Workspace.open(ws.root))
    after = assigned(ws)
    assert {case_id: after[case_id] for case_id in before} == before and report.new == 6
    assert {after[f"qa-d5-{i:02d}"]["split"] for i in (4, 5)} == {before["qa-d5-00"]["split"]}


def test_a_cluster_across_splits_is_refused_then_reconciled(tmp_path):
    cases = on_articles(range(5, 10), 4)
    ws = fresh(tmp_path, cases)
    split(ws)
    splits = assigned(ws)
    dev = next(case for case in cases if splits[case["case_id"]]["split"] == "dev")
    test = next(case for case in cases if splits[case["case_id"]]["split"] == "test")
    dev["expected"]["evidence"]["required"] = list(test["expected"]["evidence"]["required"])
    write_cases(ws, cases)
    with pytest.raises(Refusal) as caught:
        split(Workspace.open(ws.root))
    assert caught.value.key == "split-across"
    assert dev["case_id"] in str(caught.value) and test["case_id"] in str(caught.value)
    report = split(Workspace.open(ws.root), reconcile=True)
    assert report.moved == [dev["case_id"]] and assigned(ws)[dev["case_id"]]["split"] == "test"


def test_reconcile_never_moves_holdout_or_exported_cases(tmp_path):
    cases = on_articles(range(5, 10), 4)
    ws = fresh(tmp_path, cases)
    split(ws)
    splits = assigned(ws)
    tests = [case for case in cases if splits[case["case_id"]]["split"] == "test"]
    holdout = next(case for case in cases if splits[case["case_id"]]["split"] == "holdout")
    tests[0]["expected"]["evidence"]["required"] = list(holdout["expected"]["evidence"]["required"])
    write_cases(ws, cases)
    report = split(Workspace.open(ws.root), reconcile=True)
    assert report.moved == [tests[0]["case_id"]] and assigned(ws)[tests[0]["case_id"]]["split"] == "holdout"
    mark_exported(Workspace.open(ws.root), [tests[1]["case_id"]], "v1")
    tests[1]["expected"]["evidence"]["required"] = list(holdout["expected"]["evidence"]["required"])
    write_cases(ws, cases)
    with pytest.raises(Refusal) as caught:
        split(Workspace.open(ws.root), reconcile=True)
    assert caught.value.key == "split-frozen" and tests[1]["case_id"] in str(caught.value)


def test_holdout_cases_are_frozen_by_content(tmp_path):
    ws = fresh(tmp_path, on_articles(range(5, 10), 4))
    split(ws)
    built = built_cases(ws)
    holdout = {case_id: entry for case_id, entry in assigned(ws).items() if entry["split"] == "holdout"}
    assert holdout and all(entry["frozen_sha"] == built[case_id]["case_sha"] for case_id, entry in holdout.items())


def test_build_carries_the_split_and_cluster(tmp_path):
    ws = fresh(tmp_path, on_articles(range(5, 10), 4))
    split(ws)
    built = built_cases(ws)
    splits = assigned(ws)
    assert all(case["split"] == splits[case_id]["split"] for case_id, case in built.items())
    assert all(case["cluster_id"].startswith("c-") and "no split yet" not in case["why_not"] for case in built.values())
    assert len({case["cluster_id"] for case in built.values()}) == 5


def test_split_with_fewer_clusters_than_splits(tmp_path):
    report = split(fresh(tmp_path, on_articles(range(5, 7), 4)))
    assert report.counts["holdout"] == 0 and sum(report.counts.values()) == 8 and report.clusters == 2


def test_primary_article_clusters_less(tmp_path):
    cases = [qa_draft(case_id=f"qa-two-{i}", question=f"Câu hỏi hai điều số {i}?",
                      expected={"behavior": "answer",
                                "evidence": {"required": [f"31/2099/QH99#d{10 + i}", "31/2099/QH99#d99"]}})
             for i in range(6)]
    ws = fresh(tmp_path, cases)
    compiled = build(ws, write=False).cases
    assert len(set(clusters_of(compiled, ws.pack, cluster_by="article").values())) == 1
    assert len(set(clusters_of(compiled, ws.pack, cluster_by="primary_article").values())) == 6
    by_primary = fresh(tmp_path, cases, name="primary", splits={"dev": 0.5, "test": 0.35, "holdout": 0.15,
                                                                "cluster_by": "primary_article"})
    assert split(by_primary).clusters == 6


def test_split_cli(tmp_path):
    ws = fresh(tmp_path, on_articles(range(5, 10), 4))
    run = cli("split", ws.root, env=ENV)
    assert run.returncode == 0 and run.stdout.splitlines()[-1].startswith("split: dev ")


def test_a_retired_case_still_holds_its_cluster_together(tmp_path):
    """A redraft that shares an article only with a retired case joins that case's cluster, and so its split: build
    clusters every case, retired or not, and split must agree with it."""
    from sai_evalset.check import check

    from tests.flows import TODAY, label_all, replan

    bridge = qa_draft(case_id="qa-bridge", question="Câu hỏi nối Điều 5 và Điều 7?",
                      expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d5", "31/2099/QH99#d7"]}})
    kept = qa_draft(case_id="qa-kept", question="Câu hỏi về Điều 5?",
                    expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d5.k1"]}})
    ws = fresh(tmp_path, [bridge, kept], splits={"dev": 0.0, "test": 1.0, "holdout": 0.0})
    split(ws)
    ws = label_all(Workspace.open(ws.root), tmp_path, retire=["qa-bridge"])
    redraft = qa_draft(case_id="qa-redraft", question="Câu hỏi mới về Điều 7?",
                       expected={"behavior": "answer", "evidence": {"required": ["31/2099/QH99#d7.k2"]}})
    write_cases(ws, [bridge, kept, redraft])
    ws = replan(ws, splits={"dev": 1.0, "test": 0.0, "holdout": 0.0})
    split(ws)
    assert assigned(ws)["qa-redraft"]["split"] == assigned(ws)["qa-kept"]["split"] == "test"
    assert "ISO-cluster-across" not in {p.rule for p in check(Workspace.open(ws.root), today=TODAY).problems}
