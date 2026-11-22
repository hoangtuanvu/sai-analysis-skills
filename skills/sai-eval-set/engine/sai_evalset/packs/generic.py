"""The generic pack: for any agent. It masks exactly as sai-trace-review does (e-mail addresses, phone numbers, long
numbers and credentials), and treats an evidence reference as an opaque id."""
from __future__ import annotations

import re
from collections.abc import Sequence

from .. import privacy
from ..fold import fold
from ..masking import Detector, Masker
from ..rules import Problem, problem
from . import Ref, RefError, as_date, split_pin

_REF = re.compile(r"[^\s#@]+(?:#[^\s#@]+)?")
SKELETON = """\
# plan.yaml: what this evaluation set is for, what it must cover, and who labels it. Replace every TODO;
# references/plan.md says what each field means.
plan: 1
purpose: TODO            # the decisions this set must support: a release gate, a model swap, a regression check
agent:
  tools: [TODO]          # the agent's tool names, as its traces show them
  skills: []
  web_tools: [web_search]
  drafting_tools: []
users:
  personas: [TODO]
  jobs: [TODO]
  domains: [TODO]
kinds: [qa, retrieval]
slices:
  reported: []
  tracked: []
stats: {confidence: 0.95, expected_pass: 0.8, max_halfwidth_pp: 10, paired_drop_pp: 10, discordance: 0.15}
targets:
  - {id: TODO, kind: qa, split: test, min: 62, target: 100}
sources: []
splits:
  dev: 0.5
  test: 0.35
  holdout: 0.15
  seed: 7
  holdout_custody: TODO  # who keeps the holdout's files and when they leave it; the card quotes it
labelling:
  labellers: [{id: L1, role: expert}, {id: L2, role: expert}, {id: L3, role: adjudicator}]
  roster: TODO           # who keeps the list of which person each labeller id is (never in this folder)
  double_share: 0.2
  agreement: {behavior: {kappa_min: 0.70}, evidence: {jaccard_min: 0.8}}
evidence:
  tools: [TODO]          # the search tools whose results name the evidence
refresh: {max_age_days: 365, status_max_age_days: 30}
privacy: {max_verbatim_user_chars: 400}
owners: {plan: TODO, labels: TODO, holdout: TODO}
uses: {intended: [TODO], not_for: [training]}
"""


class GenericPack:
    id = "generic"
    version = "1"
    timezone = "UTC"
    needs_as_of = False

    def case_problems(self, case, where: str, plan) -> list[Problem]:
        problems = []
        if case.get("negative") is not None:
            problems.append(problem("SCH-bad-value", where, "negative: the generic pack has no negative cases"))
        if case.get("as_of") is not None and as_date(case["as_of"]) is None:
            problems.append(problem("SCH-bad-value", where, "as_of: a date, YYYY-MM-DD"))
        return problems

    def plan_skeleton(self) -> str:
        return SKELETON

    def masker(self, hide: Sequence[str] = ()) -> Masker:
        return Masker([Detector(kind, pattern) for kind, pattern in privacy.PATTERNS.items()], hide=hide)

    def fold(self, text: str) -> str:
        return fold(text)

    def unaccented(self, text: str) -> bool:
        return False

    def unaccent(self, text: str) -> str:
        return text

    def parse_ref(self, ref: str) -> Ref:
        """`<doc>[#<part>][@YYYY-MM-DD]`, each part an id without spaces, # or @."""
        if not isinstance(ref, str):
            raise RefError("a reference is text: <doc>[#<part>][@YYYY-MM-DD]", "SCH-ref")
        body, pin = split_pin(ref, "SCH-ref")
        if not _REF.fullmatch(body):
            raise RefError(f"{ref!r} isn't a reference: write <doc>[#<part>][@YYYY-MM-DD], with no spaces", "SCH-ref")
        doc, _, path = body.partition("#")
        return Ref(doc, path or None, pin)

    def refs_in_text(self, text: str) -> list[str]:
        return []

    def cluster_key(self, ref: str) -> str:
        return ref.partition("@")[0].partition("#")[0]


PACK = GenericPack()
