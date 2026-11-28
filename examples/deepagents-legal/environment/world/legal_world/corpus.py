"""The corpus: made-up acts, one markdown file each, read into articles, clauses and points.

An act's file starts with a YAML block (ref, doc_id, title, versions: the rows of the status table) and then holds
`## Điều N. Title` headings, each followed by numbered clauses (`1. …`) that may hold lettered points (`a) …`).
A provision's id is `<act>#d<article>[.k<clause>[.<point>]]`, for example `31/2099/QH99#d7.k1`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from legal_world.text import fold

ARTICLE = re.compile(r"^##\s+Điều\s+(\d+)\.\s+(\S.*?)\s*$")
CLAUSE = re.compile(r"^(\d+)\.\s+(\S.*)$")
POINT = re.compile(r"^([a-zđ])\)\s+(\S.*)$")
PROVISION_ID = re.compile(
    r"^(?P<act>[^#\s]+)#d(?P<article>\d+)(?:\.k(?P<clause>\d+)(?:\.(?P<point>[a-zđ]))?)?$", re.IGNORECASE
)


def iso(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _date(value) -> date | None:
    return None if value in (None, "") else date.fromisoformat(str(value))


@dataclass(frozen=True)
class Version:
    """One row of the status table: a version of an act, the days it was in force and what became of it."""

    version_from: date
    effective_from: date
    effective_to: date | None
    status: str
    replaced_by: str | None


@dataclass
class Point:
    letter: str
    text: str
    id: str


@dataclass
class Clause:
    number: int
    text: str
    id: str
    points: list[Point] = field(default_factory=list)

    def render(self) -> str:
        return "\n".join([f"{self.number}. {self.text}", *(f"{p.letter}) {p.text}" for p in self.points)])


@dataclass
class Article:
    number: int
    title: str
    id: str
    lead: str = ""
    clauses: list[Clause] = field(default_factory=list)

    @property
    def heading(self) -> str:
        return f"Điều {self.number}. {self.title}"

    def render(self) -> str:
        lines = [self.heading, *([self.lead] if self.lead else []), *(c.render() for c in self.clauses)]
        return "\n".join(lines)


@dataclass(frozen=True)
class Provision:
    """An article, a clause or a point, as get_provision returns it."""

    id: str
    level: str  # article | clause | point
    title: str  # the heading of the article it is in: "Điều 7. …"
    text: str


@dataclass
class Act:
    ref: str
    doc_id: str
    title: str
    path: Path
    versions: list[Version]
    text: str  # the whole act, as written in its file below the YAML block
    articles: dict[int, Article] = field(default_factory=dict)

    def validity(self, as_of: date) -> dict:
        """What the status table says of this act on a day: in force (and which version), repealed, or not yet."""
        versions = sorted(self.versions, key=lambda v: v.effective_from)
        for v in versions:
            if v.effective_from <= as_of and (v.effective_to is None or as_of < v.effective_to):
                return {
                    "status": "in_force",
                    "version": iso(v.version_from),
                    "effective_from": iso(v.effective_from),
                    "effective_to": iso(v.effective_to),
                    "replaced_by": None,
                    "amended_on": iso(v.effective_to) if v.status == "amended" else None,
                }
        first, last = versions[0], versions[-1]
        if as_of < first.effective_from:
            return {
                "status": "not_yet_in_force",
                "version": None,
                "effective_from": iso(first.effective_from),
                "effective_to": None,
                "replaced_by": None,
                "amended_on": None,
            }
        return {
            "status": "repealed",
            "version": iso(last.version_from),
            "effective_from": iso(last.effective_from),
            "effective_to": iso(last.effective_to),
            "replaced_by": last.replaced_by,
            "amended_on": None,
        }

    def status_on(self, as_of: date) -> str:
        return self.validity(as_of)["status"]


class Corpus:
    """The acts, by number and by document id, and the provisions inside them."""

    def __init__(self, acts: list[Act]):
        self.acts: dict[str, Act] = {act.ref: act for act in sorted(acts, key=lambda a: a.ref)}
        self._by_fold = {fold(act.ref): act for act in acts}
        self._by_doc = {act.doc_id: act for act in acts}
        self._index = None

    def act(self, ref: str) -> Act | None:
        """An act by its number; the case of the letters and the stroke of the Đ do not matter."""
        return self._by_fold.get(fold(ref.strip()))

    def document(self, doc_id: str) -> Act | None:
        return self._by_doc.get(doc_id.strip()) or self.act(doc_id)

    def articles(self):
        for act in self.acts.values():
            yield from act.articles.values()

    def provision(self, pid: str) -> Provision | None:
        match = PROVISION_ID.match(pid.strip()) if isinstance(pid, str) else None
        act = self.act(match["act"]) if match else None
        article = act.articles.get(int(match["article"])) if act else None
        if article is None:
            return None
        if match["clause"] is None:
            return Provision(article.id, "article", article.heading, article.render())
        clause = next((c for c in article.clauses if c.number == int(match["clause"])), None)
        if clause is None:
            return None
        if match["point"] is None:
            return Provision(clause.id, "clause", article.heading, "\n".join([article.heading, clause.render()]))
        letter = match["point"].casefold()
        point = next((p for p in clause.points if p.letter == letter), None)
        if point is None:
            return None
        text = "\n".join([article.heading, f"{clause.number}. {clause.text}", f"{point.letter}) {point.text}"])
        return Provision(point.id, "point", article.heading, text)

    @property
    def index(self):
        if self._index is None:
            from legal_world.search import Index

            self._index = Index(self)
        return self._index


def _parse_body(act_ref: str, body: str) -> dict[int, Article]:
    articles: dict[int, Article] = {}
    article: Article | None = None
    clause: Clause | None = None
    point: Point | None = None
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = ARTICLE.match(line)
        if heading:
            number = int(heading[1])
            article = Article(number, heading[2], f"{act_ref}#d{number}")
            articles[number] = article
            clause = point = None
            continue
        if line.startswith("#"):  # the act's title and its chapter headings close the article before them
            article = clause = point = None
            continue
        if article is None:  # a preface, before the first article
            continue
        as_clause, as_point = CLAUSE.match(line), POINT.match(line)
        if as_clause:
            number = int(as_clause[1])
            clause = Clause(number, as_clause[2], f"{article.id}.k{number}")
            article.clauses.append(clause)
            point = None
        elif as_point and clause is not None:
            letter = as_point[1]
            point = Point(letter, as_point[2], f"{clause.id}.{letter}")
            clause.points.append(point)
        elif point is not None:  # a wrapped line continues the point, the clause or the article's lead
            point.text += " " + line
        elif clause is not None:
            clause.text += " " + line
        else:
            article.lead = (article.lead + " " + line).strip()
    return articles


def load_act(path: Path) -> Act:
    raw = unicodedata.normalize("NFC", path.read_text(encoding="utf-8"))
    if not raw.startswith("---\n"):
        raise ValueError(f"{path.name}: an act starts with a YAML block")
    head, _, body = raw[4:].partition("\n---\n")
    meta = yaml.safe_load(head)
    versions = [
        Version(
            _date(v["version_from"]),
            _date(v["effective_from"]),
            _date(v.get("effective_to")),
            v["status"],
            v.get("replaced_by"),
        )
        for v in meta["versions"]
    ]
    act = Act(meta["ref"], meta["doc_id"], meta["title"], path, versions, body.strip() + "\n")
    act.articles = _parse_body(act.ref, body)
    return act


def load_corpus(path: Path | str) -> Corpus:
    """Every `*.md` act in a folder."""
    folder = Path(path)
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no acts (*.md) in {folder}")
    return Corpus([load_act(f) for f in files])
