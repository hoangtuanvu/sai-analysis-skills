# legal-world: a made-up law corpus served over MCP

The world a legal assistant works in, in the example: four made-up acts and four tools over them, served on stdio by
`python -m legal_world`. It runs offline and is deterministic: the same question gets the same hits in the same order.

Everything in it is made up. The acts' numbers end in 2099 or 2090, each act says in its own text that it is made up,
and the sentences and the amounts are invented: none is, or paraphrases, a real law. It matches the example in
[`examples/legal-agent`](../../../legal-agent/README.md): the same laws, versions and answers (a test holds the
corpus to its `inputs/corpus_map.csv`, its `inputs/status.csv` and its `cases/qa.yaml`).

## The acts

| act | file | document id | on 2099-06-01 |
|---|---|---|---|
| `31/2099/QH99`, a land act (20 articles) | `corpus/luat-31-2099-qh99.md` | `doc-luat-31-2099-qh99` | in force (amended 2099-04-01) |
| `15/2099/NĐ-CP`, a traffic penalties decree (21 articles) | `corpus/nghi-dinh-15-2099-nd-cp.md` | `doc-nghi-dinh-15-2099-nd-cp` | in force |
| `05/2090/QH90`, the land act it replaced (10 articles) | `corpus/luat-05-2090-qh90.md` | `doc-luat-05-2090-qh90` | repealed 2099-01-01 |
| `22/2099/QH99`, a rice-land act (7 articles) | `corpus/luat-22-2099-qh99.md` | `doc-luat-22-2099-qh99` | not yet in force (2100-01-01) |

An act is one markdown file: a YAML block (the act's number, its document id and its versions, the rows of the status
table) and then `## Điều N. Title` articles with numbered clauses and lettered points. The corpus holds one text
per act: the one in force on 2099-06-01. There is no decree `77/2099/NĐ-CP`: a case asks about it on purpose.

The server reads the folder named by `--corpus`, else by `LEGAL_WORLD_CORPUS`, else `/opt/legal-world/corpus`, where
the task image keeps it (an MCP client starts the server with a bare environment, so the default is the image's path).

## The tools

| tool | arguments | returns |
|---|---|---|
| `search_law` | `query`, `k` (default 10) | a JSON list of up to `k` hits, best first: `{id, doc_id, score, snippet}` |
| `get_provision` | `provision_id` | `{id, level, text}`: an article, a clause or a point, under the article's title |
| `get_document` | `doc_id` | `{doc_id, ref, title, text}`: a whole act |
| `check_validity` | `ref`, `as_of` | `{ref, as_of, status, version, effective_from, effective_to, replaced_by, amended_on}` |

A provision id is `<act>#d<article>[.k<clause>[.<point>]]`: `31/2099/QH99#d7` is an article, `31/2099/QH99#d7.k1` its
first clause, `15/2099/NĐ-CP#d5.k2.a` point a of clause 2 (with the clause's lead-in, which holds the amount). `as_of`
is a day, `YYYY-MM-DD`; `status` is `in_force`, `repealed`, `not_yet_in_force` or `unknown`. A result carries the
canonical id, so the number and the letter case a caller typed do not matter to what it reads back.

Search folds case, accents and the stroke of the đ, so a question typed with no Vietnamese input method finds what the
accented one does. It is a plain BM25 over the articles, with the act's number counted as a title would be.

## Planted problems

Real enterprise tools have problems; a harness-optimization loop needs some to find. These are planted on purpose, and
a test holds each one (`tests/test_planted_problems.py`) and holds this table to the world. Fixing one is a change to
the agent folder (a description override in `tools.yaml`, the prompt, a skill or a middleware), never to the world.

| id | where | what is wrong | what a better harness does |
|---|---|---|---|
| `search-vague-description` | `search_law` | The description is three words: it does not say what is searched, that hits are articles, what an id looks like or that the question can be typed without accents; its parameters have no description. | Overrides the description and the parameters' (`tools.yaml`). |
| `search-long-snippets` | `search_law` | Each snippet opens with the article's whole long title and runs about 600 characters: ten hits cost thousands of tokens, and the answer may sit past the cut. | Reads a few hits, asks for a smaller `k`, or trims the results (middleware). |
| `search-no-heading` | `search_law` | A hit has no heading, no short label and no validity: the title is buried in the snippet, and nothing says the act is repealed or not in force yet. | Checks validity before it cites a hit (`check_validity`). |
| `search-lookalikes` | `search_law` | Lookalike articles rank beside the right one and say something else (below). | Reads the provision it cites, and checks that its act is in force on the question's day. |
| `provision-id-format-missing` | `get_provision` | The description does not say what an id looks like, nor that an article, a clause and a point each have one. | Says it in the description override; the hits' ids show the article form. |
| `provision-bare-not-found` | `get_provision` | An id that is wrong gets the two words `not found`: no format, no nearest id. | Learns the format from the first failure, then from its description override. |
| `document-whole-act` | `get_document` | It overlaps `get_provision` and returns a whole act (some 20 times a clause's tokens); its description does not say so. | Blocks it (`tools.yaml`) or says to prefer `get_provision`. |
| `validity-date-format-missing` | `check_validity` | The description does not say `as_of` is `YYYY-MM-DD`; any other form gets `invalid as_of`. | Says the form in the description override. |

### Lookalikes

Each row is a question's right article, the articles that rank within its first five hits and say something else, and
what differs. A harness that stops at the hits cites the wrong one.

| right article | lookalike | what differs |
|---|---|---|
| `31/2099/QH99#d7` (cấp đổi: 15 working days) | `05/2090/QH90#d7` | the repealed act's article ranks first for the plain question and says 30 working days |
| `31/2099/QH99#d7` | `31/2099/QH99#d6` | first issue of a certificate: 30 working days |
| `31/2099/QH99#d7` | `31/2099/QH99#d13` | registering a change and re-issuing the certificate: 10 working days |
| `31/2099/QH99#d9` (minimum area to split a plot) | `31/2099/QH99#d8` | the conditions for splitting a plot, not the area |
| `31/2099/QH99#d10` (conversion to residential land) | `22/2099/QH99#d3` | an act not yet in force, on rice land |
| `31/2099/QH99#d12` (compensation) | `05/2090/QH90#d8` | the repealed act: a price the province publishes each year |
| `31/2099/QH99#d14` (agricultural land: 50 years) | `31/2099/QH99#d15` | residential land: stable and long-term |
| `31/2099/QH99#d17` (disputes: conciliation first) | `05/2090/QH90#d9` | the repealed act: conciliation not required |
| `15/2099/NĐ-CP#d11` (no driving licence on the driver) | `15/2099/NĐ-CP#d14` | no insurance certificate on the driver: the same amounts |

## Not planted

The world does not lie. Ids are matched without regard to case and to the stroke of the Đ (`15/2099/ND-CP#d5.k2.a`
works, and the result carries the canonical id), the errors of `search_law` and `get_document` say what is wrong,
nothing is random, and nothing touches the network.

## Run it

The task image starts it for the agent (`mcp.toml` at the example's root names the command). By hand, from the example's
root:

```bash
uv run python -m legal_world --corpus environment/world/corpus   # speaks MCP on stdin and stdout: for a client
```
